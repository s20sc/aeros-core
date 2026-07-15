"""SemanticConsolidator — Layer 2 of PersistentAgent memory.

Layer 1 (`episodic_db.py`) is an append-only stream of intent / execution rows.
This module folds that stream into a small set of `semantic_facts` —
deterministic SQL aggregations keyed on
``(identity_hash, fact_type, fact_key)``. Four fact types in v1:

    skill_success_rate   per-skill success/fail tally + frequentist confidence
    object_property      per-object numeric ranges from observed properties
    zone_risk            per-zone visit count + average / peak risk score
    interaction_pattern  per-identity human-proximity rate + modal hours

Design choices, all forced by the design constraints and by Belief 2:

* `semantic_facts` is a **derived view**. It MUST NOT enter the
  `IdentityManifest.identity_hash` computation (HR-1 of the adaptive
  persona RFC). Adding rows here never flips the robot's identity.
* Aggregation is pure SQL `GROUP BY` + Python arithmetic. No LLM, no RNG,
  no clock-as-input — same episodic input always produces the same fact
  rows. That makes Layer 2 relapse-safe and Layer 3 re-derivable.
* Triggers are lifespan-driven, not cron-driven, to match the existing
  bridge process model (long-running uvicorn + systemd, no external
  scheduler). `consolidate_if_needed()` is the single entry point and
  fires when either a 100-event threshold or a 6h interval is hit.
* Each pass writes one ``kind="consolidation_run"`` audit row to the
  episodic table so a postmortem can answer "what did Layer 2 see at
  09:00 UTC". The marker also serves as the cursor for the next pass.
* Fail-closed: 5s wall-clock budget per pass; on timeout the SQLite
  transaction rolls back so the table is never half-updated. Three
  consecutive timeouts disable the consolidator until the bridge
  restarts.
* Hard rollback: setting ``AEROS_CONSOLIDATION_ENABLED=false`` in the
  process environment makes both schema creation and consolidation a
  no-op. The table is never created and existing tables are not read.
"""

from __future__ import annotations

import json
import logging
import os
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, timedelta
from enum import Enum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, model_validator

from aeros.runtime.episodic_db import EpisodicStore

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------- #
# Public model + enums                                                   #
# ---------------------------------------------------------------------- #


class SemanticFactKind(str, Enum):
    """Closed enum. Adding a member is a non-breaking schema
    change; removing one requires a `schema_version` bump + migration."""

    SKILL_SUCCESS_RATE = "skill_success_rate"
    OBJECT_PROPERTY = "object_property"
    ZONE_RISK = "zone_risk"
    INTERACTION_PATTERN = "interaction_pattern"


class SemanticFact(BaseModel):
    """A single consolidated fact, persisted in `semantic_facts`.

    The model validates that `value_json` matches the kind-specific
    shape. Invalid
    shapes are rejected at construction so a malformed payload cannot
    reach the SQL upsert path.
    """

    model_config = ConfigDict(extra="forbid")

    identity_hash: str
    fact_type: SemanticFactKind
    fact_key: str = Field(min_length=1, max_length=256)
    value_json: dict[str, Any] = Field(default_factory=dict)
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    source_count: int = Field(default=0, ge=0)
    sources: list[int] = Field(default_factory=list)
    timestamp_first_observed: str
    timestamp_last_updated: str
    schema_version: int = 1

    @model_validator(mode="after")
    def _check_value_shape(self) -> SemanticFact:
        _validate_value_json(self.fact_type, self.value_json)
        return self


def _validate_value_json(kind: SemanticFactKind, value: dict[str, Any]) -> None:
    """Per-kind shape check. Raises ValueError on mismatch.

    Extra keys are tolerated (forward-compat); missing required keys or
    wrong types are not.
    """
    if kind is SemanticFactKind.SKILL_SUCCESS_RATE:
        _require(value, "n", int)
        _require(value, "success", int)
        _require(value, "rate", (int, float))
    elif kind is SemanticFactKind.OBJECT_PROPERTY:
        _require(value, "samples", int)
        _require(value, "min", (int, float, type(None)))
        _require(value, "max", (int, float, type(None)))
        _require(value, "median", (int, float, type(None)))
        _require(value, "unit", str)
    elif kind is SemanticFactKind.ZONE_RISK:
        _require(value, "visits", int)
        _require(value, "avg_risk", (int, float))
        _require(value, "max_risk", (int, float))
        # last_incident is optional: ISO string or None
        if "last_incident" in value and value["last_incident"] is not None:
            _require(value, "last_incident", str)
    elif kind is SemanticFactKind.INTERACTION_PATTERN:
        _require(value, "human_check_frequency", (int, float))
        _require(value, "avg_human_distance_m", (int, float))
        _require(value, "time_of_day_hours", list)
        _require(value, "total_interactions", int)


def _require(payload: dict[str, Any], key: str, expected: type | tuple[type, ...]) -> None:
    if key not in payload:
        raise ValueError(f"value_json missing required key {key!r}")
    if not isinstance(payload[key], expected):
        raise ValueError(
            f"value_json[{key!r}] type mismatch: expected {expected}, got {type(payload[key])}",
        )


@dataclass(frozen=True)
class ConsolidationResult:
    facts_upserted: int
    facts_deleted: int
    events_emitted: int
    status: str  # "ok" | "noop" | "timeout" | "disabled" | "error"


# ---------------------------------------------------------------------- #
# Module-level constants — env-overridable                                #
# ---------------------------------------------------------------------- #


_DEFAULT_THRESHOLD = 100
_DEFAULT_INTERVAL_SECONDS = 6 * 3600  # 6h
_DEFAULT_FACTS_CAPACITY = 500
_DEFAULT_DAILY_EMIT_CAP = 20
_DEFAULT_MIN_SAMPLE_SIZE = 20
_DEFAULT_TIMEOUT_SECONDS = 5.0
_DEFAULT_SOURCES_PER_FACT = 10  # triggering_cause_ids capped well below 100; v1 takes 10

# Confidence-crossing thresholds for persona_adaptation event emission.
# Closed list; widening is a schema_version bump.
_EMIT_THRESHOLDS = (0.6, 0.8, 0.95)
_ZONE_RISK_TIGHTEN_THRESHOLD = 0.7
_ZONE_RISK_RELAX_THRESHOLD = 0.3


def _env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() not in {"0", "false", "no", "off", ""}


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        return int(raw)
    except ValueError:
        logger.warning("invalid int for %s=%r; using default %d", name, raw, default)
        return default


# ---------------------------------------------------------------------- #
# Consolidator                                                            #
# ---------------------------------------------------------------------- #


_SCHEMA_FACTS = """
CREATE TABLE IF NOT EXISTS semantic_facts (
    id                       INTEGER PRIMARY KEY AUTOINCREMENT,
    identity_hash            TEXT    NOT NULL,
    fact_type                TEXT    NOT NULL,
    fact_key                 TEXT    NOT NULL,
    value_json               TEXT    NOT NULL DEFAULT '{}',
    confidence               REAL    NOT NULL DEFAULT 0.0,
    source_count             INTEGER NOT NULL DEFAULT 0,
    sources_json             TEXT    NOT NULL DEFAULT '[]',
    timestamp_first_observed TEXT    NOT NULL,
    timestamp_last_updated   TEXT    NOT NULL,
    schema_version           INTEGER NOT NULL DEFAULT 1,
    UNIQUE(identity_hash, fact_type, fact_key)
);

CREATE INDEX IF NOT EXISTS idx_facts_lookup
    ON semantic_facts (identity_hash, fact_type, timestamp_last_updated DESC);

CREATE INDEX IF NOT EXISTS idx_facts_confidence
    ON semantic_facts (identity_hash, confidence DESC);
"""

_SCHEMA_VERSION = 1


@dataclass
class _SkillAgg:
    n: int = 0
    success: int = 0
    sources: list[int] = field(default_factory=list)


@dataclass
class _ObjectAgg:
    samples: list[float] = field(default_factory=list)
    unit: str = ""
    sources: list[int] = field(default_factory=list)


@dataclass
class _ZoneAgg:
    visits: int = 0
    risk_sum: float = 0.0
    risk_max: float = 0.0
    last_incident: str | None = None
    sources: list[int] = field(default_factory=list)


@dataclass
class _InteractionAgg:
    total: int = 0
    distance_sum: float = 0.0
    hours: list[float] = field(default_factory=list)
    earliest_ts: str | None = None
    latest_ts: str | None = None
    sources: list[int] = field(default_factory=list)


@dataclass
class _LastRun:
    max_id: int
    timestamp: datetime


@dataclass
class _UpsertResult:
    old_confidence: float
    is_new: bool
    new_source_count: int


class _ConsolidationTimeout(Exception):
    """Raised internally when the per-pass wall-clock budget is exhausted."""


class SemanticConsolidator:
    """Periodically folds episodic rows into `semantic_facts`.

    Shares the underlying SQLite connection with the supplied
    `EpisodicStore`. All access serialises on the store's lock so a
    consolidation pass cannot interleave with a `record()` write — both
    backends already cope with that by holding the lock for microseconds.
    """

    def __init__(
        self,
        store: EpisodicStore,
        *,
        threshold: int = _DEFAULT_THRESHOLD,
        interval_seconds: int = _DEFAULT_INTERVAL_SECONDS,
        facts_capacity: int = _DEFAULT_FACTS_CAPACITY,
        daily_emit_cap: int = _DEFAULT_DAILY_EMIT_CAP,
        min_sample_size: int = _DEFAULT_MIN_SAMPLE_SIZE,
        timeout_seconds: float = _DEFAULT_TIMEOUT_SECONDS,
        enabled: bool = True,
        clock: Callable[[], datetime] | None = None,
        monotonic: Callable[[], float] | None = None,
    ) -> None:
        self._store = store
        self._threshold = max(1, threshold)
        self._interval = timedelta(seconds=max(1, interval_seconds))
        self._facts_capacity = max(1, facts_capacity)
        self._daily_emit_cap = max(0, daily_emit_cap)
        self._min_sample_size = max(1, min_sample_size)
        self._timeout_seconds = float(timeout_seconds)
        self._enabled = enabled
        self._clock = clock or (lambda: datetime.now(UTC))
        self._monotonic = monotonic or time.monotonic
        # In-process state — bridge lifespan recreates this on restart, so
        # daily caps reset at startup as well as at UTC midnight.
        self._daily_emits: dict[str, tuple[date, int]] = {}
        self._timeout_strikes = 0
        self._schema_created = False
        # Internal lock guards _daily_emits / _timeout_strikes mutation so
        # parallel consolidate() calls (different identities, same
        # consolidator) don't race on the cap counter. SQL access is still
        # serialised via the store's lock.
        self._state_lock = threading.Lock()

    # -- Public API -------------------------------------------------- #

    @classmethod
    def from_env(cls, store: EpisodicStore) -> SemanticConsolidator:
        """Build an instance honouring the AEROS_CONSOLIDATION_* env vars."""
        return cls(
            store,
            threshold=_env_int("AEROS_CONSOLIDATION_THRESHOLD", _DEFAULT_THRESHOLD),
            interval_seconds=_env_int(
                "AEROS_CONSOLIDATION_INTERVAL_SECONDS",
                _DEFAULT_INTERVAL_SECONDS,
            ),
            facts_capacity=_env_int("AEROS_CONSOLIDATION_MAX_FACTS", _DEFAULT_FACTS_CAPACITY),
            daily_emit_cap=_env_int(
                "AEROS_CONSOLIDATION_DAILY_EMIT_CAP",
                _DEFAULT_DAILY_EMIT_CAP,
            ),
            min_sample_size=_env_int(
                "AEROS_CONSOLIDATION_MIN_SAMPLE",
                _DEFAULT_MIN_SAMPLE_SIZE,
            ),
            enabled=_env_bool("AEROS_CONSOLIDATION_ENABLED", True),
        )

    @property
    def enabled(self) -> bool:
        return self._enabled

    def needs_consolidation(self, identity_hash: str) -> bool:
        """True if either threshold or lifespan trigger fires.

        Threshold: `episodic` rows with id > last consolidation marker
        (excluding consolidation_run rows themselves) ≥ threshold.

        Lifespan: time since last consolidation_run ≥ interval AND there is
        at least one unconsolidated row to process (no-op otherwise).
        """
        if not self._enabled:
            return False
        if not self._schema_created:
            self._ensure_schema()
        with self._store._lock:  # noqa: SLF001 — share connection lock
            last_run = self._last_run_locked(identity_hash)
            unconsolidated = self._unconsolidated_count_locked(
                identity_hash,
                last_run.max_id if last_run else 0,
            )
        if unconsolidated == 0:
            return False
        if unconsolidated >= self._threshold:
            return True
        if last_run is None:
            return False
        return (self._clock() - last_run.timestamp) >= self._interval

    def consolidate_if_needed(self, identity_hash: str) -> ConsolidationResult | None:
        """Run a pass only if `needs_consolidation()` is True.

        Returns None when no pass ran. The intended call site is bridge
        lifespan startup + an asyncio interval task; both are cheap when
        the trigger predicate is False.
        """
        if not self.needs_consolidation(identity_hash):
            return None
        return self.consolidate(identity_hash)

    def consolidate(self, identity_hash: str) -> ConsolidationResult:
        """Run a single deterministic consolidation pass.

        Atomic: either the marker + all upserts + capacity prune commit
        together, or they all roll back. On timeout the strike counter
        increments; three strikes disable the consolidator for the rest
        of the process lifetime.
        """
        if not self._enabled:
            return ConsolidationResult(0, 0, 0, "disabled")
        self._ensure_schema()
        try:
            with self._store._lock:  # noqa: SLF001 — share connection lock
                return self._consolidate_locked(identity_hash)
        except _ConsolidationTimeout:
            with self._state_lock:
                self._timeout_strikes += 1
                strikes = self._timeout_strikes
                if strikes >= 3:
                    self._enabled = False
            logger.critical(
                "consolidator timeout (strike %d/3) for identity=%s",
                strikes,
                identity_hash[:16],
            )
            if strikes >= 3:
                logger.critical(
                    "consolidator auto-disabled after 3 consecutive timeouts",
                )
            return ConsolidationResult(0, 0, 0, "timeout")
        except Exception:  # noqa: BLE001 — must not poison the bridge process
            logger.exception("semantic consolidation failed for identity=%s", identity_hash[:16])
            return ConsolidationResult(0, 0, 0, "error")

    # -- Schema management ------------------------------------------ #

    def _ensure_schema(self) -> None:
        if self._schema_created or not self._enabled:
            return
        with self._store._lock:  # noqa: SLF001
            self._store._conn.executescript(_SCHEMA_FACTS)  # noqa: SLF001
            self._store._conn.commit()  # noqa: SLF001
        self._schema_created = True

    # -- Pass implementation ----------------------------------------- #

    def _consolidate_locked(self, identity_hash: str) -> ConsolidationResult:
        deadline = self._monotonic() + self._timeout_seconds
        conn = self._store._conn  # noqa: SLF001

        def check_timeout() -> None:
            if self._monotonic() > deadline:
                raise _ConsolidationTimeout()

        last_run = self._last_run_locked(identity_hash)
        since_id = last_run.max_id if last_run else 0
        now = self._clock()

        # Fetch the unconsolidated window once. Each consolidation method
        # is a Python-side filter on the same window so we pay one SQL
        # round-trip even with four fact_types.
        # Skip consolidator-emitted rows: 'consolidation_run' is the
        # cursor marker itself; 'persona_adaptation' is downstream output
        # of a prior pass — feeding either back into the input would be
        # a feedback loop.
        rows = conn.execute(
            "SELECT id, kind, timestamp, payload_json FROM episodic "
            "WHERE identity_hash = ? AND id > ? "
            "AND kind NOT IN ('consolidation_run', 'persona_adaptation') "
            "ORDER BY id ASC",
            (identity_hash, since_id),
        ).fetchall()
        check_timeout()

        if not rows:
            # Nothing to do. Still write a marker so the next 6h check
            # doesn't keep firing on an empty window.
            self._write_marker_locked(identity_hash, since_id, 0, 0, 0, [], now)
            conn.commit()
            return ConsolidationResult(0, 0, 0, "noop")

        max_id_consumed = max(row[0] for row in rows)
        consumed_ids = [int(row[0]) for row in rows]

        try:
            conn.execute("BEGIN")
            facts_upserted = 0
            events_emitted = 0

            for method in (
                self._consolidate_skill_rates,
                self._consolidate_object_properties,
                self._consolidate_zone_risk,
                self._consolidate_interaction_pattern,
            ):
                u, e = method(identity_hash, rows, now)
                facts_upserted += u
                events_emitted += e
                check_timeout()

            facts_deleted = self._prune_to_capacity_locked(identity_hash)
            check_timeout()

            self._write_marker_locked(
                identity_hash,
                max_id_consumed,
                facts_upserted,
                facts_deleted,
                events_emitted,
                consumed_ids[-_DEFAULT_SOURCES_PER_FACT:],
                now,
            )
            conn.commit()
        except _ConsolidationTimeout:
            conn.rollback()
            raise
        except Exception:
            conn.rollback()
            raise

        # Reset the strike counter only on a clean pass (so a successful
        # run after one timeout earns clemency for the next). Two
        # successive timeouts after a clean run still trip the breaker.
        with self._state_lock:
            self._timeout_strikes = 0

        return ConsolidationResult(facts_upserted, facts_deleted, events_emitted, "ok")

    # -- Per-kind consolidation -------------------------------------- #

    def _consolidate_skill_rates(
        self,
        identity_hash: str,
        rows: list[tuple[Any, ...]],
        now: datetime,
    ) -> tuple[int, int]:
        """Group execution_result rows by skill_id, fold to success rate.

        Skips rows without a skill_id or with an outcome outside the
        documented {success, failure} set — those are silently dropped
        rather than failing the whole pass.
        """
        by_skill: dict[str, _SkillAgg] = {}
        for row_id, kind, _ts, payload_json in rows:
            if kind != "execution_result":
                continue
            payload = _safe_load_json(payload_json)
            skill_id = payload.get("skill_id")
            outcome = payload.get("outcome")
            if not isinstance(skill_id, str) or outcome not in ("success", "failure"):
                continue
            agg = by_skill.setdefault(skill_id, _SkillAgg())
            agg.n += 1
            if outcome == "success":
                agg.success += 1
            agg.sources.append(int(row_id))

        return self._upsert_aggregations(
            identity_hash=identity_hash,
            kind=SemanticFactKind.SKILL_SUCCESS_RATE,
            now=now,
            facts=[
                (
                    skill_id,
                    {
                        "n": agg.n,
                        "success": agg.success,
                        "rate": _round4(agg.success / agg.n),
                    },
                    _round4(min(1.0, agg.n / self._min_sample_size)),
                    agg.n,
                    agg.sources,
                )
                for skill_id, agg in by_skill.items()
                if agg.n >= self._min_sample_size
            ],
        )

    def _consolidate_object_properties(
        self,
        identity_hash: str,
        rows: list[tuple[Any, ...]],
        now: datetime,
    ) -> tuple[int, int]:
        """Group rows by ``(object_id, property)`` and fold to numeric range."""
        by_key: dict[str, _ObjectAgg] = {}
        for row_id, kind, _ts, payload_json in rows:
            if kind != "execution_result":
                continue
            payload = _safe_load_json(payload_json)
            object_id = payload.get("object_id")
            prop = payload.get("property")
            value = payload.get("value")
            unit = payload.get("unit", "")
            if (
                not isinstance(object_id, str)
                or not isinstance(prop, str)
                or not isinstance(value, (int, float))
            ):
                continue
            fact_key = f"{object_id}.{prop}"
            agg = by_key.setdefault(
                fact_key, _ObjectAgg(unit=unit if isinstance(unit, str) else "")
            )
            agg.samples.append(float(value))
            agg.sources.append(int(row_id))

        prepared = []
        for fact_key, agg in by_key.items():
            if len(agg.samples) < self._min_sample_size:
                continue
            sorted_samples = sorted(agg.samples)
            n = len(sorted_samples)
            median = (
                sorted_samples[n // 2]
                if n % 2
                else (sorted_samples[n // 2 - 1] + sorted_samples[n // 2]) / 2
            )
            value_json = {
                "samples": n,
                "min": _round4(sorted_samples[0]),
                "max": _round4(sorted_samples[-1]),
                "median": _round4(median),
                "unit": agg.unit,
            }
            confidence = _round4(min(1.0, n / self._min_sample_size))
            prepared.append((fact_key, value_json, confidence, n, agg.sources))

        return self._upsert_aggregations(
            identity_hash=identity_hash,
            kind=SemanticFactKind.OBJECT_PROPERTY,
            now=now,
            facts=prepared,
        )

    def _consolidate_zone_risk(
        self,
        identity_hash: str,
        rows: list[tuple[Any, ...]],
        now: datetime,
    ) -> tuple[int, int]:
        """Per-zone visits + average / peak risk score."""
        by_zone: dict[str, _ZoneAgg] = {}
        for row_id, kind, ts, payload_json in rows:
            if kind != "execution_result":
                continue
            payload = _safe_load_json(payload_json)
            zone = payload.get("zone")
            risk = payload.get("risk_score")
            if not isinstance(zone, str) or not isinstance(risk, (int, float)):
                continue
            agg = by_zone.setdefault(zone, _ZoneAgg())
            agg.visits += 1
            agg.risk_sum += float(risk)
            if float(risk) > agg.risk_max:
                agg.risk_max = float(risk)
                agg.last_incident = ts if isinstance(ts, str) else None
            agg.sources.append(int(row_id))

        prepared = []
        for zone, agg in by_zone.items():
            if agg.visits < self._min_sample_size:
                continue
            avg_risk = _round4(agg.risk_sum / agg.visits)
            value_json = {
                "visits": agg.visits,
                "avg_risk": avg_risk,
                "max_risk": _round4(agg.risk_max),
                "last_incident": agg.last_incident,
            }
            confidence = _round4(min(1.0, agg.visits / self._min_sample_size))
            prepared.append((zone, value_json, confidence, agg.visits, agg.sources))

        return self._upsert_aggregations(
            identity_hash=identity_hash,
            kind=SemanticFactKind.ZONE_RISK,
            now=now,
            facts=prepared,
        )

    def _consolidate_interaction_pattern(
        self,
        identity_hash: str,
        rows: list[tuple[Any, ...]],
        now: datetime,
    ) -> tuple[int, int]:
        """Single ``global`` row capturing human-proximity behaviour."""
        agg = _InteractionAgg()
        for row_id, kind, ts, payload_json in rows:
            if kind != "human_proximity":
                continue
            payload = _safe_load_json(payload_json)
            distance = payload.get("human_distance_m")
            hour = payload.get("hour_of_day")
            if not isinstance(distance, (int, float)):
                continue
            agg.total += 1
            agg.distance_sum += float(distance)
            if isinstance(hour, (int, float)):
                agg.hours.append(float(hour))
            if isinstance(ts, str):
                if agg.earliest_ts is None or ts < agg.earliest_ts:
                    agg.earliest_ts = ts
                if agg.latest_ts is None or ts > agg.latest_ts:
                    agg.latest_ts = ts
            agg.sources.append(int(row_id))

        if agg.total < self._min_sample_size:
            return (0, 0)

        # Frequency expressed in checks/hour. If both timestamps fall in
        # the same instant the elapsed window is taken as one minute so
        # the rate is finite without producing a misleadingly huge number.
        elapsed_hours = 1.0 / 60
        if agg.earliest_ts and agg.latest_ts and agg.latest_ts > agg.earliest_ts:
            try:
                start = datetime.fromisoformat(agg.earliest_ts)
                end = datetime.fromisoformat(agg.latest_ts)
                elapsed_hours = max(elapsed_hours, (end - start).total_seconds() / 3600.0)
            except ValueError:
                pass
        frequency = _round4(agg.total / elapsed_hours)
        avg_distance = _round4(agg.distance_sum / agg.total)
        modal_hours = _modal_hours(agg.hours)
        value_json = {
            "human_check_frequency": frequency,
            "avg_human_distance_m": avg_distance,
            "time_of_day_hours": modal_hours,
            "total_interactions": agg.total,
        }
        confidence = _round4(min(1.0, agg.total / self._min_sample_size))
        return self._upsert_aggregations(
            identity_hash=identity_hash,
            kind=SemanticFactKind.INTERACTION_PATTERN,
            now=now,
            facts=[("global", value_json, confidence, agg.total, agg.sources)],
        )

    # -- Upsert + emission ------------------------------------------- #

    def _upsert_aggregations(
        self,
        *,
        identity_hash: str,
        kind: SemanticFactKind,
        now: datetime,
        facts: list[tuple[str, dict[str, Any], float, int, list[int]]],
    ) -> tuple[int, int]:
        upserted = 0
        emitted = 0
        for fact_key, value_json, confidence, sample_count, source_ids in facts:
            try:
                _validate_value_json(kind, value_json)
            except ValueError as exc:
                logger.warning(
                    "consolidator: skip %s/%s — %s",
                    kind.value,
                    fact_key,
                    exc,
                )
                continue
            result = self._upsert_one_locked(
                identity_hash=identity_hash,
                kind=kind,
                fact_key=fact_key,
                value_json=value_json,
                confidence=confidence,
                sample_count=sample_count,
                source_ids=source_ids,
                now=now,
            )
            upserted += 1
            emitted += self._maybe_emit_persona_adaptation(
                identity_hash=identity_hash,
                kind=kind,
                fact_key=fact_key,
                value_json=value_json,
                old_confidence=result.old_confidence,
                new_confidence=confidence,
                source_count=result.new_source_count,
                triggering_cause_ids=source_ids[-_DEFAULT_SOURCES_PER_FACT:],
                now=now,
            )
        return (upserted, emitted)

    def _upsert_one_locked(
        self,
        *,
        identity_hash: str,
        kind: SemanticFactKind,
        fact_key: str,
        value_json: dict[str, Any],
        confidence: float,
        sample_count: int,
        source_ids: list[int],
        now: datetime,
    ) -> _UpsertResult:
        conn = self._store._conn  # noqa: SLF001
        existing = conn.execute(
            "SELECT confidence, source_count, sources_json, timestamp_first_observed "
            "FROM semantic_facts WHERE identity_hash = ? AND fact_type = ? AND fact_key = ?",
            (identity_hash, kind.value, fact_key),
        ).fetchone()

        ts_iso = now.isoformat()
        new_sources = source_ids[-_DEFAULT_SOURCES_PER_FACT:]
        sources_json = json.dumps(new_sources)
        value_text = json.dumps(value_json, sort_keys=True)

        if existing is None:
            conn.execute(
                "INSERT INTO semantic_facts ("
                "identity_hash, fact_type, fact_key, value_json, confidence, "
                "source_count, sources_json, timestamp_first_observed, "
                "timestamp_last_updated, schema_version"
                ") VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    identity_hash,
                    kind.value,
                    fact_key,
                    value_text,
                    confidence,
                    sample_count,
                    sources_json,
                    ts_iso,
                    ts_iso,
                    _SCHEMA_VERSION,
                ),
            )
            return _UpsertResult(
                old_confidence=0.0,
                is_new=True,
                new_source_count=sample_count,
            )

        old_confidence, old_count, _old_sources_json, first_observed = existing
        new_count = int(old_count) + sample_count
        conn.execute(
            "UPDATE semantic_facts SET "
            "value_json = ?, confidence = ?, source_count = ?, sources_json = ?, "
            "timestamp_last_updated = ?, schema_version = ? "
            "WHERE identity_hash = ? AND fact_type = ? AND fact_key = ?",
            (
                value_text,
                confidence,
                new_count,
                sources_json,
                ts_iso,
                _SCHEMA_VERSION,
                identity_hash,
                kind.value,
                fact_key,
            ),
        )
        return _UpsertResult(
            old_confidence=float(old_confidence),
            is_new=False,
            new_source_count=new_count,
        )

    def _maybe_emit_persona_adaptation(
        self,
        *,
        identity_hash: str,
        kind: SemanticFactKind,
        fact_key: str,
        value_json: dict[str, Any],
        old_confidence: float,
        new_confidence: float,
        source_count: int,
        triggering_cause_ids: list[int],
        now: datetime,
    ) -> int:
        """Emit zero or more `persona_adaptation` rows on threshold crossings.

        OBJECT_PROPERTY never emits by design. All emissions go
        through PersistentAgent's existing episodic table — the persona
        resolver reads them back. Cap enforcement happens
        atomically against the in-process daily counter.
        """
        if kind is SemanticFactKind.OBJECT_PROPERTY:
            return 0
        if self._daily_emit_cap == 0:
            return 0

        events: list[tuple[str, str]] = []
        # (event_kind, threshold_label) tuples — collected, then fed
        # through the daily-cap gate.
        if kind is SemanticFactKind.SKILL_SUCCESS_RATE:
            for thr in _EMIT_THRESHOLDS:
                if old_confidence < thr <= new_confidence:
                    events.append(("skill_confidence_increase", str(thr)))
                elif old_confidence > thr >= new_confidence and old_confidence > 0:
                    events.append(("skill_confidence_decrease", str(thr)))
        elif kind is SemanticFactKind.ZONE_RISK:
            avg_risk = float(value_json.get("avg_risk", 0.0))
            # We don't carry the prior avg_risk through the upsert path,
            # so use the new value crossing the static thresholds in
            # either direction as the trigger. Future revision can stash
            # the prior value inside semantic_facts to compute deltas.
            if avg_risk >= _ZONE_RISK_TIGHTEN_THRESHOLD:
                events.append(("risk_appetite_calibration_tighten", "0.7"))
            elif avg_risk <= _ZONE_RISK_RELAX_THRESHOLD:
                events.append(("risk_appetite_calibration_relax", "0.3"))
        elif kind is SemanticFactKind.INTERACTION_PATTERN:
            for thr in _EMIT_THRESHOLDS:
                if old_confidence < thr <= new_confidence:
                    events.append(("human_check_threshold_tighten", str(thr)))
                elif old_confidence > thr >= new_confidence and old_confidence > 0:
                    events.append(("human_check_threshold_relax", str(thr)))

        if not events:
            return 0

        emitted = 0
        today = now.date()
        for event_kind, threshold_label in events:
            with self._state_lock:
                last_date, count = self._daily_emits.get(identity_hash, (today, 0))
                if last_date != today:
                    last_date, count = today, 0
                if count >= self._daily_emit_cap:
                    self._daily_emits[identity_hash] = (last_date, count)
                    continue
                self._daily_emits[identity_hash] = (last_date, count + 1)

            payload = {
                "event_kind": event_kind,
                "fact_type": kind.value,
                "fact_key": fact_key,
                "old_confidence": _round4(old_confidence),
                "new_confidence": _round4(new_confidence),
                "threshold": threshold_label,
                "source_count": source_count,
                "triggering_cause_ids": [str(i) for i in triggering_cause_ids],
            }
            # Inline INSERT instead of self._store.append() — the latter
            # re-acquires the store lock which we already hold inside
            # _consolidate_locked, and threading.Lock is non-reentrant.
            conn = self._store._conn  # noqa: SLF001
            conn.execute(
                "INSERT INTO episodic (identity_hash, timestamp, kind, "
                "intent_id, summary, payload_json) VALUES (?, ?, ?, ?, ?, ?)",
                (
                    identity_hash,
                    now.isoformat(),
                    "persona_adaptation",
                    None,
                    f"{event_kind} {kind.value}/{fact_key} @ {threshold_label}",
                    json.dumps(payload, sort_keys=True),
                ),
            )
            emitted += 1

        return emitted

    # -- Marker / cursor helpers ------------------------------------- #

    def _last_run_locked(self, identity_hash: str) -> _LastRun | None:
        conn = self._store._conn  # noqa: SLF001
        row = conn.execute(
            "SELECT timestamp, payload_json FROM episodic "
            "WHERE identity_hash = ? AND kind = 'consolidation_run' "
            "ORDER BY id DESC LIMIT 1",
            (identity_hash,),
        ).fetchone()
        if row is None:
            return None
        ts_str, payload_json = row
        payload = _safe_load_json(payload_json)
        max_id = int(payload.get("max_episodic_id_processed", 0))
        try:
            ts = datetime.fromisoformat(ts_str)
        except (TypeError, ValueError):
            ts = self._clock()
        return _LastRun(max_id=max_id, timestamp=ts)

    def _unconsolidated_count_locked(self, identity_hash: str, since_id: int) -> int:
        conn = self._store._conn  # noqa: SLF001
        row = conn.execute(
            "SELECT COUNT(*) FROM episodic "
            "WHERE identity_hash = ? AND id > ? "
            "AND kind NOT IN ('consolidation_run', 'persona_adaptation')",
            (identity_hash, since_id),
        ).fetchone()
        return int(row[0]) if row else 0

    def _write_marker_locked(
        self,
        identity_hash: str,
        max_id: int,
        upserted: int,
        deleted: int,
        emitted: int,
        cause_ids: list[int],
        now: datetime,
    ) -> None:
        payload = {
            "max_episodic_id_processed": max_id,
            "facts_upserted": upserted,
            "facts_deleted": deleted,
            "events_emitted": emitted,
            "cause_id_chain": [str(i) for i in cause_ids],
            "schema_version": _SCHEMA_VERSION,
        }
        # store.append acquires the lock too; we already hold it. Use the
        # raw connection to avoid deadlock — same pattern used inside
        # _consolidate_locked.
        conn = self._store._conn  # noqa: SLF001
        conn.execute(
            "INSERT INTO episodic (identity_hash, timestamp, kind, intent_id, "
            "summary, payload_json) VALUES (?, ?, ?, ?, ?, ?)",
            (
                identity_hash,
                now.isoformat(),
                "consolidation_run",
                None,
                f"consolidated up to id={max_id}: {upserted} upserts, "
                f"{deleted} deletes, {emitted} events",
                json.dumps(payload, sort_keys=True),
            ),
        )

    def _prune_to_capacity_locked(self, identity_hash: str) -> int:
        conn = self._store._conn  # noqa: SLF001
        row = conn.execute(
            "SELECT COUNT(*) FROM semantic_facts WHERE identity_hash = ?",
            (identity_hash,),
        ).fetchone()
        count = int(row[0]) if row else 0
        if count <= self._facts_capacity:
            return 0
        excess = count - self._facts_capacity
        cur = conn.execute(
            "DELETE FROM semantic_facts WHERE id IN ("
            "SELECT id FROM semantic_facts WHERE identity_hash = ? "
            "ORDER BY timestamp_last_updated ASC LIMIT ?)",
            (identity_hash, excess),
        )
        return int(cur.rowcount)


# ---------------------------------------------------------------------- #
# Helpers                                                                 #
# ---------------------------------------------------------------------- #


def _safe_load_json(payload: Any) -> dict[str, Any]:
    if not payload:
        return {}
    if isinstance(payload, dict):
        return payload
    try:
        loaded = json.loads(payload)
    except (TypeError, json.JSONDecodeError):
        return {}
    return loaded if isinstance(loaded, dict) else {}


def _round4(x: float) -> float:
    """Round numerics to 4 d.p. so float jitter doesn't keep
    bumping `timestamp_last_updated` on a stable input distribution."""
    return round(float(x), 4)


def _modal_hours(hours: list[float]) -> list[float]:
    """Return the integer hours (0-23) that appear most often, sorted.

    Empty input yields an empty list; ties surface every modal hour so
    the consumer can see "active around 09:00 and 14:00" patterns.
    """
    if not hours:
        return []
    bucket: dict[int, int] = {}
    for h in hours:
        ih = int(h) % 24
        bucket[ih] = bucket.get(ih, 0) + 1
    peak = max(bucket.values())
    return sorted(float(h) for h, c in bucket.items() if c == peak)

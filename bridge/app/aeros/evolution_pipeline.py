"""Evolution pipeline orchestration (staged upgrade rollout).

Owns the in-memory ``EvolutionJobStore`` and the async pipeline that walks
an upgrade through ``pending → validating → shadow_running → shadow_passed |
shadow_failed`` (the state machine defined in the AEROS design). Two
deliberate non-decisions inherited from the AEROS design:

* **In-memory only.** Single-bridge process today; a restart drops in-flight
  jobs. Cross-node coordination is a separate part of the AEROS design — out
  of scope until fleet deployments.
* **Validator stays sync.** The bridge gates with ``UpgradeValidator``
  before a job is ever created, so ``rejected`` is a synchronous response,
  not a job state. The async path begins after the validator accepts.

The canary stage (live-traffic observation window with automatic
rollback on failure) runs when ``AEROS_EVOLUTION_PIPELINE`` is ``canary``
or ``full``; the long-horizon rollback monitor is still to come.
"""

from __future__ import annotations

import asyncio
import logging
import os
import uuid
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from enum import Enum
from typing import Any

from aeros.evolution.types import ShadowSessionResult

from bridge.app.aeros.shadow_replay import ShadowReplay

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Pipeline mode flag
# ---------------------------------------------------------------------------


class PipelineMode(str, Enum):
    """Stage selector read from ``AEROS_EVOLUTION_PIPELINE``.

    ``validator`` is the historical sync path — no job surface.
    ``shadow`` adds the recorded-replay stage. ``canary`` adds the
    live-traffic canary window on top of shadow. ``full`` currently
    behaves like ``canary``; the long-horizon rollback monitor it will
    add is still to come.
    """

    VALIDATOR = "validator"
    SHADOW = "shadow"
    CANARY = "canary"
    FULL = "full"

    @property
    def runs_shadow(self) -> bool:
        return self in {PipelineMode.SHADOW, PipelineMode.CANARY, PipelineMode.FULL}

    @property
    def runs_canary(self) -> bool:
        return self in {PipelineMode.CANARY, PipelineMode.FULL}


def pipeline_mode_from_env(env: dict[str, str] | None = None) -> PipelineMode:
    """Resolve the active pipeline mode from the env (default: ``validator``).

    Unknown values fall back to ``validator`` with a warning so a typo never
    silently changes upgrade semantics.
    """
    source = env if env is not None else os.environ
    raw = (source.get("AEROS_EVOLUTION_PIPELINE") or "").strip().lower()
    if not raw:
        return PipelineMode.VALIDATOR
    try:
        return PipelineMode(raw)
    except ValueError:
        logger.warning(
            "AEROS_EVOLUTION_PIPELINE=%r is not one of %s; falling back to validator",
            raw,
            [m.value for m in PipelineMode],
        )
        return PipelineMode.VALIDATOR


# ---------------------------------------------------------------------------
# Job model
# ---------------------------------------------------------------------------


class JobStatus(str, Enum):
    """State machine from the AEROS design. ``rejected`` only appears when a sync
    validator gate is replayed inside a job (e.g. for the audit chain) —
    today we never enter the job in that case."""

    PENDING = "pending"
    VALIDATING = "validating"
    SHADOW_RUNNING = "shadow_running"
    SHADOW_PASSED = "shadow_passed"
    SHADOW_FAILED = "shadow_failed"
    CANARY_RUNNING = "canary_running"
    CANARY_PROMOTED = "canary_promoted"
    ROLLED_BACK = "rolled_back"
    REJECTED = "rejected"
    PROMOTED = "promoted"
    FAILED = "failed"  # bridge-internal error wrapper

    @property
    def is_terminal(self) -> bool:
        return self in {
            JobStatus.SHADOW_FAILED,
            JobStatus.ROLLED_BACK,
            JobStatus.REJECTED,
            JobStatus.PROMOTED,
            JobStatus.FAILED,
        }


@dataclass
class EvolutionJob:
    """In-memory job record. Mutated under :class:`EvolutionJobStore` lock."""

    job_id: str
    capability: str
    from_version: str | None
    to_version: str
    status: JobStatus
    current_stage: str
    started_at: str
    updated_at: str
    shadow_summary: str | None = None
    shadow_divergences: int = 0
    shadow_replays: int = 0
    canary_started_at: str | None = None
    canary_completed_at: str | None = None
    canary_window_seconds: float | None = None
    canary_intents_observed: int = 0
    canary_success_rate: float | None = None
    canary_drift_events: int = 0
    canary_summary: str | None = None
    rollback_reason: str | None = None
    error: str | None = None
    promoted_at: str | None = None
    audit_events: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """Snapshot for the polling endpoint."""
        return {
            "job_id": self.job_id,
            "capability": self.capability,
            "from_version": self.from_version,
            "to_version": self.to_version,
            "status": self.status.value,
            "current_stage": self.current_stage,
            "started_at": self.started_at,
            "updated_at": self.updated_at,
            "shadow_summary": self.shadow_summary,
            "shadow_divergences": self.shadow_divergences,
            "shadow_replays": self.shadow_replays,
            "canary_started_at": self.canary_started_at,
            "canary_completed_at": self.canary_completed_at,
            "canary_window_seconds": self.canary_window_seconds,
            "canary_intents_observed": self.canary_intents_observed,
            "canary_success_rate": self.canary_success_rate,
            "canary_drift_events": self.canary_drift_events,
            "canary_summary": self.canary_summary,
            "rollback_reason": self.rollback_reason,
            "error": self.error,
            "promoted_at": self.promoted_at,
            "audit_events": list(self.audit_events),
        }


# ---------------------------------------------------------------------------
# Job store
# ---------------------------------------------------------------------------


class EvolutionJobStore:
    """In-memory ``job_id → EvolutionJob`` table with an asyncio lock.

    No persistence, no TTL sweeper today — single-bridge process,
    bridge-restart drops everything (a deliberate non-decision in the AEROS
    design). Operators wanting durability
    re-trigger the upgrade after restart; the validator gate makes that safe.
    """

    def __init__(self) -> None:
        self._jobs: dict[str, EvolutionJob] = {}
        self._lock = asyncio.Lock()

    async def create(
        self,
        *,
        capability: str,
        from_version: str | None,
        to_version: str,
    ) -> EvolutionJob:
        """Insert a new ``pending`` job and return it."""
        now = datetime.now(UTC).isoformat()
        job = EvolutionJob(
            job_id=str(uuid.uuid4()),
            capability=capability,
            from_version=from_version,
            to_version=to_version,
            status=JobStatus.PENDING,
            current_stage="pending",
            started_at=now,
            updated_at=now,
        )
        async with self._lock:
            self._jobs[job.job_id] = job
        return job

    async def get(self, job_id: str) -> EvolutionJob | None:
        async with self._lock:
            return self._jobs.get(job_id)

    async def find_active_for_capability(self, capability: str) -> EvolutionJob | None:
        """Return any non-terminal job that targets *capability*, else None.

        Used by the upgrade route to refuse a second concurrent upgrade
        for the same capability — provisional canary writes to
        ``state.active_ecm_versions`` and a rollback restores the
        snapshot taken at job-create time, so two overlapping jobs for
        the same capability can race their flips and leave the active
        version inconsistent with the audit chain. Different
        capabilities are independent; this guard only fires on
        same-capability collisions.
        """
        async with self._lock:
            for job in self._jobs.values():
                if job.capability == capability and not job.status.is_terminal:
                    return job
        return None

    async def find_active_or_create(
        self,
        *,
        capability: str,
        from_version: str | None,
        to_version: str,
    ) -> tuple[EvolutionJob, bool]:
        """Atomically return ``(existing_job, False)`` or ``(new_job, True)``.

        Previously the route handler did ``find_active_for_capability``
        followed by ``create``, with an ``await`` between the two — two
        concurrent upgrades for the same capability would each see "no
        existing", each create a new job, and end up with two in-flight
        upgrades racing the same active-version flip. This method holds
        the store's lock across both steps so a second caller observes
        the first caller's job rather than spawning a sibling.
        """
        async with self._lock:
            for job in self._jobs.values():
                if job.capability == capability and not job.status.is_terminal:
                    return job, False
            now = datetime.now(UTC).isoformat()
            job = EvolutionJob(
                job_id=str(uuid.uuid4()),
                capability=capability,
                from_version=from_version,
                to_version=to_version,
                status=JobStatus.PENDING,
                current_stage="pending",
                started_at=now,
                updated_at=now,
            )
            self._jobs[job.job_id] = job
            return job, True

    async def update(
        self,
        job_id: str,
        *,
        status: JobStatus | None = None,
        current_stage: str | None = None,
        shadow_summary: str | None = None,
        shadow_divergences: int | None = None,
        shadow_replays: int | None = None,
        canary_started_at: str | None = None,
        canary_completed_at: str | None = None,
        canary_window_seconds: float | None = None,
        canary_intents_observed: int | None = None,
        canary_success_rate: float | None = None,
        canary_drift_events: int | None = None,
        canary_summary: str | None = None,
        rollback_reason: str | None = None,
        error: str | None = None,
        promoted_at: str | None = None,
        append_audit: str | None = None,
    ) -> EvolutionJob | None:
        """Mutate the job under lock and bump ``updated_at``."""
        async with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                return None
            if status is not None:
                job.status = status
            if current_stage is not None:
                job.current_stage = current_stage
            if shadow_summary is not None:
                job.shadow_summary = shadow_summary
            if shadow_divergences is not None:
                job.shadow_divergences = shadow_divergences
            if shadow_replays is not None:
                job.shadow_replays = shadow_replays
            if canary_started_at is not None:
                job.canary_started_at = canary_started_at
            if canary_completed_at is not None:
                job.canary_completed_at = canary_completed_at
            if canary_window_seconds is not None:
                job.canary_window_seconds = canary_window_seconds
            if canary_intents_observed is not None:
                job.canary_intents_observed = canary_intents_observed
            if canary_success_rate is not None:
                job.canary_success_rate = canary_success_rate
            if canary_drift_events is not None:
                job.canary_drift_events = canary_drift_events
            if canary_summary is not None:
                job.canary_summary = canary_summary
            if rollback_reason is not None:
                job.rollback_reason = rollback_reason
            if error is not None:
                job.error = error
            if promoted_at is not None:
                job.promoted_at = promoted_at
            if append_audit is not None:
                job.audit_events.append(append_audit)
            job.updated_at = datetime.now(UTC).isoformat()
            return job

    def all_ids(self) -> list[str]:
        """Snapshot of current job ids — debug / introspection only."""
        return list(self._jobs.keys())


# ---------------------------------------------------------------------------
# Pipeline driver
# ---------------------------------------------------------------------------


# Hook signatures match what the bridge needs without importing FastAPI.
PromoteFn = Callable[[str, str, str | None], None]
"""Called on shadow-pass to flip ``state.active_ecm_versions[cap] = ver`` and
record the audit event. Args: capability, to_version, from_version."""

RejectFn = Callable[[str, str, str | None, str], None]
"""Called on shadow-fail to record the rejection in the audit chain.
Args: capability, to_version, from_version, reason."""

RollbackFn = Callable[[str, str, str | None, str], None]
"""Called on canary-fail to revert ``state.active_ecm_versions[cap]`` and
record the rollback in the audit chain. Args: capability,
provisionally-active version, original version, reason."""


@dataclass
class CanaryMetrics:
    """Aggregate over the execution_store slice during a canary window.

    Computed by the metrics provider against intents that landed AFTER the
    canary window started for the upgraded capability. ``intents_observed``
    is the denominator; ``success_rate`` is recorded only when at least
    one intent was observed (otherwise ``None`` and the threshold check
    treats it as inconclusive — see ``CanaryConfig.min_intents``).
    """

    intents_observed: int
    success_rate: float | None
    drift_events: int

    @property
    def is_inconclusive(self) -> bool:
        """No intents observed during the canary window."""
        return self.intents_observed == 0


MetricsProviderFn = Callable[[str, datetime], CanaryMetrics]
"""Compute :class:`CanaryMetrics` for *capability* across intents whose
record timestamp is at-or-after the given canary-start datetime. Pure
aggregation over ``state.execution_store``; provider must not block."""


@dataclass
class CanaryConfig:
    """Tunables for the canary stage. Defaults read from env at init time
    so an operator can shorten the window for demos without code changes:

    * ``AEROS_CANARY_WINDOW_SECONDS`` — soak duration; default 30s.
    * ``AEROS_CANARY_MIN_SUCCESS_RATE`` — fraction of intents that must
      succeed for promotion; default 0.9.
    * ``AEROS_CANARY_MAX_DRIFT_EVENTS`` — drift_detected events that
      auto-rollback; default 0 (any drift = rollback).
    * ``AEROS_CANARY_MIN_INTENTS`` — minimum intents needed for the
      success_rate check to bind. With 0 intents observed the canary
      promotes by default (a permissive demo posture); set to >=1 in
      production-style configs to require evidence of real traffic.
    * ``AEROS_CANARY_POLL_INTERVAL_SECONDS`` — RollbackMonitor polling
      cadence inside the canary window; default 5s. Drives the
      mid-window short-circuit path — the pipeline samples
      metrics every poll_interval seconds and bails out as soon as the
      drift threshold is breached, instead of waiting for end-of-window.
    """

    window_seconds: float = 30.0
    min_success_rate: float = 0.9
    max_drift_events: int = 0
    min_intents: int = 0
    poll_interval_seconds: float = 5.0

    @classmethod
    def from_env(cls, env: dict[str, str] | None = None) -> "CanaryConfig":
        source = env if env is not None else os.environ
        return cls(
            window_seconds=_env_float(source, "AEROS_CANARY_WINDOW_SECONDS", 30.0),
            min_success_rate=_env_float(source, "AEROS_CANARY_MIN_SUCCESS_RATE", 0.9),
            max_drift_events=_env_int(source, "AEROS_CANARY_MAX_DRIFT_EVENTS", 0),
            min_intents=_env_int(source, "AEROS_CANARY_MIN_INTENTS", 0),
            poll_interval_seconds=_env_float(
                source, "AEROS_CANARY_POLL_INTERVAL_SECONDS", 5.0
            ),
        )

    def evaluate(self, metrics: CanaryMetrics) -> tuple[bool, str]:
        """End-of-window verdict. Returns (passed, reason).

        Permissive on zero-traffic windows: ``min_intents=0`` lets a
        clean canary promote without observed evidence. Override via
        ``AEROS_CANARY_MIN_INTENTS=1`` to require traffic.
        """
        if metrics.drift_events > self.max_drift_events:
            return (
                False,
                f"drift events {metrics.drift_events} > max {self.max_drift_events}",
            )
        if metrics.intents_observed < self.min_intents:
            return (
                False,
                f"only {metrics.intents_observed} intents observed; "
                f"min_intents={self.min_intents}",
            )
        if metrics.success_rate is None:
            # No intents observed, threshold not bindable. Permissive default.
            return True, "no traffic during window; threshold inconclusive"
        if metrics.success_rate < self.min_success_rate:
            return (
                False,
                f"success_rate {metrics.success_rate:.2f} < "
                f"min {self.min_success_rate:.2f}",
            )
        return (
            True,
            f"success_rate={metrics.success_rate:.2f}, "
            f"intents={metrics.intents_observed}, drift={metrics.drift_events}",
        )

    def evaluate_mid_window(
        self, metrics: CanaryMetrics
    ) -> tuple[bool, str] | None:
        """Mid-window short-circuit verdict. Returns (False, reason) if a
        condition fires definitively early; returns None to keep waiting.

        Stricter than :meth:`evaluate`:
        * Drift events fire immediately (drift is hard evidence; no
          observation threshold needed).
        * Low success rate fires only after at least one intent — and
          only after enough intents to bind the threshold (the existing
          ``min_intents``, or ``1`` if ``min_intents=0``, since
          mid-window cannot promote on inconclusive evidence).
        * Otherwise: keep polling.
        """
        if metrics.drift_events > self.max_drift_events:
            return (
                False,
                f"drift events {metrics.drift_events} > max {self.max_drift_events}",
            )
        threshold_intents = max(self.min_intents, 1)
        if (
            metrics.intents_observed >= threshold_intents
            and metrics.success_rate is not None
            and metrics.success_rate < self.min_success_rate
        ):
            return (
                False,
                f"success_rate {metrics.success_rate:.2f} < "
                f"min {self.min_success_rate:.2f} after "
                f"{metrics.intents_observed} intents",
            )
        return None


def _env_float(source: dict[str, str], key: str, default: float) -> float:
    raw = source.get(key)
    if not raw:
        return default
    try:
        return float(raw)
    except ValueError:
        logger.warning("%s=%r is not a float; falling back to %s", key, raw, default)
        return default


def _env_int(source: dict[str, str], key: str, default: int) -> int:
    raw = source.get(key)
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError:
        logger.warning("%s=%r is not an int; falling back to %s", key, raw, default)
        return default


class EvolutionPipeline:
    """Async driver for the pipeline stages; shadow and canary are wired.

    Constructed once at lifespan, kicked off per upgrade via
    :meth:`run_async`. The pipeline owns nothing durable beyond what the
    job store records; stage failures produce a terminal job state and
    leave the bridge's ``active_ecm_versions`` reverted to the
    pre-upgrade version (canary failure path) or untouched (validator /
    shadow failure paths).
    """

    def __init__(
        self,
        *,
        store: EvolutionJobStore,
        shadow_replay: ShadowReplay,
        promote_fn: PromoteFn,
        reject_fn: RejectFn,
        pipeline_mode: PipelineMode = PipelineMode.SHADOW,
        canary_config: CanaryConfig | None = None,
        metrics_provider: MetricsProviderFn | None = None,
        rollback_fn: RollbackFn | None = None,
    ) -> None:
        self._store = store
        self._shadow = shadow_replay
        self._promote = promote_fn
        self._reject = reject_fn
        self._mode = pipeline_mode
        self._canary_config = canary_config or CanaryConfig.from_env()
        self._metrics_provider = metrics_provider
        self._rollback = rollback_fn

    async def run(self, job: EvolutionJob) -> EvolutionJob:
        """Walk *job* through validating → shadow → (canary →) terminal.

        The validator already accepted before the job exists; the
        ``validating`` state is recorded for the audit chain and exits
        immediately. ``canary_running`` only runs when the pipeline mode
        is ``canary`` or ``full`` and a metrics provider + rollback
        callback are wired in; otherwise the shadow_passed promotes
        directly (mode=``shadow``).
        """
        try:
            await self._store.update(
                job.job_id,
                status=JobStatus.VALIDATING,
                current_stage="validating",
                append_audit="entered validating (stage 1+2 deferred)",
            )

            await self._store.update(
                job.job_id,
                status=JobStatus.SHADOW_RUNNING,
                current_stage="shadow_running",
                append_audit="entered shadow_running",
            )
            shadow_result = await self._shadow.run(
                capability=job.capability,
                target_version=job.to_version,
            )
            await self._store.update(
                job.job_id,
                shadow_summary=shadow_result.summary,
                shadow_divergences=shadow_result.behavioral_diff.regression_count,
                shadow_replays=shadow_result.n_runs,
            )

            if not shadow_result.passed:
                self._reject(
                    job.capability,
                    job.to_version,
                    job.from_version,
                    f"shadow regression: {shadow_result.summary}",
                )
                await self._store.update(
                    job.job_id,
                    status=JobStatus.SHADOW_FAILED,
                    current_stage="shadow_failed",
                    append_audit=f"shadow failed: {shadow_result.summary}",
                )
                logger.info(
                    "EvolutionPipeline: %s shadow_failed (%s)",
                    job.capability,
                    shadow_result.summary,
                )
                return await self._fetch_or_raise(job.job_id)

            await self._store.update(
                job.job_id,
                status=JobStatus.SHADOW_PASSED,
                current_stage="shadow_passed",
                append_audit=f"shadow passed: {shadow_result.summary}",
            )

            if self._should_run_canary():
                return await self._run_canary(job)

            # No canary — promote directly (mode=shadow path).
            self._promote(job.capability, job.to_version, job.from_version)
            promoted_at = datetime.now(UTC).isoformat()
            await self._store.update(
                job.job_id,
                status=JobStatus.PROMOTED,
                current_stage="promoted",
                promoted_at=promoted_at,
                append_audit=f"promoted to {job.to_version}",
            )
            logger.info(
                "EvolutionPipeline: %s promoted %s → %s after shadow",
                job.capability,
                job.from_version,
                job.to_version,
            )
            return await self._fetch_or_raise(job.job_id)

        except Exception as exc:  # noqa: BLE001 — deliberate top-level wrapper.
            logger.exception("EvolutionPipeline: job %s crashed", job.job_id)
            await self._store.update(
                job.job_id,
                status=JobStatus.FAILED,
                current_stage="failed",
                error=f"{type(exc).__name__}: {exc}",
                append_audit=f"crashed: {type(exc).__name__}: {exc}",
            )
            return await self._fetch_or_raise(job.job_id)

    def _should_run_canary(self) -> bool:
        """Canary needs the env flag plus metrics + rollback callbacks."""
        if not self._mode.runs_canary:
            return False
        if self._metrics_provider is None or self._rollback is None:
            logger.warning(
                "EvolutionPipeline: pipeline_mode=%s requires metrics_provider"
                " and rollback_fn — falling back to shadow-only promotion",
                self._mode.value,
            )
            return False
        return True

    async def _run_canary(self, job: EvolutionJob) -> EvolutionJob:
        """Provisional promote → polling soak → end-of-window verdict.

        Promotes the new version into ``active_ecm_versions`` for the
        duration of the soak so live traffic actually exercises it.
        The RollbackMonitor polls metrics every
        ``poll_interval_seconds``: if a hard condition fires (drift
        breach, sustained low success rate after evidence accumulates),
        the canary short-circuits to rollback before the window
        elapses. Otherwise the end-of-window evaluator decides
        promotion vs rollback.

        Defense in depth: once the provisional promote lands, any
        unhandled exception inside the canary body MUST roll back the
        active version before the job terminates. The outer wrapper in
        :meth:`run` would otherwise mark the job ``failed`` while the
        new version stays active — fail-open, which violates the
        canary contract.
        """
        config = self._canary_config
        canary_start_dt = datetime.now(UTC)
        canary_started_at = canary_start_dt.isoformat()
        self._promote(job.capability, job.to_version, job.from_version)
        await self._store.update(
            job.job_id,
            status=JobStatus.CANARY_RUNNING,
            current_stage="canary_running",
            canary_started_at=canary_started_at,
            canary_window_seconds=config.window_seconds,
            append_audit=(
                f"canary_running: provisional promote {job.from_version}"
                f" → {job.to_version}, soak {config.window_seconds:g}s"
                f", poll every {config.poll_interval_seconds:g}s"
            ),
        )
        logger.info(
            "EvolutionPipeline: %s canary_running (window=%.1fs poll=%.1fs)",
            job.capability,
            config.window_seconds,
            config.poll_interval_seconds,
        )

        # _metrics_provider is non-None when _should_run_canary returned True.
        assert self._metrics_provider is not None
        assert self._rollback is not None

        try:
            return await self._run_canary_body(job, canary_start_dt)
        except Exception as exc:  # noqa: BLE001 — fail-open guard
            logger.exception(
                "EvolutionPipeline: %s canary body crashed after provisional"
                " promote; reverting to %s",
                job.capability,
                job.from_version,
            )
            try:
                self._rollback(
                    job.capability,
                    job.to_version,
                    job.from_version,
                    f"canary internal error: {type(exc).__name__}: {exc}",
                )
            except Exception as rb_exc:  # noqa: BLE001 — log + continue
                logger.exception(
                    "EvolutionPipeline: rollback_fn raised during canary"
                    " error recovery (%s); active_ecm_versions may be"
                    " inconsistent",
                    rb_exc,
                )
                await self._store.update(
                    job.job_id,
                    status=JobStatus.FAILED,
                    current_stage="failed",
                    error=(
                        f"canary crash + rollback failure: "
                        f"{type(exc).__name__}: {exc}; "
                        f"rollback raised {type(rb_exc).__name__}: {rb_exc}"
                    ),
                    append_audit=(
                        f"crashed and rollback failed: {type(exc).__name__};"
                        f" active version may be inconsistent"
                    ),
                )
                return await self._fetch_or_raise(job.job_id)
            await self._store.update(
                job.job_id,
                status=JobStatus.ROLLED_BACK,
                current_stage="rolled_back",
                rollback_reason=(
                    f"canary internal error: {type(exc).__name__}: {exc}"
                ),
                error=f"{type(exc).__name__}: {exc}",
                append_audit=(
                    f"rolled_back after canary crash: {type(exc).__name__}: {exc}"
                ),
            )
            return await self._fetch_or_raise(job.job_id)

    async def _run_canary_body(
        self, job: EvolutionJob, canary_start_dt: datetime
    ) -> EvolutionJob:
        """The poll-and-evaluate phase of the canary stage.

        Split out from ``_run_canary`` so the rollback-on-exception
        guard can wrap exactly the post-provisional-promote work
        without rolling back on errors that happen *before* the
        promotion landed (which would be a no-op anyway).
        """
        config = self._canary_config
        assert self._metrics_provider is not None
        assert self._rollback is not None

        early_verdict: tuple[bool, str] | None = None
        latest_metrics: CanaryMetrics | None = None
        elapsed = 0.0
        while elapsed < config.window_seconds:
            tick = min(config.poll_interval_seconds, config.window_seconds - elapsed)
            await asyncio.sleep(tick)
            elapsed += tick

            latest_metrics = self._metrics_provider(job.capability, canary_start_dt)
            await self._store.update(
                job.job_id,
                canary_intents_observed=latest_metrics.intents_observed,
                canary_success_rate=latest_metrics.success_rate,
                canary_drift_events=latest_metrics.drift_events,
            )

            mid = config.evaluate_mid_window(latest_metrics)
            if mid is not None:
                early_verdict = mid
                logger.info(
                    "EvolutionPipeline: %s canary short-circuit at %.1fs/%.1fs (%s)",
                    job.capability,
                    elapsed,
                    config.window_seconds,
                    mid[1],
                )
                break

        canary_completed_at = datetime.now(UTC).isoformat()
        if latest_metrics is None:
            # Window=0 corner case — no poll fired. Sample once.
            latest_metrics = self._metrics_provider(job.capability, canary_start_dt)

        if early_verdict is not None:
            passed, reason = early_verdict
            reason = f"{reason} (mid-window @ {elapsed:.1f}s)"
        else:
            passed, reason = config.evaluate(latest_metrics)

        await self._store.update(
            job.job_id,
            canary_completed_at=canary_completed_at,
            canary_intents_observed=latest_metrics.intents_observed,
            canary_success_rate=latest_metrics.success_rate,
            canary_drift_events=latest_metrics.drift_events,
            canary_summary=reason,
        )

        if not passed:
            self._rollback(
                job.capability,
                job.to_version,
                job.from_version,
                f"canary failed: {reason}",
            )
            await self._store.update(
                job.job_id,
                status=JobStatus.ROLLED_BACK,
                current_stage="rolled_back",
                rollback_reason=reason,
                append_audit=f"rolled_back: {reason}",
            )
            logger.warning(
                "EvolutionPipeline: %s rolled_back from canary (%s)",
                job.capability,
                reason,
            )
            return await self._fetch_or_raise(job.job_id)

        promoted_at = datetime.now(UTC).isoformat()
        await self._store.update(
            job.job_id,
            status=JobStatus.CANARY_PROMOTED,
            current_stage="canary_promoted",
            append_audit=f"canary_promoted: {reason}",
        )
        await self._store.update(
            job.job_id,
            status=JobStatus.PROMOTED,
            current_stage="promoted",
            promoted_at=promoted_at,
            append_audit=f"promoted to {job.to_version}",
        )
        logger.info(
            "EvolutionPipeline: %s promoted %s → %s after canary (%s)",
            job.capability,
            job.from_version,
            job.to_version,
            reason,
        )
        return await self._fetch_or_raise(job.job_id)

    async def _fetch_or_raise(self, job_id: str) -> EvolutionJob:
        job = await self._store.get(job_id)
        if job is None:
            # Should be impossible — store keys never disappear.
            raise RuntimeError(f"job {job_id} vanished mid-pipeline")
        return job


# ---------------------------------------------------------------------------
# Convenience: spawn-and-forget for FastAPI BackgroundTasks
# ---------------------------------------------------------------------------


def schedule_pipeline_run(
    pipeline: EvolutionPipeline,
    job: EvolutionJob,
) -> Awaitable[EvolutionJob]:
    """Return a coroutine that drives *job* through *pipeline*.

    FastAPI's ``BackgroundTasks`` executes coroutine callables; tests
    ``await`` the returned coroutine directly to deterministically observe
    terminal state.
    """
    return pipeline.run(job)

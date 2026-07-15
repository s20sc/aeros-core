"""SemanticConsolidator regression tests (memory Layer 2).

Pin the advertised contract:

  * Four fact kinds (skill_success_rate / object_property / zone_risk /
    interaction_pattern) each fold a documented payload shape into a
    single semantic_facts row.
  * Upsert semantics: a second pass with new rows for the same key
    extends `source_count`, refreshes `value_json`, and bumps
    `timestamp_last_updated` without producing a duplicate row.
  * Threshold trigger fires at exactly 100 unconsolidated rows.
  * Lifespan trigger fires only after the configured interval and only
    when there is unconsolidated data to process.
  * Capacity cap evicts the oldest facts so the per-identity row count
    stays at AEROS_CONSOLIDATION_MAX_FACTS.
  * 5s timeout rolls back the in-flight transaction; the table is
    unchanged.
  * `IdentityManifest.identity_hash` is byte-equal across a
    consolidation pass — Belief 2 / HR-1.
  * `AEROS_CONSOLIDATION_ENABLED=false` makes both schema creation and
    consolidation a no-op.
"""

from __future__ import annotations

from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

from aeros.runtime.episodic_db import EpisodicStore
from aeros.runtime.persistent_agent import (
    EpisodicMemory,
    EpisodicRecord,
    IdentityManifest,
    PersistentAgent,
    hash_ecm_registry,
    hash_env_policies,
    hash_policy_rules,
)
from aeros.runtime.semantic_consolidator import (
    ConsolidationResult,
    SemanticConsolidator,
    SemanticFact,
    SemanticFactKind,
    _validate_value_json,
)

IDENTITY_A = "robot-a-hash"
IDENTITY_B = "robot-b-hash"


# ---------------------------------------------------------------------- #
# Fixtures                                                                #
# ---------------------------------------------------------------------- #


@pytest.fixture()
def store(tmp_path: Path) -> EpisodicStore:
    s = EpisodicStore(tmp_path / "episodic.db")
    yield s
    s.close()


def _append(
    store: EpisodicStore,
    *,
    identity: str = IDENTITY_A,
    kind: str,
    payload: dict[str, Any],
    ts: str | None = None,
) -> None:
    store.append(
        identity,
        timestamp=ts or "2026-05-03T00:00:00+00:00",
        kind=kind,
        intent_id=None,
        summary="",
        payload=payload,
    )


def _bulk_skill(
    store: EpisodicStore,
    *,
    skill_id: str,
    n_success: int,
    n_failure: int,
    identity: str = IDENTITY_A,
) -> None:
    for _ in range(n_success):
        _append(
            store,
            identity=identity,
            kind="execution_result",
            payload={"skill_id": skill_id, "outcome": "success"},
        )
    for _ in range(n_failure):
        _append(
            store,
            identity=identity,
            kind="execution_result",
            payload={"skill_id": skill_id, "outcome": "failure"},
        )


def _make_consolidator(
    store: EpisodicStore,
    *,
    threshold: int = 100,
    interval_seconds: int = 6 * 3600,
    facts_capacity: int = 500,
    daily_emit_cap: int = 20,
    min_sample_size: int = 20,
    enabled: bool = True,
    clock=None,
    monotonic=None,
) -> SemanticConsolidator:
    return SemanticConsolidator(
        store,
        threshold=threshold,
        interval_seconds=interval_seconds,
        facts_capacity=facts_capacity,
        daily_emit_cap=daily_emit_cap,
        min_sample_size=min_sample_size,
        enabled=enabled,
        clock=clock,
        monotonic=monotonic,
    )


# ---------------------------------------------------------------------- #
# 1. Pydantic model — value_json shape validation per kind               #
# ---------------------------------------------------------------------- #


class TestSemanticFactModel:
    def test_skill_success_rate_minimum_shape(self) -> None:
        f = SemanticFact(
            identity_hash="x",
            fact_type=SemanticFactKind.SKILL_SUCCESS_RATE,
            fact_key="manipulation.grasp",
            value_json={"n": 50, "success": 45, "rate": 0.9},
            confidence=1.0,
            source_count=50,
            timestamp_first_observed="2026-05-03T00:00:00+00:00",
            timestamp_last_updated="2026-05-03T00:00:00+00:00",
        )
        assert f.fact_type is SemanticFactKind.SKILL_SUCCESS_RATE

    def test_object_property_shape(self) -> None:
        SemanticFact(
            identity_hash="x",
            fact_type=SemanticFactKind.OBJECT_PROPERTY,
            fact_key="glass_cup.weight",
            value_json={
                "samples": 25,
                "min": 120.0,
                "max": 150.0,
                "median": 135.0,
                "unit": "g",
            },
            confidence=1.0,
            source_count=25,
            timestamp_first_observed="2026-05-03T00:00:00+00:00",
            timestamp_last_updated="2026-05-03T00:00:00+00:00",
        )

    def test_zone_risk_shape_allows_null_incident(self) -> None:
        SemanticFact(
            identity_hash="x",
            fact_type=SemanticFactKind.ZONE_RISK,
            fact_key="kitchen",
            value_json={
                "visits": 30,
                "avg_risk": 0.4,
                "max_risk": 0.8,
                "last_incident": None,
            },
            confidence=1.0,
            source_count=30,
            timestamp_first_observed="2026-05-03T00:00:00+00:00",
            timestamp_last_updated="2026-05-03T00:00:00+00:00",
        )

    def test_interaction_pattern_shape(self) -> None:
        SemanticFact(
            identity_hash="x",
            fact_type=SemanticFactKind.INTERACTION_PATTERN,
            fact_key="global",
            value_json={
                "human_check_frequency": 0.5,
                "avg_human_distance_m": 1.2,
                "time_of_day_hours": [9.0, 14.0],
                "total_interactions": 25,
            },
            confidence=1.0,
            source_count=25,
            timestamp_first_observed="2026-05-03T00:00:00+00:00",
            timestamp_last_updated="2026-05-03T00:00:00+00:00",
        )

    def test_invalid_value_json_rejected(self) -> None:
        # missing 'rate' key
        with pytest.raises(ValueError):
            _validate_value_json(
                SemanticFactKind.SKILL_SUCCESS_RATE,
                {"n": 10, "success": 8},
            )
        # wrong type for 'visits'
        with pytest.raises(ValueError):
            _validate_value_json(
                SemanticFactKind.ZONE_RISK,
                {"visits": "thirty", "avg_risk": 0.3, "max_risk": 0.5},
            )


# ---------------------------------------------------------------------- #
# 2. Per-kind aggregation                                                 #
# ---------------------------------------------------------------------- #


class TestPerKindAggregation:
    def test_skill_success_rate_aggregates_to_one_row(self, store: EpisodicStore) -> None:
        _bulk_skill(store, skill_id="manipulation.grasp", n_success=45, n_failure=5)
        c = _make_consolidator(store)
        result = c.consolidate(IDENTITY_A)
        assert result.facts_upserted == 1
        rows = _select_facts(store, IDENTITY_A, SemanticFactKind.SKILL_SUCCESS_RATE)
        assert len(rows) == 1
        value = rows[0]["value_json"]
        assert value["n"] == 50
        assert value["success"] == 45
        assert value["rate"] == 0.9
        assert rows[0]["confidence"] == 1.0  # n=50 >= MIN_SAMPLE_SIZE=20

    def test_below_min_sample_skipped(self, store: EpisodicStore) -> None:
        _bulk_skill(store, skill_id="manipulation.grasp", n_success=8, n_failure=2)
        c = _make_consolidator(store)
        result = c.consolidate(IDENTITY_A)
        assert result.facts_upserted == 0
        rows = _select_facts(store, IDENTITY_A, SemanticFactKind.SKILL_SUCCESS_RATE)
        assert rows == []

    def test_object_property_aggregates_min_max_median(self, store: EpisodicStore) -> None:
        # Inject 25 weight observations — 100..148 in 2g steps.
        for w in range(100, 150, 2):
            _append(
                store,
                kind="execution_result",
                payload={
                    "object_id": "glass_cup",
                    "property": "weight",
                    "value": w,
                    "unit": "g",
                },
            )
        c = _make_consolidator(store)
        result = c.consolidate(IDENTITY_A)
        assert result.facts_upserted == 1
        rows = _select_facts(store, IDENTITY_A, SemanticFactKind.OBJECT_PROPERTY)
        assert len(rows) == 1
        value = rows[0]["value_json"]
        assert value["samples"] == 25
        assert value["min"] == 100
        assert value["max"] == 148
        assert value["unit"] == "g"

    def test_zone_risk_aggregates_visits_and_risk(self, store: EpisodicStore) -> None:
        for i in range(25):
            _append(
                store,
                kind="execution_result",
                payload={"zone": "kitchen", "risk_score": 0.3 + 0.01 * (i % 5)},
            )
        c = _make_consolidator(store)
        result = c.consolidate(IDENTITY_A)
        assert result.facts_upserted == 1
        rows = _select_facts(store, IDENTITY_A, SemanticFactKind.ZONE_RISK)
        value = rows[0]["value_json"]
        assert value["visits"] == 25
        assert 0.3 <= value["avg_risk"] <= 0.4

    def test_interaction_pattern_aggregates_human_proximity(self, store: EpisodicStore) -> None:
        base = datetime(2026, 5, 3, 9, 0, tzinfo=UTC)
        for i in range(25):
            ts = (base + timedelta(minutes=i)).isoformat()
            _append(
                store,
                kind="human_proximity",
                payload={"human_distance_m": 1.0 + 0.05 * (i % 4), "hour_of_day": 9.0},
                ts=ts,
            )
        c = _make_consolidator(store)
        result = c.consolidate(IDENTITY_A)
        assert result.facts_upserted == 1
        rows = _select_facts(store, IDENTITY_A, SemanticFactKind.INTERACTION_PATTERN)
        value = rows[0]["value_json"]
        assert value["total_interactions"] == 25
        assert 9.0 in value["time_of_day_hours"]


# ---------------------------------------------------------------------- #
# 3. Upsert semantics                                                     #
# ---------------------------------------------------------------------- #


class TestUpsertSemantics:
    def test_second_pass_updates_existing_fact(self, store: EpisodicStore) -> None:
        ticks = [datetime(2026, 5, 3, 0, 0, tzinfo=UTC)]

        def clock() -> datetime:
            return ticks[0]

        c = _make_consolidator(store, clock=clock)

        _bulk_skill(store, skill_id="manipulation.grasp", n_success=18, n_failure=2)
        first = c.consolidate(IDENTITY_A)
        assert first.facts_upserted == 1

        ticks[0] = datetime(2026, 5, 3, 1, 0, tzinfo=UTC)
        # Add another batch so the second pass has new episodic rows.
        _bulk_skill(store, skill_id="manipulation.grasp", n_success=20, n_failure=0)
        second = c.consolidate(IDENTITY_A)
        assert second.facts_upserted == 1

        rows = _select_facts(store, IDENTITY_A, SemanticFactKind.SKILL_SUCCESS_RATE)
        assert len(rows) == 1
        # source_count accumulates across passes.
        assert rows[0]["source_count"] == 40
        # timestamp_last_updated advanced from the first pass tick.
        assert rows[0]["timestamp_last_updated"] != rows[0]["timestamp_first_observed"]


# ---------------------------------------------------------------------- #
# 4. Triggers                                                             #
# ---------------------------------------------------------------------- #


class TestTriggers:
    def test_threshold_trigger_fires_at_100(self, store: EpisodicStore) -> None:
        _bulk_skill(store, skill_id="manipulation.grasp", n_success=99, n_failure=0)
        c = _make_consolidator(store, threshold=100)
        # 99 < threshold and no prior consolidation → no trigger
        assert c.needs_consolidation(IDENTITY_A) is False
        # one more crosses the line
        _bulk_skill(store, skill_id="manipulation.grasp", n_success=1, n_failure=0)
        assert c.needs_consolidation(IDENTITY_A) is True
        result = c.consolidate_if_needed(IDENTITY_A)
        assert result is not None
        assert result.facts_upserted == 1

    def test_lifespan_trigger_after_interval(self, store: EpisodicStore) -> None:
        ticks = [datetime(2026, 5, 3, 0, 0, tzinfo=UTC)]

        def clock() -> datetime:
            return ticks[0]

        c = _make_consolidator(store, threshold=100, interval_seconds=6 * 3600, clock=clock)
        # Initial pass to lay down the marker — needs at least min_sample
        # rows so the marker is written.
        _bulk_skill(store, skill_id="manipulation.grasp", n_success=20, n_failure=0)
        c.consolidate(IDENTITY_A)

        # Add a handful of new rows — under threshold.
        _bulk_skill(store, skill_id="manipulation.grasp", n_success=5, n_failure=0)
        # 5 < threshold AND <6h elapsed → no trigger
        assert c.needs_consolidation(IDENTITY_A) is False

        # Advance the clock past the 6h window.
        ticks[0] = datetime(2026, 5, 3, 6, 0, 1, tzinfo=UTC)
        assert c.needs_consolidation(IDENTITY_A) is True

    def test_lifespan_trigger_skipped_when_no_unconsolidated_rows(
        self,
        store: EpisodicStore,
    ) -> None:
        ticks = [datetime(2026, 5, 3, 0, 0, tzinfo=UTC)]

        def clock() -> datetime:
            return ticks[0]

        c = _make_consolidator(store, clock=clock)
        _bulk_skill(store, skill_id="manipulation.grasp", n_success=20, n_failure=0)
        c.consolidate(IDENTITY_A)
        # No new rows; advance clock past 6h.
        ticks[0] = datetime(2026, 5, 4, 0, 0, tzinfo=UTC)
        assert c.needs_consolidation(IDENTITY_A) is False


# ---------------------------------------------------------------------- #
# 5. Capacity cap                                                         #
# ---------------------------------------------------------------------- #


class TestCapacityCap:
    def test_prune_to_capacity_evicts_oldest(self, store: EpisodicStore) -> None:
        c = _make_consolidator(store, facts_capacity=500, min_sample_size=1)
        # Inject one execution_result row per skill_id so each upserts
        # one fact. 600 unique skill IDs → 600 facts before prune.
        for i in range(600):
            _append(
                store,
                kind="execution_result",
                payload={"skill_id": f"skill_{i:04d}", "outcome": "success"},
            )
        result = c.consolidate(IDENTITY_A)
        assert result.facts_upserted == 600
        assert result.facts_deleted == 100
        # Confirm the cap is enforced.
        with store._lock:  # noqa: SLF001
            count = store._conn.execute(  # noqa: SLF001
                "SELECT COUNT(*) FROM semantic_facts WHERE identity_hash = ?",
                (IDENTITY_A,),
            ).fetchone()[0]
        assert count == 500


# ---------------------------------------------------------------------- #
# 6. Timeout                                                              #
# ---------------------------------------------------------------------- #


class TestTimeout:
    def test_timeout_rolls_back_transaction(self, store: EpisodicStore) -> None:
        # Mock monotonic so the second call already exceeds the 5s budget.
        ticks = [0.0]

        def monotonic() -> float:
            current = ticks[0]
            # Each call advances by 6s — second sample exceeds budget.
            ticks[0] += 6.0
            return current

        _bulk_skill(store, skill_id="manipulation.grasp", n_success=20, n_failure=0)
        c = _make_consolidator(store, monotonic=monotonic)
        result = c.consolidate(IDENTITY_A)
        assert result.status == "timeout"
        # Table either did not get a row, or got rolled back if it did.
        rows = _select_facts(store, IDENTITY_A, SemanticFactKind.SKILL_SUCCESS_RATE)
        assert rows == []

    def test_three_timeouts_disable_consolidator(self, store: EpisodicStore) -> None:
        ticks = [0.0]

        def monotonic() -> float:
            current = ticks[0]
            ticks[0] += 6.0
            return current

        _bulk_skill(store, skill_id="manipulation.grasp", n_success=20, n_failure=0)
        c = _make_consolidator(store, monotonic=monotonic)
        for _ in range(3):
            c.consolidate(IDENTITY_A)
        assert c.enabled is False
        # Subsequent calls return disabled.
        assert c.consolidate(IDENTITY_A).status == "disabled"


# ---------------------------------------------------------------------- #
# 7. identity_hash invariance — Belief 2 / HR-1                          #
# ---------------------------------------------------------------------- #


def _make_manifest() -> IdentityManifest:
    return IdentityManifest(
        system_prompt="you are aeros",
        env_policies_hash=hash_env_policies({"sim_relaxed": {"max_speed_mult": 1.0}}),
        policy_rules_hash=hash_policy_rules([{"name": "rule_a", "action": "allow"}]),
        ecm_registry_hash=hash_ecm_registry(["manipulation.grasp", "navigation.move_to"]),
    )


class TestIdentityInvariance:
    def test_identity_hash_unchanged_after_consolidation(self, tmp_path: Path) -> None:
        db = tmp_path / "episodic.db"
        manifest = _make_manifest()
        agent = PersistentAgent(manifest, episodic_capacity=10_000, episodic_db=db)
        try:
            initial_hash = agent.identity_hash
            for _ in range(50):
                agent.record(
                    kind="execution_result",
                    payload={"skill_id": "manipulation.grasp", "outcome": "success"},
                )
            store = agent.episodic.store
            assert store is not None
            c = _make_consolidator(store, min_sample_size=20)
            result = c.consolidate(initial_hash)
            assert result.facts_upserted == 1
            # Manifest hash byte-equal pre/post — Belief 2.
            assert agent.identity_hash == initial_hash
            assert agent.identity_drift() == 0.0
        finally:
            agent.close()

    def test_consolidation_writes_marker_into_episodic(self, store: EpisodicStore) -> None:
        _bulk_skill(store, skill_id="manipulation.grasp", n_success=20, n_failure=0)
        c = _make_consolidator(store)
        c.consolidate(IDENTITY_A)
        markers = store.by_kind(IDENTITY_A, "consolidation_run")
        assert len(markers) == 1
        # Marker carries the cause_id chain for forensic backtrack.
        payload = markers[0][4]
        assert "max_episodic_id_processed" in payload
        assert payload["facts_upserted"] == 1


# ---------------------------------------------------------------------- #
# 8. Identity isolation — MUST-R11                                        #
# ---------------------------------------------------------------------- #


class TestIdentityIsolation:
    def test_no_cross_identity_contamination(self, store: EpisodicStore) -> None:
        _bulk_skill(
            store, skill_id="manipulation.grasp", n_success=20, n_failure=0, identity=IDENTITY_A
        )
        _bulk_skill(
            store, skill_id="navigation.move_to", n_success=20, n_failure=0, identity=IDENTITY_B
        )
        c = _make_consolidator(store)
        c.consolidate(IDENTITY_A)
        # B has no semantic_facts even though its episodic rows live in
        # the same DB file.
        rows_a = _select_facts(store, IDENTITY_A)
        rows_b = _select_facts(store, IDENTITY_B)
        assert len(rows_a) == 1
        assert rows_b == []


# ---------------------------------------------------------------------- #
# 9. Rollback via env flag                                                #
# ---------------------------------------------------------------------- #


class TestRollback:
    def test_disabled_consolidator_is_noop_and_no_table(self, store: EpisodicStore) -> None:
        _bulk_skill(store, skill_id="manipulation.grasp", n_success=50, n_failure=0)
        c = _make_consolidator(store, enabled=False)
        assert c.needs_consolidation(IDENTITY_A) is False
        result = c.consolidate(IDENTITY_A)
        assert result.status == "disabled"
        # Table never created.
        with store._lock:  # noqa: SLF001
            row = store._conn.execute(  # noqa: SLF001
                "SELECT name FROM sqlite_master WHERE type='table' AND name='semantic_facts'",
            ).fetchone()
        assert row is None

    def test_env_var_disables_via_from_env(
        self,
        store: EpisodicStore,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.setenv("AEROS_CONSOLIDATION_ENABLED", "false")
        c = SemanticConsolidator.from_env(store)
        assert c.enabled is False


# ---------------------------------------------------------------------- #
# 10. persona_adaptation event emission                                   #
# ---------------------------------------------------------------------- #


class TestPersonaAdaptationEmission:
    def test_emit_skill_confidence_increase_on_threshold_crossing(
        self,
        store: EpisodicStore,
    ) -> None:
        ticks = [datetime(2026, 5, 3, 0, 0, tzinfo=UTC)]

        def clock() -> datetime:
            return ticks[0]

        c = _make_consolidator(store, clock=clock, min_sample_size=20)
        # First batch: confidence = 12/20 = 0.6 → emits the 0.6 crossing.
        # Use min_sample = 20 and inject 12 successes — confidence = min(1, 12/20)=0.6.
        # Need to first push confidence < 0.6 then >= 0.6.
        # Pass 1: 10 rows → below MIN_SAMPLE_SIZE, no fact.
        # Pass 2: total 25 rows → confidence = min(1, 25/20)=1.0, crossing all thresholds.
        _bulk_skill(store, skill_id="manipulation.grasp", n_success=25, n_failure=0)
        c.consolidate(IDENTITY_A)
        events = store.by_kind(IDENTITY_A, "persona_adaptation")
        # First-time fact observed at confidence 1.0 → crosses 0.6, 0.8, 0.95
        assert len(events) == 3

    def test_daily_emit_cap_enforced(self, store: EpisodicStore) -> None:
        """25 distinct skills crossing into confidence 1.0 → only 20 events."""
        ticks = [datetime(2026, 5, 3, 0, 0, tzinfo=UTC)]

        def clock() -> datetime:
            return ticks[0]

        c = _make_consolidator(store, clock=clock, daily_emit_cap=20, min_sample_size=20)
        # Each unique skill fact crosses 0.6/0.8/0.95 = 3 events, but we
        # cap at 20. Use 7 distinct skills → 21 raw events → cap to 20.
        for i in range(7):
            _bulk_skill(store, skill_id=f"skill_{i}", n_success=20, n_failure=0)
        c.consolidate(IDENTITY_A)
        events = store.by_kind(IDENTITY_A, "persona_adaptation")
        assert len(events) == 20

    def test_object_property_does_not_emit(self, store: EpisodicStore) -> None:
        for w in range(100, 150, 2):
            _append(
                store,
                kind="execution_result",
                payload={
                    "object_id": "glass_cup",
                    "property": "weight",
                    "value": w,
                    "unit": "g",
                },
            )
        c = _make_consolidator(store)
        result = c.consolidate(IDENTITY_A)
        assert result.facts_upserted == 1
        assert result.events_emitted == 0
        assert store.by_kind(IDENTITY_A, "persona_adaptation") == []


# ---------------------------------------------------------------------- #
# 11. Threshold trigger fires from runtime writes                        #
# ---------------------------------------------------------------------- #


class TestThresholdHotPathTrigger:
    """The 100-event threshold MUST fire from ordinary record() writes,
    not just from a manual consolidate_if_needed() call. Pins the prior
    regression: a running bridge accumulating 100+ new episodic rows and
    leaving semantic_facts stale until restart.
    """

    def test_threshold_triggers_from_agent_record_path_only(
        self,
        tmp_path: Path,
    ) -> None:
        db = tmp_path / "episodic.db"
        manifest = _make_manifest()
        agent = PersistentAgent(manifest, episodic_capacity=10_000, episodic_db=db)
        try:
            initial_hash = agent.identity_hash
            store = agent.episodic.store
            assert store is not None

            # Threshold = 50 to keep the test fast; the wiring is identical.
            consolidator = _make_consolidator(
                store,
                threshold=50,
                min_sample_size=20,
            )
            # Wire the hook the same way the bridge lifespan does.
            agent.attach_post_record_hook(
                lambda: consolidator.consolidate_if_needed(initial_hash),
            )

            # 49 record() calls — threshold not yet crossed; no marker, no facts.
            for _ in range(49):
                agent.record(
                    kind="execution_result",
                    payload={"skill_id": "manipulation.grasp", "outcome": "success"},
                )
            assert store.by_kind(initial_hash, "consolidation_run") == []
            with store._lock:  # noqa: SLF001
                pre_count_row = store._conn.execute(  # noqa: SLF001
                    "SELECT COUNT(*) FROM semantic_facts WHERE identity_hash = ?",
                    (initial_hash,),
                ).fetchone()
            # semantic_facts table is created lazily by needs_consolidation()
            # on first call — count may be 0, but no rows yet.
            assert pre_count_row[0] == 0

            # 50th record() crosses the threshold and the hook fires
            # consolidate(). NO restart, NO direct consolidator.consolidate().
            agent.record(
                kind="execution_result",
                payload={"skill_id": "manipulation.grasp", "outcome": "success"},
            )

            # Marker present, exactly one consolidation_run row.
            markers = store.by_kind(initial_hash, "consolidation_run")
            assert len(markers) == 1
            assert markers[0][4]["facts_upserted"] == 1

            # semantic_facts row materialised for the skill we recorded.
            facts = _select_facts(
                store,
                initial_hash,
                SemanticFactKind.SKILL_SUCCESS_RATE,
            )
            assert len(facts) == 1
            assert facts[0]["fact_key"] == "manipulation.grasp"
            assert facts[0]["value_json"]["n"] == 50
            assert facts[0]["confidence"] == 1.0

            # Identity invariant intact across the auto-fired consolidation.
            assert agent.identity_hash == initial_hash
            assert agent.identity_drift() == 0.0
        finally:
            agent.close()

    def test_post_record_hook_failure_does_not_break_record(
        self,
        tmp_path: Path,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        """A faulty hook must not poison the agent write path."""
        db = tmp_path / "episodic.db"
        agent = PersistentAgent(_make_manifest(), episodic_db=db)
        try:

            def boom() -> None:
                raise RuntimeError("simulated layer-2 fault")

            agent.attach_post_record_hook(boom)
            # The exception is logged but the record still commits.
            agent.record(kind="execution_result", payload={"x": 1})
            assert len(agent.episodic) == 1
        finally:
            agent.close()

    def test_attach_none_detaches_hook(self, tmp_path: Path) -> None:
        db = tmp_path / "episodic.db"
        agent = PersistentAgent(_make_manifest(), episodic_db=db)
        try:
            calls = [0]

            def hook() -> None:
                calls[0] += 1

            agent.attach_post_record_hook(hook)
            agent.record(kind="x", payload={})
            assert calls[0] == 1
            agent.attach_post_record_hook(None)
            agent.record(kind="x", payload={})
            assert calls[0] == 1  # not incremented again
        finally:
            agent.close()


# ---------------------------------------------------------------------- #
# Helpers                                                                 #
# ---------------------------------------------------------------------- #


def _select_facts(
    store: EpisodicStore,
    identity_hash: str,
    kind: SemanticFactKind | None = None,
) -> list[dict[str, Any]]:
    import json

    sql = (
        "SELECT fact_type, fact_key, value_json, confidence, source_count, "
        "sources_json, timestamp_first_observed, timestamp_last_updated "
        "FROM semantic_facts WHERE identity_hash = ?"
    )
    params: tuple = (identity_hash,)
    if kind is not None:
        sql += " AND fact_type = ?"
        params = (identity_hash, kind.value)
    sql += " ORDER BY id ASC"
    with store._lock:  # noqa: SLF001
        rows = store._conn.execute(sql, params).fetchall()  # noqa: SLF001
    return [
        {
            "fact_type": r[0],
            "fact_key": r[1],
            "value_json": json.loads(r[2]),
            "confidence": r[3],
            "source_count": r[4],
            "sources": json.loads(r[5]),
            "timestamp_first_observed": r[6],
            "timestamp_last_updated": r[7],
        }
        for r in rows
    ]

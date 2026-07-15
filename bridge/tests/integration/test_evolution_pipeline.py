"""Integration tests for shadow execution wiring.

Pins three contracts:
  * Default (validator-only) mode is byte-compatible with the historical
    sync path —
    POST /api/evolution/upgrade returns 200 with the active flip applied
    inline. No job_id surfaces.
  * Shadow mode returns 202 + job_id, walks the pipeline through
    pending → validating → shadow_running → shadow_passed → promoted,
    and only flips active_ecm_versions after shadow passes.
  * A divergence injected at the shadow stage rejects the upgrade,
    leaves active_ecm_versions untouched, and emits an
    upgrade_rejected audit row.
  * Polling an unknown job id returns 404.

The conftest in this directory replaces the validator with a permissive
one (aggressive persona + accept_unsoaked_ecm=True), so soak / major-bump
checks don't shadow the pipeline path under test.
"""

from __future__ import annotations

import pytest
from httpx import ASGITransport, AsyncClient

from aeros.runtime.persona import PersonaProfile
from bridge.app.aeros.evolution_pipeline import (
    CanaryConfig,
    CanaryMetrics,
    EvolutionJobStore,
    EvolutionPipeline,
    JobStatus,
    PipelineMode,
    pipeline_mode_from_env,
)
from bridge.app.aeros.evolution_validator import UpgradeValidator
from bridge.app.aeros.shadow_replay import ShadowReplay
from bridge.app.main import app, lifespan


# ---------------------------------------------------------------------------
# Pure-unit checks for the env-flag parser and JobStatus state machine
# ---------------------------------------------------------------------------


def test_pipeline_mode_default_is_validator() -> None:
    assert pipeline_mode_from_env({}) is PipelineMode.VALIDATOR


def test_pipeline_mode_unset_env_is_validator() -> None:
    # Empty value (or whitespace) should fall back to validator, not error.
    assert pipeline_mode_from_env({"AEROS_EVOLUTION_PIPELINE": ""}) is PipelineMode.VALIDATOR
    assert pipeline_mode_from_env({"AEROS_EVOLUTION_PIPELINE": "  "}) is PipelineMode.VALIDATOR


def test_pipeline_mode_shadow() -> None:
    mode = pipeline_mode_from_env({"AEROS_EVOLUTION_PIPELINE": "shadow"})
    assert mode is PipelineMode.SHADOW
    assert mode.runs_shadow is True


def test_pipeline_mode_full_runs_shadow() -> None:
    # canary/full must also exercise the shadow stage.
    assert pipeline_mode_from_env({"AEROS_EVOLUTION_PIPELINE": "canary"}).runs_shadow
    assert pipeline_mode_from_env({"AEROS_EVOLUTION_PIPELINE": "full"}).runs_shadow


def test_pipeline_mode_unknown_falls_back_to_validator() -> None:
    # Typo should not silently change semantics.
    assert (
        pipeline_mode_from_env({"AEROS_EVOLUTION_PIPELINE": "shaadow"})
        is PipelineMode.VALIDATOR
    )


def test_jobstatus_terminal_set() -> None:
    assert JobStatus.PROMOTED.is_terminal
    assert JobStatus.SHADOW_FAILED.is_terminal
    assert JobStatus.ROLLED_BACK.is_terminal
    assert JobStatus.REJECTED.is_terminal
    assert JobStatus.FAILED.is_terminal
    assert not JobStatus.PENDING.is_terminal
    assert not JobStatus.SHADOW_RUNNING.is_terminal
    # canary_running and canary_promoted are transient — pipeline pushes
    # PROMOTED right after canary_promoted lands, but the state itself is
    # not terminal (the job continues to the promoted state).
    assert not JobStatus.CANARY_RUNNING.is_terminal
    assert not JobStatus.CANARY_PROMOTED.is_terminal


def test_pipeline_mode_canary_runs_canary() -> None:
    assert pipeline_mode_from_env({"AEROS_EVOLUTION_PIPELINE": "canary"}).runs_canary
    assert pipeline_mode_from_env({"AEROS_EVOLUTION_PIPELINE": "full"}).runs_canary
    assert not pipeline_mode_from_env({"AEROS_EVOLUTION_PIPELINE": "shadow"}).runs_canary
    assert not pipeline_mode_from_env({}).runs_canary


# ---------------------------------------------------------------------------
# Pure-unit checks for CanaryConfig.evaluate
# ---------------------------------------------------------------------------


def test_canary_evaluate_passes_with_clean_metrics() -> None:
    cfg = CanaryConfig(min_success_rate=0.9, max_drift_events=0, min_intents=1)
    metrics = CanaryMetrics(intents_observed=10, success_rate=1.0, drift_events=0)
    passed, reason = cfg.evaluate(metrics)
    assert passed is True
    assert "success_rate=1.00" in reason


def test_canary_evaluate_rejects_on_drift() -> None:
    cfg = CanaryConfig(max_drift_events=0)
    metrics = CanaryMetrics(intents_observed=5, success_rate=1.0, drift_events=2)
    passed, reason = cfg.evaluate(metrics)
    assert passed is False
    assert "drift" in reason.lower()


def test_canary_evaluate_rejects_on_low_success_rate() -> None:
    cfg = CanaryConfig(min_success_rate=0.9)
    metrics = CanaryMetrics(intents_observed=10, success_rate=0.5, drift_events=0)
    passed, reason = cfg.evaluate(metrics)
    assert passed is False
    assert "success_rate" in reason


def test_canary_evaluate_rejects_when_below_min_intents() -> None:
    cfg = CanaryConfig(min_intents=5)
    metrics = CanaryMetrics(intents_observed=2, success_rate=1.0, drift_events=0)
    passed, reason = cfg.evaluate(metrics)
    assert passed is False
    assert "min_intents" in reason


def test_canary_evaluate_passes_inconclusive_with_zero_min_intents() -> None:
    """Default min_intents=0: a clean (no-traffic) window promotes."""
    cfg = CanaryConfig(min_intents=0)
    metrics = CanaryMetrics(intents_observed=0, success_rate=None, drift_events=0)
    passed, reason = cfg.evaluate(metrics)
    assert passed is True
    assert "inconclusive" in reason.lower()


def test_canary_config_from_env_overrides() -> None:
    cfg = CanaryConfig.from_env(
        {
            "AEROS_CANARY_WINDOW_SECONDS": "1.5",
            "AEROS_CANARY_MIN_SUCCESS_RATE": "0.75",
            "AEROS_CANARY_MAX_DRIFT_EVENTS": "3",
            "AEROS_CANARY_MIN_INTENTS": "1",
            "AEROS_CANARY_POLL_INTERVAL_SECONDS": "0.5",
        }
    )
    assert cfg.window_seconds == 1.5
    assert cfg.min_success_rate == 0.75
    assert cfg.max_drift_events == 3
    assert cfg.min_intents == 1
    assert cfg.poll_interval_seconds == 0.5


# ---------------------------------------------------------------------------
# RollbackMonitor mid-window evaluation
# ---------------------------------------------------------------------------


def test_evaluate_mid_window_fires_on_drift() -> None:
    """Drift events trigger short-circuit immediately, regardless of intents."""
    cfg = CanaryConfig(max_drift_events=0, min_intents=10)
    metrics = CanaryMetrics(intents_observed=0, success_rate=None, drift_events=2)
    verdict = cfg.evaluate_mid_window(metrics)
    assert verdict is not None
    assert verdict[0] is False
    assert "drift" in verdict[1].lower()


def test_evaluate_mid_window_holds_on_inconclusive() -> None:
    """No traffic, no drift — keep waiting (returns None)."""
    cfg = CanaryConfig()
    metrics = CanaryMetrics(intents_observed=0, success_rate=None, drift_events=0)
    assert cfg.evaluate_mid_window(metrics) is None


def test_evaluate_mid_window_holds_below_threshold_intents() -> None:
    """Even with low success_rate, keep waiting until evidence accumulates."""
    cfg = CanaryConfig(min_success_rate=0.9, min_intents=5)
    metrics = CanaryMetrics(intents_observed=2, success_rate=0.0, drift_events=0)
    assert cfg.evaluate_mid_window(metrics) is None


def test_evaluate_mid_window_fires_after_threshold_intents() -> None:
    """Past min_intents with sustained low success rate, short-circuit."""
    cfg = CanaryConfig(min_success_rate=0.9, min_intents=3)
    metrics = CanaryMetrics(intents_observed=5, success_rate=0.4, drift_events=0)
    verdict = cfg.evaluate_mid_window(metrics)
    assert verdict is not None
    assert verdict[0] is False
    assert "success_rate" in verdict[1]


def test_evaluate_mid_window_promotes_min_intents_zero_to_one() -> None:
    """When min_intents=0, mid-window still requires at least 1 intent
    of evidence before firing on success_rate (you can't fail a window
    based on a single fluky intent until at least one lands)."""
    cfg = CanaryConfig(min_success_rate=0.9, min_intents=0)
    # Zero intents — keep waiting.
    assert cfg.evaluate_mid_window(
        CanaryMetrics(intents_observed=0, success_rate=None, drift_events=0)
    ) is None
    # One intent failed — fire (intents_observed >= max(min_intents, 1)).
    verdict = cfg.evaluate_mid_window(
        CanaryMetrics(intents_observed=1, success_rate=0.0, drift_events=0)
    )
    assert verdict is not None and verdict[0] is False


# ---------------------------------------------------------------------------
# JobStore basic concurrency contract
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_jobstore_create_get_update_round_trip() -> None:
    store = EvolutionJobStore()
    job = await store.create(
        capability="manipulation.grasp", from_version="1.0.0", to_version="1.1.0"
    )
    assert job.status is JobStatus.PENDING
    fetched = await store.get(job.job_id)
    assert fetched is not None
    assert fetched.to_version == "1.1.0"
    updated = await store.update(
        job.job_id, status=JobStatus.SHADOW_RUNNING, current_stage="shadow_running"
    )
    assert updated is not None
    assert updated.status is JobStatus.SHADOW_RUNNING


@pytest.mark.asyncio
async def test_jobstore_get_unknown_returns_none() -> None:
    store = EvolutionJobStore()
    assert await store.get("does-not-exist") is None


# ---------------------------------------------------------------------------
# /api/evolution/upgrade — default (validator-only) mode is unchanged
# ---------------------------------------------------------------------------


@pytest.fixture
async def validator_client():
    """Default lifespan: AEROS_EVOLUTION_PIPELINE unset → validator mode."""
    async with lifespan(app):
        permissive = PersonaProfile(
            name="test-permissive",
            risk_appetite="aggressive",
            accept_unsoaked_ecm=True,
        )
        app.state.upgrade_validator = UpgradeValidator(persona=permissive)
        # Force validator-only regardless of host env.
        app.state.evolution_pipeline_mode = PipelineMode.VALIDATOR
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as c:
            yield c


@pytest.mark.asyncio
async def test_validator_only_mode_flips_active_inline(validator_client) -> None:
    """Legacy-path parity: 200 OK, no job_id, active_version flipped immediately."""
    await validator_client.post(
        "/api/evolution/register",
        json={"capability": "manipulation.grasp", "version": "1.1.0"},
    )
    resp = await validator_client.post(
        "/api/evolution/upgrade",
        json={
            "capability": "manipulation.grasp",
            "version": "1.1.0",
            "force_unsoaked": True,
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["accepted"] is True
    assert body["job_id"] is None
    assert body["active_version"] == "1.1.0"
    assert body["pipeline_mode"] == "validator"


@pytest.mark.asyncio
async def test_validator_only_mode_does_not_create_jobs(validator_client) -> None:
    """No jobs should be created when validator-only mode is active."""
    await validator_client.post(
        "/api/evolution/register",
        json={"capability": "navigation.move_to", "version": "1.1.0"},
    )
    await validator_client.post(
        "/api/evolution/upgrade",
        json={
            "capability": "navigation.move_to",
            "version": "1.1.0",
            "force_unsoaked": True,
        },
    )
    assert app.state.evolution_job_store.all_ids() == []


# ---------------------------------------------------------------------------
# /api/evolution/upgrade — shadow mode promotes when no divergence
# ---------------------------------------------------------------------------


@pytest.fixture
async def shadow_client():
    """Lifespan with the pipeline mode forced to shadow for the test."""
    async with lifespan(app):
        permissive = PersonaProfile(
            name="test-permissive",
            risk_appetite="aggressive",
            accept_unsoaked_ecm=True,
        )
        app.state.upgrade_validator = UpgradeValidator(persona=permissive)
        app.state.evolution_pipeline_mode = PipelineMode.SHADOW
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as c:
            yield c


async def _wait_for_terminal(client, job_id: str, *, timeout_iters: int = 100):
    """Poll the job endpoint until terminal — TestClient runs background
    tasks after the response is returned, so the first read may still be
    pending. ASGITransport runs them inline so this loop terminates fast.
    """
    for _ in range(timeout_iters):
        resp = await client.get(f"/api/evolution/jobs/{job_id}")
        assert resp.status_code == 200
        body = resp.json()
        if body["status"] in {
            "shadow_failed",
            "rolled_back",
            "rejected",
            "promoted",
            "failed",
        }:
            return body
    raise AssertionError(f"job {job_id} did not terminate within {timeout_iters} iters")


@pytest.mark.asyncio
async def test_shadow_mode_returns_202_with_job_id(shadow_client) -> None:
    """Shadow mode: validator accept → 202 + job_id + Location header."""
    await shadow_client.post(
        "/api/evolution/register",
        json={"capability": "manipulation.grasp", "version": "1.2.0"},
    )
    resp = await shadow_client.post(
        "/api/evolution/upgrade",
        json={
            "capability": "manipulation.grasp",
            "version": "1.2.0",
            "force_unsoaked": True,
        },
    )
    assert resp.status_code == 202
    body = resp.json()
    assert body["accepted"] is True
    assert body["job_id"] is not None
    assert body["pipeline_mode"] == "shadow"
    assert resp.headers.get("location") == f"/api/evolution/jobs/{body['job_id']}"


@pytest.mark.asyncio
async def test_shadow_mode_promotes_when_no_divergence(shadow_client) -> None:
    """Default replay (no divergence) walks the job to promoted + flips active."""
    await shadow_client.post(
        "/api/evolution/register",
        json={"capability": "manipulation.grasp", "version": "1.3.0"},
    )
    pre = (await shadow_client.get("/api/evolution/active")).json()
    assert pre["manipulation.grasp"] == "1.0.0"

    resp = await shadow_client.post(
        "/api/evolution/upgrade",
        json={
            "capability": "manipulation.grasp",
            "version": "1.3.0",
            "force_unsoaked": True,
        },
    )
    job_id = resp.json()["job_id"]
    job = await _wait_for_terminal(shadow_client, job_id)

    assert job["status"] == "promoted"
    assert job["shadow_divergences"] == 0
    assert "passed" in (job["shadow_summary"] or "")

    # active_ecm_versions reflects the new version after promotion.
    after = (await shadow_client.get("/api/evolution/active")).json()
    assert after["manipulation.grasp"] == "1.3.0"

    # Audit chain shows an upgrade row written by the pipeline's promote_fn.
    audit = (await shadow_client.get("/api/evolution/audit")).json()
    assert any(
        row["action"] == "upgrade"
        and row["capability"] == "manipulation.grasp"
        and row["to_version"] == "1.3.0"
        for row in audit
    )


# ---------------------------------------------------------------------------
# /api/evolution/upgrade — shadow mode rejects on divergence + does not flip
# ---------------------------------------------------------------------------


@pytest.fixture
async def shadow_client_with_divergent_replay():
    """Like shadow_client, but the ShadowReplay is wrapped to inject a
    divergent new-verdict — every replay reports a regression."""
    async with lifespan(app):
        permissive = PersonaProfile(
            name="test-permissive",
            risk_appetite="aggressive",
            accept_unsoaked_ecm=True,
        )
        app.state.upgrade_validator = UpgradeValidator(persona=permissive)
        app.state.evolution_pipeline_mode = PipelineMode.SHADOW

        # Seed a fake recorded execution so the replay has something to diff.
        # Without recorded traffic, ShadowReplay short-circuits to passed=True.
        app.state.execution_store["seed-1"] = {
            "intent": {
                "intent_id": "seed-intent-1",
                "requested_capability": "manipulation.grasp",
                "proposed_skills": [{"capability": "manipulation.grasp"}],
            },
            "decision": {"final_verdict": "execute", "modifications": []},
            "execution_result": {"success": True},
            "status": "done",
        }

        original_replay: ShadowReplay = app.state.evolution_shadow_replay
        original_run = original_replay.run

        async def divergent_run(
            *, capability: str, target_version: str, **kwargs
        ):
            # Force a divergent new-verdict so DiffEngine flags every replay.
            def _flip(record):
                return {"final_verdict": "deny", "modifications": 1}

            return await original_run(
                capability=capability,
                target_version=target_version,
                new_verdict_fn=_flip,
            )

        original_replay.run = divergent_run  # type: ignore[method-assign]

        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as c:
            yield c


@pytest.mark.asyncio
async def test_shadow_mode_rejects_on_divergence(
    shadow_client_with_divergent_replay,
) -> None:
    """A divergent replay must end in shadow_failed; active_version stays put."""
    client = shadow_client_with_divergent_replay
    await client.post(
        "/api/evolution/register",
        json={"capability": "manipulation.grasp", "version": "1.4.0"},
    )
    pre_active = (await client.get("/api/evolution/active")).json()[
        "manipulation.grasp"
    ]

    resp = await client.post(
        "/api/evolution/upgrade",
        json={
            "capability": "manipulation.grasp",
            "version": "1.4.0",
            "force_unsoaked": True,
        },
    )
    assert resp.status_code == 202
    job_id = resp.json()["job_id"]
    job = await _wait_for_terminal(client, job_id)

    assert job["status"] == "shadow_failed"
    assert job["shadow_divergences"] >= 1
    assert "failed" in (job["shadow_summary"] or "").lower()

    # Active version unchanged — no rollback because no flip happened.
    after_active = (await client.get("/api/evolution/active")).json()[
        "manipulation.grasp"
    ]
    assert after_active == pre_active

    # Audit row records the rejection.
    audit = (await client.get("/api/evolution/audit")).json()
    rejected = [
        row
        for row in audit
        if row["action"] == "upgrade_rejected"
        and row["to_version"] == "1.4.0"
    ]
    assert rejected, "expected an upgrade_rejected audit row from the pipeline"


# ---------------------------------------------------------------------------
# /api/evolution/jobs/{job_id} — 404 for unknown id
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_unknown_job_id_returns_404(validator_client) -> None:
    resp = await validator_client.get("/api/evolution/jobs/does-not-exist")
    assert resp.status_code == 404
    assert "not found" in resp.json()["detail"].lower()


# ---------------------------------------------------------------------------
# /api/evolution/upgrade — canary mode
# ---------------------------------------------------------------------------


def _fast_canary_config(*, min_intents: int = 0) -> CanaryConfig:
    """Subsecond window so tests don't hang. Permissive thresholds."""
    return CanaryConfig(
        window_seconds=0.05,
        min_success_rate=0.9,
        max_drift_events=0,
        min_intents=min_intents,
    )


@pytest.fixture
async def canary_client():
    """Lifespan with pipeline mode forced to canary + fast window."""
    async with lifespan(app):
        permissive = PersonaProfile(
            name="test-permissive",
            risk_appetite="aggressive",
            accept_unsoaked_ecm=True,
        )
        app.state.upgrade_validator = UpgradeValidator(persona=permissive)
        app.state.evolution_pipeline_mode = PipelineMode.CANARY
        app.state.evolution_canary_config = _fast_canary_config()
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as c:
            yield c


@pytest.mark.asyncio
async def test_canary_mode_promotes_with_no_traffic(canary_client) -> None:
    """Clean window with zero observed intents promotes (default permissive)."""
    await canary_client.post(
        "/api/evolution/register",
        json={"capability": "manipulation.grasp", "version": "1.5.0"},
    )
    resp = await canary_client.post(
        "/api/evolution/upgrade",
        json={
            "capability": "manipulation.grasp",
            "version": "1.5.0",
            "force_unsoaked": True,
        },
    )
    assert resp.status_code == 202
    body = resp.json()
    assert body["pipeline_mode"] == "canary"
    job_id = body["job_id"]
    assert job_id is not None

    job = await _wait_for_terminal(canary_client, job_id)
    assert job["status"] == "promoted"
    assert job["canary_started_at"] is not None
    assert job["canary_completed_at"] is not None
    assert job["canary_window_seconds"] == 0.05
    assert job["canary_intents_observed"] == 0
    assert job["canary_summary"] is not None

    after = (await canary_client.get("/api/evolution/active")).json()
    assert after["manipulation.grasp"] == "1.5.0"


@pytest.mark.asyncio
async def test_canary_mode_rolls_back_on_drift(canary_client) -> None:
    """Drift_detected events during the window force a rollback."""
    await canary_client.post(
        "/api/evolution/register",
        json={"capability": "manipulation.grasp", "version": "1.6.0"},
    )
    pre_active = (await canary_client.get("/api/evolution/active")).json()[
        "manipulation.grasp"
    ]

    # Seed an execution_store entry that the metrics provider will see as
    # a drift event during the canary window. The provider keys on
    # capability membership in effective_intent.proposed_skills; entries
    # without an explicit timestamp pass the post-canary-start filter
    # (treated as in-window).
    app.state.execution_store["drift-1"] = {
        "intent": {"intent_id": "drift-intent", "proposed_skills": []},
        "effective_intent": {
            "intent_id": "drift-intent",
            "proposed_skills": [{"skill_id": "manipulation.grasp"}],
        },
        "decision": {"final_verdict": "execute"},
        "execution_result": {
            "success": True,
            "trace": [{"event_type": "drift_detected", "stage": "watcher"}],
        },
        "status": "done",
    }

    resp = await canary_client.post(
        "/api/evolution/upgrade",
        json={
            "capability": "manipulation.grasp",
            "version": "1.6.0",
            "force_unsoaked": True,
        },
    )
    job_id = resp.json()["job_id"]
    job = await _wait_for_terminal(canary_client, job_id)

    assert job["status"] == "rolled_back"
    assert job["canary_drift_events"] >= 1
    assert "drift" in (job["rollback_reason"] or "").lower()

    # Active version reverted to the pre-upgrade version.
    after_active = (await canary_client.get("/api/evolution/active")).json()[
        "manipulation.grasp"
    ]
    assert after_active == pre_active

    # Audit chain shows both the canary upgrade AND the subsequent rollback.
    audit = (await canary_client.get("/api/evolution/audit")).json()
    rolled_back = [row for row in audit if row["action"] == "rollback"]
    assert rolled_back, "expected a rollback audit row from the canary failure"


@pytest.mark.asyncio
async def test_canary_mode_short_circuits_mid_window_on_drift() -> None:
    """Mid-window polling fires the rollback BEFORE the soak window
    elapses when drift events are present from the start. The job's
    canary_summary should mention "mid-window" in its reason."""
    import time as _time

    async with lifespan(app):
        permissive = PersonaProfile(
            name="test-permissive",
            risk_appetite="aggressive",
            accept_unsoaked_ecm=True,
        )
        app.state.upgrade_validator = UpgradeValidator(persona=permissive)
        app.state.evolution_pipeline_mode = PipelineMode.CANARY
        # 2-second window with 0.05s polls — short-circuit must fire
        # within the first poll, well before the 2s window completes.
        app.state.evolution_canary_config = CanaryConfig(
            window_seconds=2.0,
            min_success_rate=0.9,
            max_drift_events=0,
            min_intents=0,
            poll_interval_seconds=0.05,
        )

        # Seed a drift event so the first poll's metrics_provider sees it.
        app.state.execution_store["drift-mid"] = {
            "intent": {"intent_id": "drift-mid", "proposed_skills": []},
            "effective_intent": {
                "proposed_skills": [{"skill_id": "manipulation.grasp"}]
            },
            "decision": {"final_verdict": "execute"},
            "execution_result": {
                "success": True,
                "trace": [{"event_type": "drift_detected", "stage": "watcher"}],
            },
            "status": "done",
        }

        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            await client.post(
                "/api/evolution/register",
                json={"capability": "manipulation.grasp", "version": "1.9.0"},
            )

            t0 = _time.monotonic()
            resp = await client.post(
                "/api/evolution/upgrade",
                json={
                    "capability": "manipulation.grasp",
                    "version": "1.9.0",
                    "force_unsoaked": True,
                },
            )
            job_id = resp.json()["job_id"]
            job = await _wait_for_terminal(client, job_id)
            elapsed = _time.monotonic() - t0

            assert job["status"] == "rolled_back"
            # Mid-window short-circuit must complete well under the
            # 2-second window. Allow generous slack for CI noise.
            assert elapsed < 1.5, (
                f"canary did not short-circuit; elapsed={elapsed:.2f}s "
                f"(expected << window=2.0s)"
            )
            assert "mid-window" in (job["canary_summary"] or "")


@pytest.mark.asyncio
async def test_canary_mode_audit_records_canary_promotion(canary_client) -> None:
    """The audit chain shows a canary upgrade row (action=upgrade with
    'shadow run passed' reason) — the same audit row the shadow path
    writes when it provisionally promotes. Distinguishes canary success
    from a plain shadow promotion via the job's canary_summary field."""
    await canary_client.post(
        "/api/evolution/register",
        json={"capability": "manipulation.grasp", "version": "1.8.0"},
    )
    resp = await canary_client.post(
        "/api/evolution/upgrade",
        json={
            "capability": "manipulation.grasp",
            "version": "1.8.0",
            "force_unsoaked": True,
        },
    )
    job_id = resp.json()["job_id"]
    job = await _wait_for_terminal(canary_client, job_id)
    assert job["status"] == "promoted"
    assert job["canary_summary"] is not None
    # canary_promoted appears in the audit_events log inside the job.
    assert any("canary_promoted" in e for e in job["audit_events"])


# ---------------------------------------------------------------------------
# Regression — concurrent same-capability upgrade returns 409.
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_jobstore_find_active_for_capability_returns_only_non_terminal() -> None:
    """find_active_for_capability is the gate the upgrade route uses to
    refuse concurrent same-capability upgrades. Test it directly so the
    pipeline-level race that depends on async task scheduling doesn't
    decide whether the gate is correct."""
    store = EvolutionJobStore()

    # Empty store → None.
    assert await store.find_active_for_capability("manipulation.grasp") is None

    # Create a pending job for grasp; it should be returned.
    pending = await store.create(
        capability="manipulation.grasp", from_version="1.0.0", to_version="1.1.0"
    )
    found = await store.find_active_for_capability("manipulation.grasp")
    assert found is not None
    assert found.job_id == pending.job_id

    # Move it to a terminal state; query returns None again.
    await store.update(pending.job_id, status=JobStatus.PROMOTED)
    assert await store.find_active_for_capability("manipulation.grasp") is None

    # A non-terminal job for a different capability is invisible.
    await store.create(
        capability="navigation.move_to", from_version="1.0.0", to_version="1.1.0"
    )
    assert await store.find_active_for_capability("manipulation.grasp") is None
    assert (
        await store.find_active_for_capability("navigation.move_to")
    ) is not None


@pytest.mark.asyncio
async def test_concurrent_same_capability_upgrade_returns_409() -> None:
    """A second upgrade arriving while a first is non-terminal is refused
    with 409 + the existing job_id in the Location header. Different
    capabilities can still proceed independently.

    The test seeds a non-terminal job directly in the store rather than
    racing against the canary pipeline's wall-clock — the gate behaviour
    is independent of how long the canary takes, and pipeline timing
    is covered by the canary-mode tests above.
    """
    async with lifespan(app):
        permissive = PersonaProfile(
            name="test-permissive",
            risk_appetite="aggressive",
            accept_unsoaked_ecm=True,
        )
        app.state.upgrade_validator = UpgradeValidator(persona=permissive)
        app.state.evolution_pipeline_mode = PipelineMode.CANARY

        # Seed a CANARY_RUNNING job directly so the upgrade route sees a
        # non-terminal job for this capability without waiting on a real
        # canary cycle.
        seeded = await app.state.evolution_job_store.create(
            capability="manipulation.grasp",
            from_version="1.0.0",
            to_version="1.5.0",
        )
        await app.state.evolution_job_store.update(
            seeded.job_id,
            status=JobStatus.CANARY_RUNNING,
            current_stage="canary_running",
        )

        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            await client.post(
                "/api/evolution/register",
                json={"capability": "manipulation.grasp", "version": "2.2.0"},
            )

            second = await client.post(
                "/api/evolution/upgrade",
                json={
                    "capability": "manipulation.grasp",
                    "version": "2.2.0",
                    "force_unsoaked": True,
                },
            )
            assert second.status_code == 409
            body = second.json()
            assert body["accepted"] is False
            assert body["job_id"] == seeded.job_id
            assert "already in flight" in body["message"]
            assert (
                second.headers.get("location")
                == f"/api/evolution/jobs/{seeded.job_id}"
            )

            # Different capability — should still go through.
            await client.post(
                "/api/evolution/register",
                json={"capability": "navigation.move_to", "version": "2.0.0"},
            )
            other = await client.post(
                "/api/evolution/upgrade",
                json={
                    "capability": "navigation.move_to",
                    "version": "2.0.0",
                    "force_unsoaked": True,
                },
            )
            # navigation.move_to has no in-flight job, so this passes the
            # gate. It then takes the canary async path because the mode
            # is CANARY → 202.
            assert other.status_code == 202


# ---------------------------------------------------------------------------
# Regression — provisional promote + exception inside canary body
# triggers rollback (does NOT leave the new version active).
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_canary_crash_after_provisional_promote_rolls_back() -> None:
    """If metrics_provider raises after the provisional promote, the
    pipeline must roll back the active version + record rolled_back —
    NOT leave the new version active and mark the job 'failed'."""
    async with lifespan(app):
        permissive = PersonaProfile(
            name="test-permissive",
            risk_appetite="aggressive",
            accept_unsoaked_ecm=True,
        )
        app.state.upgrade_validator = UpgradeValidator(persona=permissive)
        app.state.evolution_pipeline_mode = PipelineMode.CANARY
        app.state.evolution_canary_config = CanaryConfig(
            window_seconds=0.5,
            poll_interval_seconds=0.05,
            min_intents=0,
        )

        # Replace the bound metrics provider with one that raises on the
        # first poll. The route uses _build_evolution_pipeline which
        # captures state at call time; patch the routes-level builder
        # via monkey-injection on the state itself.
        from bridge.app.aeros.evolution_pipeline import EvolutionPipeline

        original_builder = None
        from bridge.app.api import routes as routes_mod

        original_builder = routes_mod._build_evolution_pipeline

        def _builder_with_crashing_metrics(state):
            pipeline = original_builder(state)

            def _bad_metrics(capability, since):
                raise RuntimeError("metrics_provider blew up")

            pipeline._metrics_provider = _bad_metrics
            return pipeline

        routes_mod._build_evolution_pipeline = _builder_with_crashing_metrics
        try:
            transport = ASGITransport(app=app)
            async with AsyncClient(
                transport=transport, base_url="http://test"
            ) as client:
                await client.post(
                    "/api/evolution/register",
                    json={"capability": "manipulation.grasp", "version": "3.5.0"},
                )
                pre_active = (await client.get("/api/evolution/active")).json()[
                    "manipulation.grasp"
                ]

                resp = await client.post(
                    "/api/evolution/upgrade",
                    json={
                        "capability": "manipulation.grasp",
                        "version": "3.5.0",
                        "force_unsoaked": True,
                    },
                )
                job_id = resp.json()["job_id"]
                job = await _wait_for_terminal(client, job_id)

                # The job must end in rolled_back, NOT failed.
                assert job["status"] == "rolled_back", (
                    f"expected rolled_back after metrics crash; got {job['status']!r}"
                )
                assert "internal error" in (job["rollback_reason"] or "").lower()

                # Active version must be reverted to the pre-upgrade value.
                after_active = (await client.get("/api/evolution/active")).json()[
                    "manipulation.grasp"
                ]
                assert after_active == pre_active

                # Audit chain must contain a rollback row.
                audit = (await client.get("/api/evolution/audit")).json()
                assert any(row["action"] == "rollback" for row in audit), (
                    "rollback audit row missing"
                )
        finally:
            routes_mod._build_evolution_pipeline = original_builder


# ---------------------------------------------------------------------------
# Regression — TZ-naive timestamps don't crash the metrics provider.
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_metrics_provider_handles_tz_naive_timestamps() -> None:
    """A record with a timezone-naive ISO timestamp must not crash the
    metrics provider; it should be normalized to UTC before the
    cutoff comparison."""
    async with lifespan(app):
        permissive = PersonaProfile(
            name="test-permissive",
            risk_appetite="aggressive",
            accept_unsoaked_ecm=True,
        )
        app.state.upgrade_validator = UpgradeValidator(persona=permissive)
        app.state.evolution_pipeline_mode = PipelineMode.CANARY
        app.state.evolution_canary_config = CanaryConfig(
            window_seconds=0.05,
            poll_interval_seconds=0.05,
            min_intents=0,
        )

        # Seed a TZ-NAIVE timestamp record (older code path simulated).
        # If the fix isn't in place, the metrics provider will raise
        # TypeError comparing naive vs aware datetimes, which would
        # bubble through the rollback-on-exception guard and cause a
        # rolled_back outcome instead of the expected promoted.
        from datetime import datetime as _dt

        naive_ts = _dt.now().replace(tzinfo=None).isoformat()
        app.state.execution_store["naive-ts"] = {
            "intent": {"intent_id": "n1", "proposed_skills": []},
            "effective_intent": {
                "intent_id": "n1",
                "proposed_skills": [{"skill_id": "manipulation.grasp"}],
            },
            "decision": {"final_verdict": "execute", "timestamp": naive_ts},
            "execution_result": {"success": True, "trace": []},
            "status": "done",
        }

        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            await client.post(
                "/api/evolution/register",
                json={"capability": "manipulation.grasp", "version": "3.6.0"},
            )
            resp = await client.post(
                "/api/evolution/upgrade",
                json={
                    "capability": "manipulation.grasp",
                    "version": "3.6.0",
                    "force_unsoaked": True,
                },
            )
            job_id = resp.json()["job_id"]
            job = await _wait_for_terminal(client, job_id)
            # Promoted, not rolled_back — the naive timestamp didn't
            # crash the metrics path.
            assert job["status"] == "promoted"


# ---------------------------------------------------------------------------
# Regression — pending_review records do not count as canary failures.
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_pending_review_records_excluded_from_canary_metrics() -> None:
    """A record stuck in pending_review must NOT count as a canary
    failure — it never dispatched to the executor, so it's not signal
    about the new version's behaviour."""
    async with lifespan(app):
        permissive = PersonaProfile(
            name="test-permissive",
            risk_appetite="aggressive",
            accept_unsoaked_ecm=True,
        )
        app.state.upgrade_validator = UpgradeValidator(persona=permissive)
        app.state.evolution_pipeline_mode = PipelineMode.CANARY
        # Strict rate threshold: any single failure would tank canary.
        app.state.evolution_canary_config = CanaryConfig(
            window_seconds=0.05,
            poll_interval_seconds=0.05,
            min_intents=0,
            min_success_rate=0.95,
        )

        # Seed a pending-review record that, before the fix, would be
        # counted as a failure (execution_result=None) and roll back
        # the canary.
        app.state.execution_store["pending-1"] = {
            "intent": {"intent_id": "pr-1", "proposed_skills": []},
            "effective_intent": {
                "intent_id": "pr-1",
                "proposed_skills": [{"skill_id": "manipulation.grasp"}],
            },
            "decision": {"final_verdict": "require_human_review"},
            "execution_result": None,
            "status": "pending_review",
        }

        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            await client.post(
                "/api/evolution/register",
                json={"capability": "manipulation.grasp", "version": "3.7.0"},
            )
            resp = await client.post(
                "/api/evolution/upgrade",
                json={
                    "capability": "manipulation.grasp",
                    "version": "3.7.0",
                    "force_unsoaked": True,
                },
            )
            job_id = resp.json()["job_id"]
            job = await _wait_for_terminal(client, job_id)
            assert job["status"] == "promoted", (
                "pending_review record was counted as a canary failure"
            )
            assert job["canary_intents_observed"] == 0, (
                "pending_review record leaked into intents_observed"
            )

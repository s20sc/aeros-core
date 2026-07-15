"""Integration tests for GET /api/agent/persona/adaptive.

Acceptance bar:

* HTTP smoke — endpoint returns 200 with the documented schema.
* Metrics — under representative test traffic, every metric in the
  documented persona-metrics set emits at least one sample. The route refreshes the
  freeze + circuit-breaker gauges + adaptive_state on each request, so
  a single GET is enough to verify the gauge surface.

The test exercises the route through the same ASGI client the
existing persona-endpoint test uses, so the lifespan-driven app.state
wiring is real (no hand-built fixtures).
"""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import pytest

from aeros.audit.signer import AuditSigner
from aeros.marketplace.signing import Keypair
from aeros.runtime.persona_emit import PERSONA_ADAPTATION_KIND
from aeros.runtime.persona_event import PersonaAdaptiveEvent
from aeros.runtime.persona_governance import RuntimeStateFile
from aeros.runtime.persona_metrics import reset_for_tests


_NOW = datetime(2026, 5, 4, 12, 0, 0, tzinfo=UTC)


def _signer() -> AuditSigner:
    kp = Keypair.generate()
    return AuditSigner(
        private_key_bytes=kp.private_key_bytes,
        public_key_bytes=kp.public_key_bytes,
    )


def _seed_persona_event(client_app, *, kind: str = "skill_confidence_decrease") -> None:
    """Drop a single signed persona_adaptation row into the agent's episodic memory.

    Signs with the lifespan-bootstrapped resident key (already in
    ``trusted_keys/`` via ``ensure_resident_keypair`` self-trust seed),
    so the route's HR-6 chain verifier accepts the row. A fresh test
    keypair would be rejected (correct production behaviour, but the
    test exercises the post-fold metrics gauges, not the trust gate).
    """
    agent = client_app.state.persistent_agent
    emitter = getattr(client_app.state, "persona_emitter", None)
    signer = emitter.signer if emitter is not None else _signer()
    event = PersonaAdaptiveEvent(
        kind=kind,
        capability="manipulation.grasp" if kind.startswith("skill_") else None,
        delta=(
            {"magnitude": 0.1}
            if kind.startswith("skill_") or kind.startswith("risk_")
            else {"severity": "medium", "reason": "test-seed"}
        ),
        triggering_cause_ids=["c-seed"],
        operator_signature=None,
        timestamp=_NOW,
    )
    sig = signer.sign(event)
    agent.record(
        kind=PERSONA_ADAPTATION_KIND,
        intent_id=None,
        summary=f"seeded {kind}",
        payload={
            "event": event.model_dump(mode="json"),
            "signature": sig.signature_hex,
            "signer_pubkey": sig.signer_pubkey_hex,
            "fingerprint": sig.fingerprint,
            "trigger": "test-seed",
            "governance_reason": "ok",
        },
    )


@pytest.fixture(autouse=True)
def _isolate_metrics() -> None:
    reset_for_tests()


@pytest.mark.asyncio
async def test_endpoint_returns_empty_view_with_no_events(client) -> None:
    resp = await client.get("/api/agent/persona/adaptive")
    assert resp.status_code == 200
    body = resp.json()
    assert "adaptive" in body
    assert body["adaptive"]["risk_appetite_actual"] == 0.5
    assert body["adaptive"]["skill_confidence"] == {}
    assert body["recent_events"] == []
    assert body["frozen"] is False
    assert body["rate_limit"]["aggregate_24h"] == 0
    assert body["rate_limit"]["circuit_breaker_active"] is False


@pytest.mark.asyncio
async def test_endpoint_includes_recent_events_after_seed(client) -> None:
    from bridge.app.main import app

    _seed_persona_event(app)
    resp = await client.get("/api/agent/persona/adaptive")
    assert resp.status_code == 200
    body = resp.json()
    assert len(body["recent_events"]) == 1
    row = body["recent_events"][0]
    assert row["event"]["kind"] == "skill_confidence_decrease"
    assert row["applied"] is True
    assert row["fingerprint"]


@pytest.mark.asyncio
async def test_endpoint_metrics_block_lists_seven_metric_names(client) -> None:
    resp = await client.get("/api/agent/persona/adaptive")
    assert resp.status_code == 200
    metrics = resp.json()["metrics"]
    assert set(metrics.keys()) == {
        "persona_adaptation_events_total",
        "persona_signature_gate_rejections_total",
        "persona_floor_clamps_total",
        "persona_rate_limit_circuit_breaker_active",
        "persona_adaptive_state",
        "persona_freeze_active",
        "persona_resolver_latency_seconds",
    }


@pytest.mark.asyncio
async def test_endpoint_refreshes_freeze_and_breaker_gauges(client, tmp_path: Path) -> None:
    """The route refreshes freeze + circuit_breaker gauges per call.

    Override ``app.state.runtime_state_path`` to a tmp_path-scoped file
    so the test does not touch ``bridge/configs/runtime_state.json``.
    """
    from bridge.app.main import app

    rs_path = tmp_path / "runtime_state.json"
    app.state.runtime_state_path = rs_path
    state_file = RuntimeStateFile(rs_path)
    identity = app.state.persistent_agent.identity_hash
    state_file.set_persona_freeze(True, identity_hash=identity)

    try:
        resp = await client.get("/api/agent/persona/adaptive")
        assert resp.status_code == 200
        body = resp.json()
        assert body["frozen"] is True
        freeze_samples = body["metrics"]["persona_freeze_active"]
        assert any(
            s["labels"] == {"identity": identity} and s["value"] == 1.0
            for s in freeze_samples
        )
        breaker_samples = body["metrics"]["persona_rate_limit_circuit_breaker_active"]
        assert any(s["labels"] == {"identity": identity} for s in breaker_samples)
    finally:
        # Lifespan shares app.state across the integration suite; clear
        # our override so subsequent tests fall back to the real default.
        delattr(app.state, "runtime_state_path")
        state_file.set_persona_freeze(False, identity_hash=identity)


@pytest.mark.asyncio
async def test_endpoint_records_resolver_latency_observation(client) -> None:
    resp = await client.get("/api/agent/persona/adaptive")
    assert resp.status_code == 200
    histo = resp.json()["metrics"]["persona_resolver_latency_seconds"]
    assert histo["count"] >= 1
    assert "0.99" in histo["quantiles"]


@pytest.mark.asyncio
async def test_endpoint_limit_param_caps_recent_events(client) -> None:
    from bridge.app.main import app

    for _ in range(5):
        _seed_persona_event(app, kind="drift_event")

    resp = await client.get("/api/agent/persona/adaptive?limit=2")
    assert resp.status_code == 200
    body = resp.json()
    assert len(body["recent_events"]) == 2


@pytest.mark.asyncio
async def test_endpoint_adaptive_state_gauge_set_after_fold(client) -> None:
    from bridge.app.main import app

    _seed_persona_event(app, kind="skill_confidence_decrease")
    resp = await client.get("/api/agent/persona/adaptive")
    assert resp.status_code == 200
    samples = resp.json()["metrics"]["persona_adaptive_state"]
    # The fold drops manipulation.grasp confidence by 0.1; the gauge
    # writes one entry per skill plus one for risk_appetite_actual.
    assert any(s["labels"] == {"field": "risk_appetite_actual"} for s in samples)
    assert any(
        s["labels"] == {"field": "skill_confidence:manipulation.grasp"}
        for s in samples
    )


@pytest.mark.asyncio
async def test_endpoint_rejects_row_signed_by_untrusted_key(client) -> None:
    """HR-6 trust gate: a row signed by a key NOT in ``trusted_keys/`` is
    rejected, the resolver returns the empty overlay, and the
    ``persona_signature_gate_rejections_total`` counter increments.

    A row whose ``signer_pubkey`` is well-formed and self-consistently
    signed but whose key is not in the host's trusted set must not
    fold — without this gate, an actor with episodic.db write access
    could fabricate a fresh keypair, sign arbitrary adaptive deltas,
    and the resolver would accept the row. The AEROS design binds chain
    signing to the Layer 3 trusted_keys infrastructure for exactly
    this reason.
    """
    from bridge.app.main import app

    # Sign with a fresh keypair that is NOT in the lifespan's trusted_keys/.
    untrusted_signer = _signer()
    agent = app.state.persistent_agent
    event = PersonaAdaptiveEvent(
        kind="skill_confidence_decrease",
        capability="manipulation.grasp",
        delta={"magnitude": 0.1},
        triggering_cause_ids=["c-untrusted"],
        operator_signature=None,
        timestamp=_NOW,
    )
    sig = untrusted_signer.sign(event)
    agent.record(
        kind=PERSONA_ADAPTATION_KIND,
        intent_id=None,
        summary="seeded untrusted",
        payload={
            "event": event.model_dump(mode="json"),
            "signature": sig.signature_hex,
            "signer_pubkey": sig.signer_pubkey_hex,
            "fingerprint": sig.fingerprint,
            "trigger": "test-untrusted-seed",
            "governance_reason": "ok",
        },
    )

    resp = await client.get("/api/agent/persona/adaptive")
    assert resp.status_code == 200
    body = resp.json()
    # Resolver fell back to the empty overlay because the chain
    # verifier rejected the row.
    assert body["adaptive"]["skill_confidence"] == {}
    rejection_samples = body["metrics"]["persona_signature_gate_rejections_total"]
    assert any(
        s["labels"].get("reason") == "chain_invalid" and s["value"] >= 1
        for s in rejection_samples
    ), f"expected chain_invalid rejection, got {rejection_samples}"

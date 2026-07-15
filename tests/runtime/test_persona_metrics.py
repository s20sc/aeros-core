"""persona_metrics — operational metrics.

Acceptance bar (the AEROS design): each metric in the fixed seven-name
set emits at least one sample under representative test traffic.

* ``persona_adaptation_events_total{kind, source}`` — counter
* ``persona_signature_gate_rejections_total{reason}`` — counter
* ``persona_floor_clamps_total{floor_kind}`` — counter
* ``persona_rate_limit_circuit_breaker_active`` — gauge
* ``persona_resolver_latency_seconds{quantile}`` — histogram
* ``persona_adaptive_state{field}`` — gauge
* ``persona_freeze_active`` — gauge

Each test resets the registry up-front so a per-metric trace is isolated
from the others and from any earlier test in the session.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest

from aeros.audit.signer import AuditSigner
from aeros.marketplace.signing import Keypair
from aeros.runtime.persistent_agent import IdentityManifest, PersistentAgent
from aeros.runtime.persona_adaptive import PersonaAdaptive
from aeros.runtime.persona_core import PersonaCore
from aeros.runtime.persona_emit import PersonaAdaptationEmitter
from aeros.runtime.persona_event import PersonaAdaptiveEvent
from aeros.runtime.persona_governance import AGGREGATE_DAILY_LIMIT
from aeros.runtime.persona_metrics import (
    get_registry,
    record_adaptive_state,
    reset_for_tests,
)
from aeros.runtime.persona_resolver import (
    ResolverRejection,
    effective_persona,
)

_NOW = datetime(2026, 5, 4, 12, 0, 0, tzinfo=UTC)


def _agent() -> PersistentAgent:
    manifest = IdentityManifest(
        system_prompt="t",
        env_policies_hash="e",
        policy_rules_hash="p",
        ecm_registry_hash="c",
        persona_hash="h",
    )
    return PersistentAgent(manifest, episodic_capacity=512)


def _signer() -> AuditSigner:
    kp = Keypair.generate()
    return AuditSigner(
        private_key_bytes=kp.private_key_bytes,
        public_key_bytes=kp.public_key_bytes,
    )


def _evt(
    kind: str = "skill_confidence_decrease",
    *,
    capability: str | None = "manipulation.grasp",
    magnitude: float = 0.1,
    severity: str = "medium",
    reason: str = "test",
    operator_signature: str | None = None,
    timestamp: datetime = _NOW,
    applied: bool = True,
) -> PersonaAdaptiveEvent:
    delta: dict[str, object]
    if kind in {"skill_confidence_decrease", "skill_confidence_increase"}:
        delta = {"magnitude": magnitude}
    elif kind in {"risk_appetite_calibration_tighten", "risk_appetite_calibration_relax"}:
        delta = {"magnitude": magnitude}
        capability = None
    elif kind == "drift_event":
        delta = {"severity": severity, "reason": reason}
        capability = None
    else:
        delta = {"magnitude": magnitude, "action_kind": "grasp"}
        capability = None
    return PersonaAdaptiveEvent(
        kind=kind,
        capability=capability,
        delta=delta,
        triggering_cause_ids=["c1"],
        operator_signature=operator_signature,
        timestamp=timestamp,
        applied=applied,
    )


@pytest.fixture(autouse=True)
def _isolate_registry() -> None:
    reset_for_tests()


# ============================================================= #
#                  adaptation_events_total                       #
# ============================================================= #


def test_emitter_increments_adaptation_events_with_automatic_source() -> None:
    em = PersonaAdaptationEmitter(_agent(), _signer(), failure_threshold=2)
    em.record_skill_failure("manipulation.grasp")
    em.record_skill_failure("manipulation.grasp")  # threshold crossing
    snapshot = get_registry().snapshot()
    samples = snapshot["persona_adaptation_events_total"]
    assert any(
        s["labels"] == {"kind": "skill_confidence_decrease", "source": "automatic"}
        and s["value"] >= 1
        for s in samples
    )


def test_drift_event_increments_adaptation_events_automatic() -> None:
    em = PersonaAdaptationEmitter(_agent(), _signer())
    em.record_drift_event(reason="manual", severity="medium")
    samples = get_registry().snapshot()["persona_adaptation_events_total"]
    assert any(
        s["labels"] == {"kind": "drift_event", "source": "automatic"} and s["value"] >= 1
        for s in samples
    )


# ============================================================= #
#               signature_gate_rejections_total                  #
# ============================================================= #


def test_resolver_increments_signature_rejection_for_unsigned_relax() -> None:
    core = PersonaCore()
    bad = _evt(kind="skill_confidence_increase", operator_signature=None)
    with pytest.raises(ResolverRejection):
        effective_persona(core, [bad])
    samples = get_registry().snapshot()["persona_signature_gate_rejections_total"]
    assert any(s["labels"] == {"reason": "signature_missing"} and s["value"] >= 1 for s in samples)


def test_resolver_increments_signature_rejection_for_chain_failure() -> None:
    core = PersonaCore()
    e = _evt(kind="skill_confidence_decrease")
    with pytest.raises(ResolverRejection):
        effective_persona(core, [e], verifier=lambda _: False)
    samples = get_registry().snapshot()["persona_signature_gate_rejections_total"]
    assert any(s["labels"] == {"reason": "chain_invalid"} and s["value"] >= 1 for s in samples)


# ============================================================= #
#                   floor_clamps_total                           #
# ============================================================= #


def test_floor_clamp_counter_increments_on_safety_floor() -> None:
    core = PersonaCore(name="t", risk_appetite="balanced")
    em = PersonaAdaptationEmitter(_agent(), _signer(), persona_core=core)
    # First emit drives the skill confidence to 0.0 (floor 0.05); the
    # next call lands applied=False with reason=floor.
    em.record_drift_event(reason="incident-1", severity="high")
    em.record_drift_event(reason="incident-2", severity="high")
    em.record_drift_event(reason="incident-3", severity="high")
    em.record_drift_event(reason="incident-4", severity="high")
    samples = get_registry().snapshot()["persona_floor_clamps_total"]
    assert any(s["labels"] == {"floor_kind": "floor"} and s["value"] >= 1 for s in samples)


# ============================================================= #
#               circuit_breaker_active gauge                     #
# ============================================================= #


def test_circuit_breaker_gauge_flips_when_aggregate_limit_crossed() -> None:
    """Emit AGGREGATE_DAILY_LIMIT events; the gauge should be 1 afterward.

    The emitter consults governance only when persona_core is supplied;
    the breaker's edge-trip notification is itself emitted under
    governance, so we drive enough rows in to cross the aggregate limit
    via direct episodic.db pre-population (mirrors how a real bridge
    accumulates the row history before the breaker trips).
    """
    agent = _agent()
    core = PersonaCore()
    # Pre-populate AGGREGATE_DAILY_LIMIT - 1 in-window rows so the next
    # auto-emit pushes the aggregate window past the ceiling.
    em = PersonaAdaptationEmitter(agent, _signer(), persona_core=core)
    for i in range(AGGREGATE_DAILY_LIMIT - 1):
        em.record_drift_event(reason=f"r{i}", severity="low")
    em.record_drift_event(reason="trips", severity="low")
    samples = get_registry().snapshot()["persona_rate_limit_circuit_breaker_active"]
    assert any(s["value"] == 1.0 for s in samples)


# ============================================================= #
#                resolver_latency_seconds                        #
# ============================================================= #


def test_resolver_latency_histogram_records_at_least_one_observation() -> None:
    core = PersonaCore()
    effective_persona(core, ())
    snapshot = get_registry().snapshot()["persona_resolver_latency_seconds"]
    assert snapshot["count"] >= 1
    assert snapshot["sum"] >= 0.0
    assert "0.50" in snapshot["quantiles"]
    assert "0.99" in snapshot["quantiles"]


def test_resolver_latency_grows_with_more_calls() -> None:
    core = PersonaCore()
    for _ in range(5):
        effective_persona(core, ())
    snapshot = get_registry().snapshot()["persona_resolver_latency_seconds"]
    assert snapshot["count"] >= 5


# ============================================================= #
#                 adaptive_state gauge                           #
# ============================================================= #


def test_adaptive_state_gauge_records_risk_appetite_after_fold() -> None:
    core = PersonaCore(risk_appetite="balanced")
    e = _evt(kind="risk_appetite_calibration_tighten", magnitude=0.1)
    effective_persona(core, [e])
    samples = get_registry().snapshot()["persona_adaptive_state"]
    assert any(s["labels"] == {"field": "risk_appetite_actual"} for s in samples)


def test_adaptive_state_gauge_records_per_skill_confidence() -> None:
    record_adaptive_state(PersonaAdaptive(skill_confidence={"manipulation.grasp": 0.8}))
    samples = get_registry().snapshot()["persona_adaptive_state"]
    assert any(
        s["labels"] == {"field": "skill_confidence:manipulation.grasp"}
        and s["value"] == pytest.approx(0.8)
        for s in samples
    )


# ============================================================= #
#                  freeze_active gauge                           #
# ============================================================= #


def test_freeze_gauge_set_via_registry() -> None:
    # The CLI freeze command is end-to-end-tested in test_persona_freeze_cli;
    # here we exercise the gauge primitive directly so the metric is
    # observed under unit-test traffic.
    get_registry().set_freeze_active(True, identity_hash="agent-A")
    samples = get_registry().snapshot()["persona_freeze_active"]
    assert any(s["labels"] == {"identity": "agent-A"} and s["value"] == 1.0 for s in samples)
    get_registry().set_freeze_active(False, identity_hash="agent-A")
    samples = get_registry().snapshot()["persona_freeze_active"]
    assert any(s["labels"] == {"identity": "agent-A"} and s["value"] == 0.0 for s in samples)


# ============================================================= #
#                    snapshot shape                              #
# ============================================================= #


def test_snapshot_exposes_all_seven_metric_names() -> None:
    snap = get_registry().snapshot()
    assert set(snap.keys()) == {
        "persona_adaptation_events_total",
        "persona_signature_gate_rejections_total",
        "persona_floor_clamps_total",
        "persona_rate_limit_circuit_breaker_active",
        "persona_adaptive_state",
        "persona_freeze_active",
        "persona_resolver_latency_seconds",
    }


def test_reset_for_tests_clears_all_samples() -> None:
    get_registry().inc_adaptation_event(kind="drift_event", source="automatic")
    reset_for_tests()
    snap = get_registry().snapshot()
    for k, v in snap.items():
        if k == "persona_resolver_latency_seconds":
            assert v["count"] == 0
        else:
            assert v == []

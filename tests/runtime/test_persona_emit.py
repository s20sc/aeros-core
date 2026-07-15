"""persona_emit — auto-emit hooks for tighten-direction events.

Acceptance bar:
  * N consecutive skill failures → ``skill_confidence_decrease`` row in
    episodic.db with a valid Ed25519 signature.
  * emergency_stop / runtime_safety advisory → ``drift_event`` row with
    a valid signature.
  * Resolver fold over the persisted rows produces the expected adaptive
    state (round-trip integration with the resolver).
"""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import pytest

from aeros.audit.signer import AuditSigner, verify_event
from aeros.marketplace.signing import Keypair
from aeros.runtime.persistent_agent import (
    EpisodicMemory,
    IdentityManifest,
    PersistentAgent,
)
from aeros.runtime.persona_core import PersonaCore
from aeros.runtime.persona_emit import (
    PERSONA_ADAPTATION_KIND,
    PersonaAdaptationEmitter,
)
from aeros.runtime.persona_event import PersonaAdaptiveEvent
from aeros.runtime.persona_resolver import effective_persona


def _agent() -> PersistentAgent:
    manifest = IdentityManifest(
        system_prompt="test",
        env_policies_hash="env",
        policy_rules_hash="pol",
        ecm_registry_hash="ecm",
        persona_hash="persona",
    )
    return PersistentAgent(manifest, episodic_capacity=64)


def _signer() -> AuditSigner:
    kp = Keypair.generate()
    return AuditSigner(
        private_key_bytes=kp.private_key_bytes,
        public_key_bytes=kp.public_key_bytes,
    )


def _emitter(threshold: int = 3) -> PersonaAdaptationEmitter:
    return PersonaAdaptationEmitter(
        _agent(),
        _signer(),
        failure_threshold=threshold,
    )


def _row_to_event(row_payload: dict[str, object]) -> PersonaAdaptiveEvent:
    """Reconstruct the typed event from a stored episodic.db payload."""
    e = row_payload["event"]
    assert isinstance(e, dict)
    return PersonaAdaptiveEvent(**e)  # type: ignore[arg-type]


# ---------------------- skill_confidence_decrease path ---------------------- #


def test_below_threshold_emits_no_event() -> None:
    em = _emitter(threshold=3)
    assert em.record_skill_failure("manipulation.grasp") is None
    assert em.record_skill_failure("manipulation.grasp") is None
    rows = em._agent.episodic.by_kind(PERSONA_ADAPTATION_KIND)  # noqa: SLF001
    assert rows == ()


def test_threshold_crossing_emits_skill_confidence_decrease() -> None:
    em = _emitter(threshold=3)
    cap = "manipulation.grasp"
    out = None
    for _ in range(3):
        out = em.record_skill_failure(cap)
    assert isinstance(out, PersonaAdaptiveEvent)
    assert out.kind == "skill_confidence_decrease"
    assert out.capability == cap
    assert out.delta == {"magnitude": pytest.approx(0.1)}
    assert out.operator_signature is None  # tighten direction, no signature


def test_skill_success_resets_failure_counter() -> None:
    em = _emitter(threshold=3)
    cap = "manipulation.grasp"
    em.record_skill_failure(cap)
    em.record_skill_failure(cap)
    em.record_skill_success(cap)
    assert em.consecutive_failures(cap) == 0
    # Two more failures still under threshold after the reset.
    assert em.record_skill_failure(cap) is None
    assert em.record_skill_failure(cap) is None
    assert em.record_skill_failure(cap) is not None  # third = threshold


def test_emit_resets_counter_so_next_burst_needs_threshold_again() -> None:
    em = _emitter(threshold=3)
    cap = "manipulation.grasp"
    for _ in range(3):
        em.record_skill_failure(cap)
    assert em.consecutive_failures(cap) == 0
    # First failure after emission is below-threshold, no second emission.
    assert em.record_skill_failure(cap) is None


def test_skill_failure_writes_signed_episodic_row() -> None:
    em = _emitter(threshold=2)
    cap = "manipulation.grasp"
    em.record_skill_failure(cap)
    em.record_skill_failure(cap)
    rows = em._agent.episodic.by_kind(PERSONA_ADAPTATION_KIND)  # noqa: SLF001
    assert len(rows) == 1
    payload = rows[0].payload
    event = _row_to_event(payload)
    assert event.kind == "skill_confidence_decrease"
    assert event.capability == cap
    assert verify_event(
        event,
        signature_hex=str(payload["signature"]),
        signer_pubkey_hex=str(payload["signer_pubkey"]),
    )
    assert payload["fingerprint"] == em.signer.fingerprint
    assert payload["trigger"] == "failure_threshold"


def test_per_capability_counters_are_independent() -> None:
    em = _emitter(threshold=3)
    em.record_skill_failure("manipulation.grasp")
    em.record_skill_failure("navigation.move_to")
    em.record_skill_failure("manipulation.grasp")
    em.record_skill_failure("navigation.move_to")
    em.record_skill_failure("manipulation.grasp")  # third grasp → emit
    rows = em._agent.episodic.by_kind(PERSONA_ADAPTATION_KIND)  # noqa: SLF001
    assert len(rows) == 1
    event = _row_to_event(rows[0].payload)
    assert event.capability == "manipulation.grasp"


def test_empty_capability_is_ignored() -> None:
    em = _emitter(threshold=1)
    assert em.record_skill_failure("") is None
    em.record_skill_success("")
    assert em._agent.episodic.by_kind(PERSONA_ADAPTATION_KIND) == ()  # noqa: SLF001


# ----------------------------- drift_event path ----------------------------- #


def test_emergency_stop_emits_high_severity_drift_event() -> None:
    em = _emitter()
    out = em.record_emergency_stop()
    assert out.kind == "drift_event"
    assert out.delta == {"severity": "high", "reason": "emergency_stop"}
    rows = em._agent.episodic.by_kind(PERSONA_ADAPTATION_KIND)  # noqa: SLF001
    assert len(rows) == 1
    event = _row_to_event(rows[0].payload)
    assert event.kind == "drift_event"
    assert verify_event(
        event,
        signature_hex=str(rows[0].payload["signature"]),
        signer_pubkey_hex=str(rows[0].payload["signer_pubkey"]),
    )


def test_runtime_safety_advisory_emits_medium_drift_event() -> None:
    em = _emitter()
    out = em.record_runtime_safety_advisory(violation="force_limit")
    assert out.kind == "drift_event"
    assert out.delta == {
        "severity": "medium",
        "reason": "runtime_safety:force_limit",
    }
    rows = em._agent.episodic.by_kind(PERSONA_ADAPTATION_KIND)  # noqa: SLF001
    payload = rows[0].payload
    event = _row_to_event(payload)
    assert verify_event(
        event,
        signature_hex=str(payload["signature"]),
        signer_pubkey_hex=str(payload["signer_pubkey"]),
    )


def test_record_drift_event_accepts_explicit_severity() -> None:
    em = _emitter()
    out = em.record_drift_event(reason="test_low", severity="low")
    assert out.delta == {"severity": "low", "reason": "test_low"}


def test_record_drift_event_rejects_invalid_severity() -> None:
    em = _emitter()
    with pytest.raises(Exception):  # ValidationError from PersonaAdaptiveEvent
        em.record_drift_event(reason="x", severity="catastrophic")


# ----------------------- cause-id chain + sign integrity ----------------------- #


def test_explicit_cause_ids_are_preserved_in_event() -> None:
    em = _emitter(threshold=1)
    em.record_skill_failure("manipulation.grasp", cause_ids=["c1", "c2"])
    rows = em._agent.episodic.by_kind(PERSONA_ADAPTATION_KIND)  # noqa: SLF001
    event = _row_to_event(rows[0].payload)
    assert event.triggering_cause_ids == ("c1", "c2")


def test_default_cause_id_is_synthesised_when_missing() -> None:
    em = _emitter(threshold=1)
    em.record_emergency_stop()
    rows = em._agent.episodic.by_kind(PERSONA_ADAPTATION_KIND)  # noqa: SLF001
    event = _row_to_event(rows[0].payload)
    assert len(event.triggering_cause_ids) == 1
    assert event.triggering_cause_ids[0].startswith("auto:")


# ------------------------- end-to-end with resolver ------------------------- #


def test_resolver_folds_emitted_events_into_adaptive_state() -> None:
    """N consecutive failures → row → resolver fold → confidence drop."""
    em = _emitter(threshold=3)
    cap = "manipulation.grasp"
    for _ in range(3):
        em.record_skill_failure(cap)
    rows = em._agent.episodic.by_kind(PERSONA_ADAPTATION_KIND)  # noqa: SLF001
    events = [_row_to_event(r.payload) for r in rows]

    core = PersonaCore(name="x", risk_appetite="balanced")
    profile = effective_persona(core, events)
    assert profile.adaptive.skill_confidence == {cap: pytest.approx(0.9)}


def test_emergency_stop_fold_lowers_risk_and_records_history() -> None:
    em = _emitter()
    em.record_emergency_stop()
    rows = em._agent.episodic.by_kind(PERSONA_ADAPTATION_KIND)  # noqa: SLF001
    events = [_row_to_event(r.payload) for r in rows]

    core = PersonaCore(name="x", risk_appetite="balanced")
    profile = effective_persona(core, events)
    # high severity drift_event nudges risk_appetite_actual down by 0.20.
    assert profile.adaptive.risk_appetite_actual == pytest.approx(0.3)
    history = profile.adaptive.tendencies["drift_history"]
    assert history == [{"severity": "high", "reason": "emergency_stop"}]


# ----------------------------- constructor checks ----------------------------- #


def test_failure_threshold_must_be_positive() -> None:
    agent = _agent()
    sig = _signer()
    with pytest.raises(ValueError):
        PersonaAdaptationEmitter(agent, sig, failure_threshold=0)
    with pytest.raises(ValueError):
        PersonaAdaptationEmitter(agent, sig, failure_threshold=-1)


def test_confidence_decrement_is_bounded() -> None:
    agent = _agent()
    sig = _signer()
    with pytest.raises(ValueError):
        PersonaAdaptationEmitter(agent, sig, confidence_decrement=0.0)
    with pytest.raises(ValueError):
        PersonaAdaptationEmitter(agent, sig, confidence_decrement=0.6)


def test_persona_adaptation_kind_constant_matches_resolver_filter() -> None:
    """Both the resolver and the e2e suite read by this kind. Must be stable."""
    assert PERSONA_ADAPTATION_KIND == "persona_adaptation"


# ------------------------- episodic.db SQLite backend ------------------------- #


def test_signed_row_persists_through_sqlite_backend(tmp_path: Path) -> None:
    """Acceptance: row written to episodic.db survives reload."""
    db_path = tmp_path / "episodic.db"
    manifest = IdentityManifest(
        system_prompt="t",
        env_policies_hash="e",
        policy_rules_hash="p",
        ecm_registry_hash="c",
        persona_hash="h",
    )
    agent = PersistentAgent(manifest, episodic_capacity=64, episodic_db=db_path)
    em = PersonaAdaptationEmitter(agent, _signer(), failure_threshold=2)
    em.record_skill_failure("manipulation.grasp")
    em.record_skill_failure("manipulation.grasp")
    agent.close()

    # Reopen and read.
    agent2 = PersistentAgent(manifest, episodic_capacity=64, episodic_db=db_path)
    rows = agent2.episodic.by_kind(PERSONA_ADAPTATION_KIND)
    assert len(rows) == 1
    event = _row_to_event(rows[0].payload)
    assert event.kind == "skill_confidence_decrease"
    assert verify_event(
        event,
        signature_hex=str(rows[0].payload["signature"]),
        signer_pubkey_hex=str(rows[0].payload["signer_pubkey"]),
    )
    agent2.close()


def test_emitter_swallows_signer_failure_inside_runtime_gateway_path() -> None:
    """RuntimeGateway path swallows emitter exceptions; pre-emit failure
    must NOT mask the underlying skill outcome.

    Sanity check that the emitter raises for an obviously-bad operator
    kind (defensive), distinct from the gateway-side swallow."""
    em = _emitter(threshold=1)
    with pytest.raises(ValueError):
        # Internal API; the public surface only wires tighten kinds.
        em._emit(  # noqa: SLF001
            PersonaAdaptiveEvent(
                kind="skill_confidence_increase",
                capability="manipulation.grasp",
                delta={"magnitude": 0.1},
                triggering_cause_ids=["c1"],
                operator_signature="sig:x",
                timestamp=datetime(2026, 5, 4, tzinfo=UTC),
            ),
            trigger="bogus",
        )


def test_episodic_memory_uses_correct_kind() -> None:
    """Make sure rows show up under EpisodicMemory.by_kind."""
    em = _emitter(threshold=1)
    em.record_skill_failure("manipulation.grasp")
    mem: EpisodicMemory = em._agent.episodic  # noqa: SLF001
    other = mem.by_kind("not_a_real_kind")
    assert other == ()
    matches = mem.by_kind(PERSONA_ADAPTATION_KIND)
    assert len(matches) == 1


# -------------------- RuntimeGateway integration -------------------- #


@pytest.mark.asyncio
async def test_runtime_gateway_emits_skill_confidence_decrease_after_n_failures() -> None:
    """End-to-end: gateway sees N consecutive failures → emitter fires."""
    from aeros.governance import GovernanceAuditLog, PolicyEngine, RuntimeGateway

    em = _emitter(threshold=3)
    gateway = RuntimeGateway(
        policy=PolicyEngine(),
        audit=GovernanceAuditLog(),
        persona_emitter=em,
    )

    def failing_skill() -> dict[str, str]:
        return {"status": "failure", "reason": "test"}

    permissions = {
        "allowed_skills": ["manipulation.grasp"],
        "risk_level": "low",
        "actuators": ["arm"],
    }
    for _ in range(3):
        await gateway.execute_with_policy("manipulation.grasp", failing_skill, "ecm-1", permissions)

    rows = em._agent.episodic.by_kind(PERSONA_ADAPTATION_KIND)  # noqa: SLF001
    assert len(rows) == 1
    event = _row_to_event(rows[0].payload)
    assert event.kind == "skill_confidence_decrease"
    assert event.capability == "manipulation.grasp"


@pytest.mark.asyncio
async def test_runtime_gateway_success_resets_failure_counter() -> None:
    from aeros.governance import GovernanceAuditLog, PolicyEngine, RuntimeGateway

    em = _emitter(threshold=3)
    gateway = RuntimeGateway(
        policy=PolicyEngine(),
        audit=GovernanceAuditLog(),
        persona_emitter=em,
    )

    def fail() -> dict[str, str]:
        return {"status": "failure", "reason": "x"}

    def succeed() -> dict[str, str]:
        return {"status": "ok"}

    permissions = {
        "allowed_skills": ["manipulation.grasp"],
        "risk_level": "low",
        "actuators": ["arm"],
    }
    await gateway.execute_with_policy("manipulation.grasp", fail, "ecm-1", permissions)
    await gateway.execute_with_policy("manipulation.grasp", fail, "ecm-1", permissions)
    await gateway.execute_with_policy("manipulation.grasp", succeed, "ecm-1", permissions)
    assert em.consecutive_failures("manipulation.grasp") == 0


@pytest.mark.asyncio
async def test_runtime_gateway_without_emitter_is_unchanged() -> None:
    """Backwards-compat: gateway constructed without emitter behaves
    identically to pre-Stage-4b (no episodic.db row written, no error)."""
    from aeros.governance import GovernanceAuditLog, PolicyEngine, RuntimeGateway

    gateway = RuntimeGateway(policy=PolicyEngine(), audit=GovernanceAuditLog())

    def fail() -> dict[str, str]:
        return {"status": "failure", "reason": "x"}

    permissions = {
        "allowed_skills": ["manipulation.grasp"],
        "risk_level": "low",
        "actuators": ["arm"],
    }
    result = await gateway.execute_with_policy("manipulation.grasp", fail, "ecm-1", permissions)
    assert result["status"] == "skill_failure"


# --------------------------------------------------------------------- #
# Active dreaming — _emit_from_dreamer + full provenance cause chain
# --------------------------------------------------------------------- #


def _dream_candidate(
    *,
    kind: str = "skill_confidence_decrease",
    capability: str | None = "manipulation.grasp",
    delta: dict | None = None,
    cause_ids: tuple[str, ...] = ("42", "43"),
    reasoning: str = "test candidate from dream cycle",
):
    """Build a CandidateDreamEvent without coupling to the dataclass.

    The emitter accepts an Any-typed candidate; we shape one with the
    same attribute access pattern.
    """
    from aeros.runtime.active_dreamer import CandidateDreamEvent

    return CandidateDreamEvent(
        kind=kind,  # type: ignore[arg-type]
        capability=capability,
        delta=delta or {"magnitude": 0.1},
        triggering_cause_ids=cause_ids,
        reasoning=reasoning,
    )


def test_emit_from_dreamer_writes_signed_persona_adaptation_row() -> None:
    """A valid candidate goes through the same signed write path as the
    failure-threshold emitter — same persona_adaptation kind, same
    trigger surface (the trigger label is the only differentiator)."""
    em = _emitter()
    event = em._emit_from_dreamer(
        candidate=_dream_candidate(),
        dream_cycle_id="cycle-abc123",
        prompt_content_hash="d" * 64,
        reflection_summary_row_id=99,
        now=datetime(2026, 5, 25, 12, 0, 0, tzinfo=UTC),
    )
    assert event is not None
    assert event.kind == "skill_confidence_decrease"
    assert event.capability == "manipulation.grasp"

    # Full provenance cause chain shape: original ids + dream_cycle +
    # prompt_hash + reflection_summary anchor, in that order.
    causes = list(event.triggering_cause_ids)
    assert causes[:2] == ["42", "43"]
    assert "dream_cycle:cycle-abc123" in causes
    assert f"prompt_hash:{'d' * 64}" in causes
    assert "reflection_summary:99" in causes


def test_emit_from_dreamer_returns_none_on_invalid_delta() -> None:
    """A delta that violates PersonaAdaptiveEvent's per-kind validator
    must be dropped (return None) — not raise. The dreamer relies on
    this to keep its cycle loop stable across N candidates."""
    em = _emitter()
    # magnitude=1.5 exceeds the 0.5 cap on skill_confidence_decrease.
    bad = _dream_candidate(delta={"magnitude": 1.5})
    result = em._emit_from_dreamer(
        candidate=bad,
        dream_cycle_id="cycle-bad",
        prompt_content_hash="x" * 64,
        reflection_summary_row_id=1,
    )
    assert result is None


def test_emit_from_dreamer_writes_row_with_active_dreaming_trigger() -> None:
    """The trigger label landing on episodic.db distinguishes
    failure-threshold emissions from active-dreaming ones for audit."""
    agent = _agent()
    em = PersonaAdaptationEmitter(agent, _signer(), failure_threshold=3)
    em._emit_from_dreamer(
        candidate=_dream_candidate(),
        dream_cycle_id="cycle-trigger-test",
        prompt_content_hash="e" * 64,
        reflection_summary_row_id=7,
    )
    rows = agent.episodic.by_kind(PERSONA_ADAPTATION_KIND)
    assert len(rows) == 1
    payload = rows[0].payload
    assert isinstance(payload, dict)
    assert payload["trigger"] == "active_dreaming"


def test_emit_from_dreamer_drift_event_kind_carries_severity_through() -> None:
    """drift_event candidates with severity+reason in delta build cleanly."""
    em = _emitter()
    event = em._emit_from_dreamer(
        candidate=_dream_candidate(
            kind="drift_event",
            capability=None,
            delta={"severity": "medium", "reason": "dream_drift_test"},
        ),
        dream_cycle_id="cycle-drift",
        prompt_content_hash="f" * 64,
        reflection_summary_row_id=11,
    )
    assert event is not None
    assert event.kind == "drift_event"
    assert event.delta["severity"] == "medium"
    assert event.delta["reason"] == "dream_drift_test"

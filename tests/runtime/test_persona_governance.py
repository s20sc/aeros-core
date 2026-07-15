"""persona_governance — freeze + safety floor + rate limit.

Acceptance bar:

* HR-5 — freeze disables the adaptive surface; events written under
  freeze reapply on unfreeze (resolver path round-trip).
* HR-7 — rate limits enforced per kind class + aggregate; circuit
  breaker trips at 100/day and emits a one-shot operator drift_event.
* Floor activation — auto-emit below floor lands ``applied=False``;
  resolver state holds steady (the audit row is intact for review).
* Pure-decision API (``evaluate_governance``) honours
  circuit-breaker > rate-limit > floor priority.

Tests drive the emitter + resolver directly so the SQLite backend is
not on the hot path; a single SQLite-backed test covers the persistence
round-trip.
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from aeros.audit.signer import AuditSigner
from aeros.marketplace.signing import Keypair
from aeros.runtime.persistent_agent import (
    IdentityManifest,
    PersistentAgent,
)
from aeros.runtime.persona_adaptive import PersonaAdaptive
from aeros.runtime.persona_core import PersonaCore
from aeros.runtime.persona_emit import (
    PERSONA_ADAPTATION_KIND,
    PersonaAdaptationEmitter,
)
from aeros.runtime.persona_event import PersonaAdaptiveEvent
from aeros.runtime.persona_governance import (
    AGGREGATE_DAILY_LIMIT,
    AUTOMATIC_TIGHTEN_DAILY_LIMIT,
    OPERATOR_RELAX_DAILY_LIMIT,
    RISK_APPETITE_FLOOR_FRACTION,
    SKILL_CONFIDENCE_FLOOR,
    RuntimeStateFile,
    aggregate_count,
    circuit_breaker_active,
    circuit_breaker_just_tripped,
    evaluate_governance,
    kind_class,
    kind_class_at_limit,
    kind_class_count,
    would_violate_floor,
)
from aeros.runtime.persona_resolver import effective_persona

_NOW = datetime(2026, 5, 4, 12, 0, 0, tzinfo=UTC)


# ---------------------------- helpers ---------------------------- #


def _agent(db_path: Path | None = None) -> PersistentAgent:
    manifest = IdentityManifest(
        system_prompt="t",
        env_policies_hash="e",
        policy_rules_hash="p",
        ecm_registry_hash="c",
        persona_hash="h",
    )
    return PersistentAgent(manifest, episodic_capacity=512, episodic_db=db_path)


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
    action_kind: str = "grasp",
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
    elif kind in {"human_check_threshold_relax", "human_check_threshold_tighten"}:
        delta = {"action_kind": action_kind, "magnitude": magnitude}
        capability = None
    elif kind == "drift_event":
        delta = {"severity": severity, "reason": reason}
        capability = None
    else:
        delta = {}
    return PersonaAdaptiveEvent(
        kind=kind,
        capability=capability,
        delta=delta,
        triggering_cause_ids=["c1"],
        operator_signature=operator_signature,
        timestamp=timestamp,
        applied=applied,
    )


def _row_to_event(payload: dict[str, object]) -> PersonaAdaptiveEvent:
    e = payload["event"]
    assert isinstance(e, dict)
    return PersonaAdaptiveEvent(**e)  # type: ignore[arg-type]


# ============================================================= #
#                         freeze (HR-5)                          #
# ============================================================= #


def test_runtime_state_file_round_trip(tmp_path: Path) -> None:
    rs = RuntimeStateFile(tmp_path / "runtime_state.json")
    assert rs.is_persona_frozen() is False
    rs.set_persona_freeze(True)
    assert rs.is_persona_frozen() is True
    rs.set_persona_freeze(False)
    assert rs.is_persona_frozen() is False


def test_runtime_state_file_per_identity(tmp_path: Path) -> None:
    rs = RuntimeStateFile(tmp_path / "runtime_state.json")
    rs.set_persona_freeze(True, identity_hash="agent-A")
    assert rs.is_persona_frozen("agent-A") is True
    assert rs.is_persona_frozen("agent-B") is False
    assert rs.is_persona_frozen() is False  # default unset


def test_runtime_state_file_default_falls_back(tmp_path: Path) -> None:
    rs = RuntimeStateFile(tmp_path / "runtime_state.json")
    rs.set_persona_freeze(True)  # writes default key
    assert rs.is_persona_frozen("any-id") is True


def test_runtime_state_file_preserves_unknown_top_level_keys(tmp_path: Path) -> None:
    """Forward-additive: writing freeze must not clobber other keys."""
    p = tmp_path / "runtime_state.json"
    p.write_text('{"some_other_key": {"x": 1}}\n')
    rs = RuntimeStateFile(p)
    rs.set_persona_freeze(True)
    import json as _json

    blob = _json.loads(p.read_text())
    assert blob["some_other_key"] == {"x": 1}
    assert blob["persona_freeze"]["default"] is True


def test_runtime_state_file_handles_malformed_json(tmp_path: Path) -> None:
    p = tmp_path / "runtime_state.json"
    p.write_text("not json {{{")
    rs = RuntimeStateFile(p)
    # Read returns False (default); write rebuilds the file.
    assert rs.is_persona_frozen() is False
    rs.set_persona_freeze(True)
    assert rs.is_persona_frozen() is True


def test_resolver_frozen_returns_core_only_view() -> None:
    """HR-5 unit: frozen=True bypasses the fold."""
    core = PersonaCore(name="x", risk_appetite="balanced")
    e = _evt(magnitude=0.4)
    drifted = effective_persona(core, [e], frozen=False)
    frozen = effective_persona(core, [e], frozen=True)
    assert drifted.adaptive.skill_confidence == {"manipulation.grasp": 0.6}
    assert frozen.adaptive == PersonaAdaptive()


def test_freeze_skips_gate_so_unsigned_relax_does_not_reject() -> None:
    """Frozen view must not raise on events that would otherwise fail HR-4.

    Resolver pre-freeze rejected unsigned relax events (HR-4 gate). With
    ``frozen=True`` we short-circuit before the gate, so an operator can
    safely freeze a corrupted bridge to investigate without the resolver
    blowing up on the bad rows.
    """
    core = PersonaCore()
    bad = _evt(kind="skill_confidence_increase", operator_signature=None)
    profile = effective_persona(core, [bad], frozen=True)
    assert profile.adaptive == PersonaAdaptive()


def test_freeze_then_unfreeze_reapplies_events_HR5() -> None:
    """HR-5 round-trip: write events while frozen, unfreeze, fold reapplies."""
    core = PersonaCore(name="x", risk_appetite="balanced")
    events = [
        _evt(magnitude=0.1),
        _evt(magnitude=0.2),
    ]

    # Freeze: resolver ignores
    frozen_profile = effective_persona(core, events, frozen=True)
    assert frozen_profile.adaptive == PersonaAdaptive()

    # Unfreeze: resolver folds (events were preserved in caller; resolver pure)
    thawed = effective_persona(core, events, frozen=False)
    assert thawed.adaptive.skill_confidence == {"manipulation.grasp": pytest.approx(0.7)}


# ============================================================= #
#                  pure decision API helpers                     #
# ============================================================= #


def test_kind_class_categorisation() -> None:
    assert kind_class("skill_confidence_decrease") == "automatic_tighten"
    assert kind_class("drift_event") == "automatic_tighten"
    assert kind_class("risk_appetite_calibration_tighten") == "automatic_tighten"
    assert kind_class("skill_confidence_increase") == "operator_relax"
    assert kind_class("human_check_threshold_relax") == "operator_relax"
    assert kind_class("risk_appetite_calibration_relax") == "operator_relax"
    assert kind_class("human_check_threshold_tighten") == "operator_tighten"


def test_window_count_excludes_events_outside_24h() -> None:
    inside = [_evt(timestamp=_NOW - timedelta(hours=1)) for _ in range(3)]
    outside = [_evt(timestamp=_NOW - timedelta(hours=25)) for _ in range(2)]
    assert aggregate_count(inside + outside, _NOW) == 3


def test_kind_class_at_limit_is_unlimited_for_operator_tighten() -> None:
    # 1000 operator_tighten events, all in window — never at limit.
    events = [
        _evt(
            kind="human_check_threshold_tighten",
            capability=None,
            magnitude=0.1,
            operator_signature="sig:x",
            timestamp=_NOW - timedelta(minutes=i),
        )
        for i in range(1000)
    ]
    assert kind_class_at_limit("human_check_threshold_tighten", events, _NOW) is False


def test_kind_class_at_limit_for_automatic_tighten() -> None:
    events = [
        _evt(timestamp=_NOW - timedelta(minutes=i)) for i in range(AUTOMATIC_TIGHTEN_DAILY_LIMIT)
    ]
    assert kind_class_at_limit("skill_confidence_decrease", events, _NOW) is True
    # one less = under limit
    assert kind_class_at_limit("skill_confidence_decrease", events[:-1], _NOW) is False


def test_kind_class_at_limit_for_operator_relax() -> None:
    events = [
        _evt(
            kind="skill_confidence_increase",
            operator_signature="sig:x",
            timestamp=_NOW - timedelta(minutes=i),
        )
        for i in range(OPERATOR_RELAX_DAILY_LIMIT)
    ]
    assert kind_class_at_limit("skill_confidence_increase", events, _NOW) is True


def test_circuit_breaker_active_at_aggregate_threshold() -> None:
    events = [_evt(timestamp=_NOW - timedelta(minutes=i)) for i in range(AGGREGATE_DAILY_LIMIT)]
    assert circuit_breaker_active(events, _NOW) is True
    assert circuit_breaker_active(events[:-1], _NOW) is False


def test_circuit_breaker_just_tripped_only_on_edge() -> None:
    events_pre = [
        _evt(timestamp=_NOW - timedelta(minutes=i)) for i in range(AGGREGATE_DAILY_LIMIT - 1)
    ]
    new = _evt(timestamp=_NOW)
    assert circuit_breaker_just_tripped(events_pre, new, now=_NOW) is True
    # Already over limit → not "just tripped" any more
    events_over = events_pre + [new]
    assert circuit_breaker_just_tripped(events_over, new, now=_NOW) is False


# ============================================================= #
#                   safety floor (the AEROS design)                   #
# ============================================================= #


def test_floor_check_skill_confidence_under_floor() -> None:
    adaptive = PersonaAdaptive(skill_confidence={"manipulation.grasp": 0.10})
    e = _evt(magnitude=0.1)
    # 0.10 - 0.1 = 0.0 < 0.05 floor
    assert would_violate_floor(adaptive, e, risk_appetite_cap=0.7) is True


def test_floor_check_skill_confidence_at_or_below_floor_even_with_zero_movement() -> None:
    adaptive = PersonaAdaptive(skill_confidence={"manipulation.grasp": SKILL_CONFIDENCE_FLOOR})
    e = _evt(magnitude=0.01)
    assert would_violate_floor(adaptive, e, risk_appetite_cap=0.7) is True


def test_floor_check_skill_confidence_safe_above_floor() -> None:
    adaptive = PersonaAdaptive(skill_confidence={"manipulation.grasp": 0.5})
    e = _evt(magnitude=0.1)
    assert would_violate_floor(adaptive, e, risk_appetite_cap=0.7) is False


def test_floor_check_risk_appetite_floor() -> None:
    cap = 0.7
    floor = RISK_APPETITE_FLOOR_FRACTION * cap  # 0.07
    adaptive = PersonaAdaptive(risk_appetite_actual=0.10)
    e = _evt(kind="risk_appetite_calibration_tighten", capability=None, magnitude=0.05)
    # 0.10 - 0.05 = 0.05 < 0.07 → violates
    assert would_violate_floor(adaptive, e, risk_appetite_cap=cap) is True
    # at floor, any auto-tighten violates
    adaptive2 = PersonaAdaptive(risk_appetite_actual=floor)
    assert would_violate_floor(adaptive2, e, risk_appetite_cap=cap) is True


def test_floor_check_drift_event_uses_severity_nudge() -> None:
    cap = 0.7
    adaptive = PersonaAdaptive(risk_appetite_actual=0.10)
    e = _evt(kind="drift_event", capability=None, severity="high", reason="x")
    # 0.10 - 0.20 nudge < floor
    assert would_violate_floor(adaptive, e, risk_appetite_cap=cap) is True
    e_low = _evt(kind="drift_event", capability=None, severity="low", reason="x")
    # 0.10 - 0.05 = 0.05 < 0.07 floor → violates
    assert would_violate_floor(adaptive, e_low, risk_appetite_cap=cap) is True


def test_floor_check_relax_kinds_are_never_floor_violations() -> None:
    adaptive = PersonaAdaptive(skill_confidence={"manipulation.grasp": 0.0})
    e_relax = _evt(
        kind="skill_confidence_increase",
        magnitude=0.1,
        operator_signature="sig:x",
    )
    assert would_violate_floor(adaptive, e_relax, risk_appetite_cap=0.7) is False


# ============================================================= #
#                   evaluate_governance API                      #
# ============================================================= #


def test_evaluate_governance_passes_through_when_safe() -> None:
    out, reason = evaluate_governance(
        _evt(magnitude=0.1),
        prior_events=(),
        current_adaptive=PersonaAdaptive(),
        risk_appetite_cap=0.7,
        now=_NOW,
    )
    assert reason == "ok"
    assert out.applied is True


def test_evaluate_governance_clamps_at_floor() -> None:
    adaptive = PersonaAdaptive(skill_confidence={"manipulation.grasp": 0.06})
    out, reason = evaluate_governance(
        _evt(magnitude=0.1),
        prior_events=(),
        current_adaptive=adaptive,
        risk_appetite_cap=0.7,
        now=_NOW,
    )
    assert reason == "floor"
    assert out.applied is False
    # original event unchanged (we cloned)
    assert out.kind == "skill_confidence_decrease"
    assert out.capability == "manipulation.grasp"


def test_evaluate_governance_clamps_at_per_kind_rate_limit() -> None:
    prior = [
        _evt(timestamp=_NOW - timedelta(minutes=i)) for i in range(AUTOMATIC_TIGHTEN_DAILY_LIMIT)
    ]
    out, reason = evaluate_governance(
        _evt(),
        prior_events=prior,
        current_adaptive=PersonaAdaptive(),
        risk_appetite_cap=0.7,
        now=_NOW,
    )
    assert reason == "rate_limit"
    assert out.applied is False


def test_evaluate_governance_circuit_breaker_dominates() -> None:
    """Aggregate ≥ 100 → circuit breaker fires regardless of other checks."""
    prior = [_evt(timestamp=_NOW - timedelta(minutes=i)) for i in range(AGGREGATE_DAILY_LIMIT)]
    out, reason = evaluate_governance(
        _evt(),
        prior_events=prior,
        current_adaptive=PersonaAdaptive(),
        risk_appetite_cap=0.7,
        now=_NOW,
    )
    assert reason == "circuit_breaker"
    assert out.applied is False


def test_evaluate_governance_operator_tighten_unlimited_in_class() -> None:
    """1000 prior operator_tightens stay under the per-kind ceiling.

    They still count toward the aggregate (and would trip the breaker),
    but the per-kind class itself is unlimited so the at-limit check
    must never fire for ``human_check_threshold_tighten``.
    """
    prior = [
        _evt(
            kind="human_check_threshold_tighten",
            magnitude=0.05,
            operator_signature="sig:x",
            timestamp=_NOW - timedelta(seconds=i),
        )
        for i in range(50)  # below aggregate breaker
    ]
    new = _evt(
        kind="human_check_threshold_tighten",
        magnitude=0.05,
        operator_signature="sig:x",
    )
    out, reason = evaluate_governance(
        new,
        prior_events=prior,
        current_adaptive=PersonaAdaptive(),
        risk_appetite_cap=0.7,
        now=_NOW,
    )
    assert reason == "ok"
    assert out.applied is True


# ============================================================= #
#               emitter integration: floor (HR-7-adjacent)       #
# ============================================================= #


def test_emitter_clamps_skill_confidence_below_floor_to_applied_false() -> None:
    """Acceptance: auto-emit below floor → row written `applied=false`,
    resolver state unchanged.
    """
    core = PersonaCore(name="x", risk_appetite="balanced")
    em = PersonaAdaptationEmitter(_agent(), _signer(), failure_threshold=1, persona_core=core)
    cap = "manipulation.grasp"
    # First nine emits drop confidence by 0.1 each. 1.0 → 0.9 → ... → 0.1.
    for _ in range(9):
        em.record_skill_failure(cap)
    # Tenth would push 0.1 - 0.1 = 0.0 < 0.05 floor → clamped.
    em.record_skill_failure(cap)
    rows = em._agent.episodic.by_kind(PERSONA_ADAPTATION_KIND)  # noqa: SLF001

    # Last row carries applied=False + governance_reason=floor.
    last_payload = rows[-1].payload
    last_event = _row_to_event(last_payload)
    assert last_event.applied is False
    assert last_payload["governance_reason"] == "floor"

    # Resolver fold over all rows respects applied: confidence stops at 0.1.
    events = [_row_to_event(r.payload) for r in rows]
    profile = effective_persona(core, events)
    assert profile.adaptive.skill_confidence[cap] == pytest.approx(0.1)


def test_emitter_clamps_drift_event_at_risk_floor() -> None:
    core = PersonaCore(name="x", risk_appetite="conservative")  # cap = 0.4 → floor = 0.04
    em = PersonaAdaptationEmitter(_agent(), _signer(), failure_threshold=1, persona_core=core)
    # Default risk_appetite_actual = 0.5 (above cap). Resolver clamp pulls
    # it to 0.4 immediately. A medium drift_event nudges -0.1, so the
    # third emission drops 0.4 → 0.3 → 0.2 → 0.1 (still safely above 0.04).
    # Five total drives toward and past the floor.
    for _ in range(8):
        em.record_drift_event(reason=f"r{_}", severity="medium")
    rows = em._agent.episodic.by_kind(PERSONA_ADAPTATION_KIND)  # noqa: SLF001
    events = [_row_to_event(r.payload) for r in rows]

    # At least one event landed applied=False once we crossed the floor.
    clamped = [e for e in events if not e.applied]
    assert clamped, "expected at least one floor-clamped drift_event"
    profile = effective_persona(core, events)
    floor_value = RISK_APPETITE_FLOOR_FRACTION * 0.4
    assert profile.adaptive.risk_appetite_actual >= floor_value - 1e-9


def test_emitter_without_persona_core_runs_legacy_path_no_clamp() -> None:
    """Backwards-compat: emitter without persona_core skips governance.

    Callers that predate the governance wiring (RuntimeGateway
    integration tests, etc.) construct emitters with no persona_core;
    those must remain `applied=True` regardless of how many events
    fire. Tests for the legacy path live in test_persona_emit.py; this
    test asserts the governance wiring is opt-in.
    """
    em = PersonaAdaptationEmitter(_agent(), _signer(), failure_threshold=1)
    cap = "manipulation.grasp"
    for _ in range(15):  # well past the 9 that would trip the floor
        em.record_skill_failure(cap)
    rows = em._agent.episodic.by_kind(PERSONA_ADAPTATION_KIND)  # noqa: SLF001
    events = [_row_to_event(r.payload) for r in rows]
    assert all(e.applied for e in events)


# ============================================================= #
#               emitter integration: rate limit (HR-7)           #
# ============================================================= #


def test_emitter_rate_limit_clamps_after_50_auto_tightens() -> None:
    """HR-7 acceptance: 50/day per-kind ceiling on automatic-tighten.

    The 51st auto-tighten of a different capability lands applied=False
    even though that capability has its own floor headroom. (We use a
    fresh capability per emit so the floor doesn't fire first.)
    """
    core = PersonaCore(name="x", risk_appetite="balanced")
    em = PersonaAdaptationEmitter(_agent(), _signer(), failure_threshold=1, persona_core=core)
    for i in range(AUTOMATIC_TIGHTEN_DAILY_LIMIT):
        em.record_skill_failure(f"cap_{i:03d}")
    # All 50 prior emits applied (floor headroom per fresh capability).
    rows = em._agent.episodic.by_kind(PERSONA_ADAPTATION_KIND)  # noqa: SLF001
    assert all(_row_to_event(r.payload).applied for r in rows)

    # 51st: rate limit (per-kind ceiling) → applied=False
    em.record_skill_failure("cap_overflow")
    rows = em._agent.episodic.by_kind(PERSONA_ADAPTATION_KIND)  # noqa: SLF001
    last = _row_to_event(rows[-1].payload)
    assert last.applied is False
    assert rows[-1].payload["governance_reason"] == "rate_limit"


# ============================================================= #
#       emitter integration: circuit breaker (acceptance)        #
# ============================================================= #


def test_emitter_aggregate_circuit_breaker_emits_drift_event() -> None:
    """Acceptance: 100+ events/day → resolver enters degraded mode + emits drift_event.

    We mix tighten + drift kinds to push past the per-kind ceiling
    without tripping the floor first. After the 100th aggregate event,
    a synthetic drift_event(severity=high, reason=rate_limit_circuit_breaker)
    must land in episodic.db so the operator notices the degraded mode.
    """
    core = PersonaCore(name="x", risk_appetite="balanced")
    em = PersonaAdaptationEmitter(_agent(), _signer(), failure_threshold=1, persona_core=core)
    # 50 fresh-cap auto-tighten emits (under per-kind ceiling, no floor)
    for i in range(50):
        em.record_skill_failure(f"cap_{i:03d}")
    # 50 more via drift_event path. The first ~3 nudge risk down then
    # the floor clamps them with applied=False, but they still count
    # toward aggregate per the AEROS design ("any kind"). The 100th emit trips
    # the breaker; the 101st (the synthetic notification) lands as
    # applied=False with reason=circuit_breaker.
    for i in range(50):
        em.record_drift_event(reason=f"drift_{i}", severity="medium")

    rows = em._agent.episodic.by_kind(PERSONA_ADAPTATION_KIND)  # noqa: SLF001
    # 100 driving emits + at least 1 synthetic operator notification.
    assert len(rows) >= 101

    # Synthetic notification has reason=rate_limit_circuit_breaker.
    notifications = [
        r
        for r in rows
        if isinstance(r.payload, dict) and r.payload.get("trigger") == "rate_limit_circuit_breaker"
    ]
    assert notifications, "circuit-breaker drift_event was not emitted"
    note_event = _row_to_event(notifications[0].payload)
    assert note_event.kind == "drift_event"
    assert note_event.delta == {
        "severity": "high",
        "reason": "rate_limit_circuit_breaker",
    }
    assert note_event.applied is False  # itself clamped (breaker now active)


def test_emitter_under_breaker_marks_subsequent_events_applied_false() -> None:
    """After 100 events, the next event lands applied=False:circuit_breaker.

    The resolver "degraded mode" semantics are encoded as the applied
    bit (the floor-clamp rule): every emit past the breaker is applied=False, so the
    resolver fold continues to ignore them with no extra resolver-side
    state.
    """
    core = PersonaCore(name="x", risk_appetite="balanced")
    em = PersonaAdaptationEmitter(_agent(), _signer(), failure_threshold=1, persona_core=core)
    for i in range(50):
        em.record_skill_failure(f"cap_{i:03d}")
    for i in range(50):
        em.record_drift_event(reason=f"d{i}", severity="medium")

    pre_count = len(em._agent.episodic.by_kind(PERSONA_ADAPTATION_KIND))  # noqa: SLF001
    em.record_skill_failure("post_breaker_cap")
    rows = em._agent.episodic.by_kind(PERSONA_ADAPTATION_KIND)  # noqa: SLF001
    new_rows = rows[pre_count:]
    assert new_rows, "post-breaker emit produced no row"
    for r in new_rows:
        e = _row_to_event(r.payload)
        assert e.applied is False
        assert r.payload["governance_reason"] == "circuit_breaker"


# ============================================================= #
#         end-to-end: SQLite-backed persistence round-trip       #
# ============================================================= #


def test_governance_decisions_survive_sqlite_round_trip(tmp_path: Path) -> None:
    """Floor + rate-limit clamps must persist through episodic.db reload.

    Reopening the agent after closing the SQLite handle must yield the
    same applied bits and governance_reason payload entries; the e2e
    Layer 3 bundle round-trip relies on this.
    """
    db_path = tmp_path / "ep.db"
    core = PersonaCore(name="x", risk_appetite="balanced")
    agent = _agent(db_path=db_path)
    em = PersonaAdaptationEmitter(agent, _signer(), failure_threshold=1, persona_core=core)
    cap = "manipulation.grasp"
    for _ in range(11):
        em.record_skill_failure(cap)
    agent.close()

    agent2 = _agent(db_path=db_path)
    rows = agent2.episodic.by_kind(PERSONA_ADAPTATION_KIND)
    events = [_row_to_event(r.payload) for r in rows]
    clamped = [e for e in events if not e.applied]
    assert clamped, "expected at least one floor-clamped row in sqlite store"
    # Governance reason persists in payload.
    assert any(r.payload.get("governance_reason") == "floor" for r in rows)
    agent2.close()

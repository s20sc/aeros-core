"""End-to-end tests for the full AEROS bridge pipeline."""

from __future__ import annotations

import pytest

from bridge.app.aeros.admission import AdmissionEngine
from bridge.app.aeros.bridge import AEROSBridge
from bridge.app.aeros.contract import ContractChecker
from bridge.app.aeros.policy import PolicyEngine
from bridge.app.planner.mock_openclaw import MockOpenClawPlanner
from bridge.schemas.structured_intent import StructuredIntent
from bridge.tests._helpers import make_intent

_REGISTERED = [
    "perception.locate_object",
    "manipulation.grasp",
    "manipulation.place",
    "navigation.move_to",
]


def _make_bridge() -> AEROSBridge:
    """Construct a fully wired bridge for e2e testing."""
    return AEROSBridge(
        admission=AdmissionEngine(registered_capabilities=_REGISTERED),
        policy=PolicyEngine(),
        contract=ContractChecker(),
    )


def _red_cup_intent() -> StructuredIntent:
    """Happy-path intent: place red cup into tray."""
    return make_intent(
        ["perception.locate_object", "manipulation.grasp"],
        goal="Place red cup into tray",
        risk_level="medium",
        extra_context={"object": "red_cup", "target": "tray"},
        planner_id="mock_openclaw_v1",
    )


def _restricted_zone_intent() -> StructuredIntent:
    """Restricted zone intent that policy denies (context zone=restricted)."""
    return make_intent(
        ["navigation.move_to", "manipulation.grasp"],
        goal="Access restricted area",
        risk_level="high",
        zone="restricted",
        human_nearby=True,
        planner_id="mock_openclaw_v1",
    )


@pytest.mark.asyncio
async def test_happy_path_returns_execute() -> None:
    """Red cup delivery through all gates should return final_verdict='execute'."""
    bridge = _make_bridge()
    decision, _effective = await bridge.process(_red_cup_intent())

    assert decision.final_verdict == "execute"
    assert decision.admission.admitted is True


@pytest.mark.asyncio
async def test_restricted_zone_returns_deny() -> None:
    """Restricted zone intent must be denied by the policy gate."""
    bridge = _make_bridge()
    decision, _effective = await bridge.process(_restricted_zone_intent())

    assert decision.final_verdict == "deny"


@pytest.mark.asyncio
async def test_trace_contains_all_stages_for_happy_path() -> None:
    """A fully passing intent trace must contain admission, policy, contract, and execution stages."""
    bridge = _make_bridge()
    decision, _effective = await bridge.process(_red_cup_intent())

    stages = {event.stage for event in decision.trace}
    assert "admission" in stages
    assert "contract" in stages
    assert "execution" in stages


@pytest.mark.asyncio
async def test_empty_capabilities_denied_at_admission() -> None:
    """An intent with no capabilities should be denied at the admission gate."""
    bridge = _make_bridge()
    intent = make_intent([], goal="Unknown task")
    decision, _effective = await bridge.process(intent)

    assert decision.final_verdict == "deny"
    assert decision.admission.admitted is False
    # Policy and contract gates should be skipped
    assert decision.policy_decisions == []
    assert decision.contract_results == []


@pytest.mark.asyncio
async def test_full_pipeline_with_mock_planner() -> None:
    """Integration: parse command with mock planner, then run bridge."""
    planner = MockOpenClawPlanner()
    bridge = _make_bridge()

    intent = await planner.parse_command("place the red cup on the tray")
    decision, _effective = await bridge.process(intent)

    assert decision.final_verdict == "execute"
    assert len(decision.trace) > 0


@pytest.mark.asyncio
async def test_modify_clamps_force_in_real_restricted_env() -> None:
    """A grasp claiming 40 N in real_restricted (cap 35 N) returns execute_modified.

    real_restricted has multiplier 0.7 and approval_required=False, so the MODIFY
    clamp runs but the HumanOverrideInterface does not block. The decision must
    carry a SkillModification record, the trace must include a `[policy] modify`
    event, and the effective_intent must reflect the clamped value.
    """
    bridge = _make_bridge()
    intent = make_intent(
        ["manipulation.grasp"],
        goal="Pick up cup carefully",
        risk_level="medium",
        extra_context={"environment": "real_restricted"},
    )
    # Inject a force claim above the real_restricted cap (50 * 0.7 = 35 N).
    skill = intent.proposed_skills[0]
    intent = intent.model_copy(
        update={
            "proposed_skills": [
                skill.model_copy(update={"parameters": {"max_force_n": 40.0}}),
            ],
        },
    )

    decision, effective = await bridge.process(intent)

    assert decision.final_verdict == "execute_modified"
    assert decision.human_review is None  # real_restricted does not require approval
    assert len(decision.modifications) == 1
    mod = decision.modifications[0]
    assert mod.original == 40.0
    assert mod.clamped == 35.0
    assert mod.environment == "real_restricted"

    # The downstream effective intent must carry the clamped value.
    assert effective.proposed_skills[0].parameters["max_force_n"] == 35.0

    # Trace must include the modify event.
    modify_events = [e for e in decision.trace if e.event_type == "modify"]
    assert len(modify_events) == 1
    assert modify_events[0].metadata["clamped"] == "35"


@pytest.mark.asyncio
async def test_human_shared_with_medium_risk_blocks_for_human_review() -> None:
    """human_shared env + medium-risk skill triggers HumanOverrideInterface block.

    Even when MODIFY would have clamped successfully, env.approval_required=True
    elevates the verdict to require_human_review with authority_mode=approval_required.
    The clamp still runs (modifications populated for audit) but execution is
    held until an operator approves via /api/execution/{id}/override.
    """
    bridge = _make_bridge()
    intent = make_intent(
        ["manipulation.grasp"],
        goal="Pick up cup near operator",
        risk_level="medium",
        extra_context={"environment": "human_shared"},
    )
    skill = intent.proposed_skills[0]
    intent = intent.model_copy(
        update={
            "proposed_skills": [
                skill.model_copy(update={"parameters": {"max_force_n": 40.0}}),
            ],
        },
    )

    decision, _effective = await bridge.process(intent)

    assert decision.final_verdict == "require_human_review"
    assert decision.human_review is not None
    assert decision.human_review.authority_mode == "approval_required"
    assert decision.human_review.triggered_by == "env_policy"
    assert decision.human_review.environment == "human_shared"
    # MODIFY still ran — its record stays attached for audit.
    assert len(decision.modifications) == 1
    assert decision.modifications[0].clamped == 25.0


@pytest.mark.asyncio
async def test_no_modify_when_force_below_cap() -> None:
    """A 10 N grasp under real_restricted (cap 35) goes through as plain execute."""
    bridge = _make_bridge()
    intent = make_intent(
        ["manipulation.grasp"],
        # grasp ECM declares default_risk_level=medium; planner cannot
        # claim 'low' without violating the Perm contract. Use
        # real_restricted because human_shared sets approval_required=true
        # for medium risk, which would route to require_human_review.
        risk_level="medium",
        extra_context={"environment": "real_restricted"},
    )
    skill = intent.proposed_skills[0]
    intent = intent.model_copy(
        update={
            "proposed_skills": [
                skill.model_copy(update={"parameters": {"max_force_n": 10.0}}),
            ],
        },
    )

    decision, effective = await bridge.process(intent)

    assert decision.final_verdict == "execute"
    assert decision.modifications == []
    assert effective.proposed_skills[0].parameters["max_force_n"] == 10.0


@pytest.mark.asyncio
async def test_high_risk_intent_returns_require_human_review() -> None:
    """An intent with high risk (but no restricted zone) routes to require_human_review."""
    bridge = _make_bridge()
    intent = make_intent(
        ["perception.locate_object", "manipulation.grasp"],
        goal="Handle fragile equipment",
        risk_level="high",
    )
    decision, _effective = await bridge.process(intent)

    assert decision.final_verdict == "require_human_review"

"""Integration tests for AEROSBridge Gate 3 + 3.5.

Walks the full bridge.process() path with real ContractAssertions to verify
that:

* per-skill 6-dim contract failures merge into the AEROSDecision
* hard failures route to verdict=deny
* soft Ver review signals route to verdict=require_human_review with
  triggered_by=contract_breaking_change
"""

from __future__ import annotations

import pytest

from aeros.providers.contract import (
    ContractAssertion,
    PermAssertion,
    ResAssertion,
    SigAssertion,
    VerAssertion,
)
from bridge.app.aeros.admission import AdmissionEngine
from bridge.app.aeros.bridge import AEROSBridge
from bridge.app.aeros.contract import ContractChecker
from bridge.app.aeros.human_override import HumanOverrideInterface
from bridge.app.aeros.policy import PolicyEngine
from bridge.schemas.structured_intent import (
    GoalSpec,
    IntentContext,
    ProposedSkill,
    StructuredIntent,
)


def _bridge() -> AEROSBridge:
    return AEROSBridge(
        admission=AdmissionEngine(
            registered_capabilities=[
                "manipulation.grasp",
                "perception.locate_object",
                "navigation.move_to",
            ],
        ),
        policy=PolicyEngine(),
        contract=ContractChecker(),
        human_override=HumanOverrideInterface(),
    )


def _intent(skill: ProposedSkill, *, env: str = "sim_relaxed") -> StructuredIntent:
    return StructuredIntent(
        planner_id="contract-test",
        goal=GoalSpec(description="contract test", natural_language="contract test"),
        proposed_skills=[skill],
        context=IntentContext(world_state_snapshot={"environment": env}),
    )


@pytest.mark.asyncio
async def test_hard_contract_failure_routes_to_deny() -> None:
    """A planner claiming risk_level=low for grasp (ECM default=medium)
    should hit Perm enforcement and verdict=deny."""
    skill = ProposedSkill(
        skill_id="manipulation.grasp",
        ecm_id="ManipulationECM",
        contract=ContractAssertion(perm=PermAssertion(risk_level="low")),
    )
    decision, _ = await _bridge().process(_intent(skill))

    assert decision.final_verdict == "deny"
    incompatible = [r for r in decision.contract_results if not r.compatible]
    assert any("perm.risk_level" in r.reason for r in incompatible)


@pytest.mark.asyncio
async def test_multi_dimension_failure_carries_all_reasons() -> None:
    """When sig + res both fail for the same skill, both reasons land in the
    ContractCheckResult — operators should see every issue at once."""
    skill = ProposedSkill(
        skill_id="manipulation.grasp",
        ecm_id="ManipulationECM",
        contract=ContractAssertion(
            sig=SigAssertion(timeout_ms=999_999),
            res=ResAssertion(actuators=["arm"]),  # missing gripper
        ),
    )
    decision, _ = await _bridge().process(_intent(skill))

    assert decision.final_verdict == "deny"
    bad = [r for r in decision.contract_results if not r.compatible]
    assert len(bad) == 1
    assert "sig.timeout" in bad[0].reason
    assert "res.actuators" in bad[0].reason


@pytest.mark.asyncio
async def test_breaking_changes_routes_to_require_human_review() -> None:
    """A clean contract with a breaking_changes signal should pass the deny
    path but escalate to require_human_review with the new
    triggered_by=contract_breaking_change."""
    skill = ProposedSkill(
        skill_id="navigation.move_to",  # ECM default risk=low, no Perm conflict
        ecm_id="NavigationECM",
        contract=ContractAssertion(
            ver=VerAssertion(breaking_changes=["api.move_to renamed"]),
        ),
    )
    decision, _ = await _bridge().process(_intent(skill))

    assert decision.final_verdict == "require_human_review"
    assert decision.human_review is not None
    assert decision.human_review.triggered_by == "contract_breaking_change"
    assert decision.human_review.authority_mode == "approval_required"
    assert "ver.breaking_changes" in decision.human_review.reason


@pytest.mark.asyncio
async def test_resource_change_signal_also_triggers_review() -> None:
    skill = ProposedSkill(
        skill_id="navigation.move_to",
        ecm_id="NavigationECM",
        contract=ContractAssertion(ver=VerAssertion(resource_change=True)),
    )
    decision, _ = await _bridge().process(_intent(skill))

    assert decision.final_verdict == "require_human_review"
    assert decision.human_review.triggered_by == "contract_breaking_change"
    assert "ver.resource_change" in decision.human_review.reason


@pytest.mark.asyncio
async def test_no_signals_passes_through_to_execute() -> None:
    """Clean contract with no signals must NOT touch the review path."""
    skill = ProposedSkill(
        skill_id="navigation.move_to",
        ecm_id="NavigationECM",
        contract=ContractAssertion(
            sig=SigAssertion(timeout_ms=30_000),  # within 60_000 ECM cap
            ver=VerAssertion(ecm_version_range=">=1.0,<2.0"),
        ),
    )
    decision, _ = await _bridge().process(_intent(skill))

    assert decision.final_verdict == "execute"
    assert decision.human_review is None


@pytest.mark.asyncio
async def test_hard_failure_takes_precedence_over_review_signal() -> None:
    """If a skill has both a deny-grade failure AND a review signal,
    deny wins — short-circuit before Gate 3.5."""
    skill = ProposedSkill(
        skill_id="navigation.move_to",
        ecm_id="NavigationECM",
        contract=ContractAssertion(
            sig=SigAssertion(timeout_ms=999_999),  # exceeds ECM 60_000 limit
            ver=VerAssertion(breaking_changes=["thing"]),  # would have triggered review
        ),
    )
    decision, _ = await _bridge().process(_intent(skill))

    assert decision.final_verdict == "deny"
    assert decision.human_review is None


@pytest.mark.asyncio
async def test_unregistered_capability_still_denies() -> None:
    """An unknown capability should still produce verdict=deny — admission
    catches it first, but ContractChecker also marks it incompatible."""
    skill = ProposedSkill(
        skill_id="laser_cutter",
        ecm_id="LaserECM",
    )
    decision, _ = await _bridge().process(_intent(skill))

    assert decision.final_verdict == "deny"

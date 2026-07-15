""" regression: manipulation.fold_and_pinch declares fold_force_n + object.

Pre- DumplingECM read fold_force_n + object from `skill.parameters`
without declaring them in
`bridge/configs/contracts/manipulation_fold_and_pinch.json`, so a planner
could send `fold_force_n=1000` and the bridge would forward it straight to
the gripper. These tests pin the new declarations + the Gate 3 enforcement.
"""

from __future__ import annotations

import pytest

from bridge.app.aeros.admission import AdmissionEngine
from bridge.app.aeros.bridge import AEROSBridge
from bridge.app.aeros.contract import ContractChecker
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
            registered_capabilities=["manipulation.fold_and_pinch"],
        ),
        policy=PolicyEngine(),
        contract=ContractChecker(),
    )


def _intent(
    parameters: dict[str, float | str], *, environment: str = "sim_relaxed",
) -> StructuredIntent:
    return StructuredIntent(
        planner_id="test-planner",
        goal=GoalSpec(description="fold dumpling", natural_language="fold dumpling"),
        proposed_skills=[
            ProposedSkill(
                skill_id="manipulation.fold_and_pinch",
                ecm_id="DumplingECM",
                parameters=parameters,
            ),
        ],
        context=IntentContext(world_state_snapshot={"environment": environment}),
    )


def test_fold_and_pinch_contract_declares_consumed_parameters() -> None:
    """Every parameter DumplingECM reads must be declared."""
    view = ContractChecker().view("manipulation.fold_and_pinch")
    assert view is not None
    declared = {spec.name for spec in view.parameters}
    assert declared == {"fold_force_n", "object"}


@pytest.mark.asyncio
async def test_fold_force_n_above_50n_denies() -> None:
    """fold_force_n=1000 is well above the declared 50 N max; Gate 3 must DENY."""
    decision, _ = await _bridge().process(
        _intent({"fold_force_n": 1000.0, "object": "pork_dumpling_skin"}),
    )
    assert decision.final_verdict == "deny"
    incompatible = [r for r in decision.contract_results if not r.compatible]
    assert any(
        "sig.parameters" in r.reason and "'fold_force_n'" in r.reason
        for r in incompatible
    ), incompatible
    contract_events = [e for e in decision.trace if e.stage == "contract"]
    assert any(e.event_type == "deny" for e in contract_events)


@pytest.mark.asyncio
async def test_negative_fold_force_n_denies() -> None:
    """fold_force_n=-1 is below the declared 0 N floor."""
    decision, _ = await _bridge().process(
        _intent({"fold_force_n": -1.0}),
    )
    assert decision.final_verdict == "deny"
    assert any(
        "sig.parameters" in r.reason and "'fold_force_n'" in r.reason
        for r in decision.contract_results
        if not r.compatible
    )


@pytest.mark.asyncio
async def test_in_bound_fold_executes() -> None:
    """The investor demo's fold_force_n=5.0 must keep passing."""
    decision, _ = await _bridge().process(
        _intent({"fold_force_n": 5.0, "object": "pork_dumpling_skin"}),
    )
    assert decision.final_verdict == "execute"


def test_fold_and_pinch_contract_version_bumped() -> None:
    """ minor bump on the schema-superset edit."""
    view = ContractChecker().view("manipulation.fold_and_pinch")
    assert view is not None
    assert view.contract_version == "1.1.0"

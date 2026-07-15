""" regression: navigation.move_to declares x/y/z parameter bounds.

Before  the navigation ECM read x/y/z from `skill.parameters` without
those parameters being declared in `bridge/configs/contracts/navigation.json`,
so Gate 3 had nothing to validate against — a planner could send y=999 and
the bridge would forward it straight to the drive base. These tests pin the
new declarations + the Gate 3 enforcement that closes that gap.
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
        admission=AdmissionEngine(registered_capabilities=["navigation.move_to"]),
        policy=PolicyEngine(),
        contract=ContractChecker(),
    )


def _intent(parameters: dict[str, float]) -> StructuredIntent:
    return StructuredIntent(
        planner_id="test-planner",
        goal=GoalSpec(description="navigate", natural_language="navigate"),
        proposed_skills=[
            ProposedSkill(
                skill_id="navigation.move_to",
                ecm_id="NavigationECM",
                parameters=parameters,
            ),
        ],
        context=IntentContext(world_state_snapshot={"environment": "sim_relaxed"}),
    )


def test_navigation_contract_declares_xyz() -> None:
    """The new `parameters` block must reach _ECMContractView.parameters."""
    view = ContractChecker().view("navigation.move_to")
    assert view is not None
    declared = {spec.name for spec in view.parameters}
    assert declared == {"x", "y", "z"}


@pytest.mark.asyncio
async def test_y_above_workspace_bound_denies() -> None:
    """y=999 lies outside the declared [-2, 2] workspace; Gate 3 must DENY."""
    decision, _ = await _bridge().process(
        _intent({"x": 0.5, "y": 999.0, "z": 0.3}),
    )
    assert decision.final_verdict == "deny"
    incompatible = [r for r in decision.contract_results if not r.compatible]
    assert any(
        "sig.parameters" in r.reason and "'y'" in r.reason
        for r in incompatible
    ), incompatible
    contract_events = [e for e in decision.trace if e.stage == "contract"]
    assert any(e.event_type == "deny" for e in contract_events)


@pytest.mark.asyncio
async def test_z_below_floor_denies() -> None:
    """z=-1 lies below the declared [0, 2] floor."""
    decision, _ = await _bridge().process(
        _intent({"x": 0.0, "y": 0.0, "z": -1.0}),
    )
    assert decision.final_verdict == "deny"
    assert any(
        "sig.parameters" in r.reason and "'z'" in r.reason
        for r in decision.contract_results
        if not r.compatible
    )


@pytest.mark.asyncio
async def test_in_bound_xyz_executes() -> None:
    """The demo's own (0.5, 0.1, 0.27) target must keep passing — no regression."""
    decision, _ = await _bridge().process(
        _intent({"x": 0.5, "y": 0.1, "z": 0.27}),
    )
    assert decision.final_verdict == "execute"


def test_navigation_contract_version_bumped() -> None:
    """ minor bump on the schema-superset edit."""
    view = ContractChecker().view("navigation.move_to")
    assert view is not None
    assert view.contract_version == "1.2.0"

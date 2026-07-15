""" regression: manipulation.place declares place_x/y/z, carry_z, object.

Pre- the place ECM read place_x/place_y/place_z/carry_z/object from
`skill.parameters` without declaring them in
`bridge/configs/contracts/manipulation_place.json`, so a planner could pass
`place_x=10` (well outside the workshop) and Gate 3 would wave it through.
These tests pin the new declarations + the Gate 3 enforcement.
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
        admission=AdmissionEngine(registered_capabilities=["manipulation.place"]),
        policy=PolicyEngine(),
        contract=ContractChecker(),
    )


def _intent(
    parameters: dict[str, float | str], *, environment: str = "sim_relaxed",
) -> StructuredIntent:
    return StructuredIntent(
        planner_id="test-planner",
        goal=GoalSpec(description="place", natural_language="place"),
        proposed_skills=[
            ProposedSkill(
                skill_id="manipulation.place",
                ecm_id="ManipulationECM",
                parameters=parameters,
            ),
        ],
        context=IntentContext(world_state_snapshot={"environment": environment}),
    )


def test_place_contract_declares_all_consumed_parameters() -> None:
    """Every parameter `_PlaceV1`/`_PlaceV2` reads must be declared."""
    view = ContractChecker().view("manipulation.place")
    assert view is not None
    declared = {spec.name for spec in view.parameters}
    assert declared == {"place_x", "place_y", "place_z", "carry_z", "object"}


@pytest.mark.asyncio
async def test_place_x_far_outside_workspace_denies() -> None:
    """place_x=10 lies outside the declared [-2, 2] workspace; Gate 3 must DENY."""
    decision, _ = await _bridge().process(
        _intent({"place_x": 10.0, "place_y": 0.0, "place_z": 0.4}),
    )
    assert decision.final_verdict == "deny"
    incompatible = [r for r in decision.contract_results if not r.compatible]
    assert any(
        "sig.parameters" in r.reason and "'place_x'" in r.reason
        for r in incompatible
    ), incompatible
    contract_events = [e for e in decision.trace if e.stage == "contract"]
    assert any(e.event_type == "deny" for e in contract_events)


@pytest.mark.asyncio
async def test_carry_z_above_workshop_ceiling_denies() -> None:
    """carry_z=2.0 is above the workshop ceiling clearance (~0.6m)."""
    decision, _ = await _bridge().process(
        _intent({
            "place_x": 0.5, "place_y": 0.0, "place_z": 0.4,
            "carry_z": 2.0,  # exceeds 0.6 m ceiling
        }),
    )
    assert decision.final_verdict == "deny"
    assert any(
        "sig.parameters" in r.reason and "'carry_z'" in r.reason
        for r in decision.contract_results
        if not r.compatible
    )


@pytest.mark.asyncio
async def test_object_must_be_string() -> None:
    """`object` is declared as type=string; sending a number is a contract violation."""
    decision, _ = await _bridge().process(
        _intent({"place_x": 0.5, "place_y": 0.0, "place_z": 0.4, "object": 42}),
    )
    assert decision.final_verdict == "deny"
    assert any(
        "sig.parameters" in r.reason and "'object'" in r.reason
        for r in decision.contract_results
        if not r.compatible
    )


@pytest.mark.asyncio
async def test_in_bound_place_executes() -> None:
    """The mock-planner's (0.5, -0.18, 0.34) + carry_z=0.45 target must still pass."""
    decision, _ = await _bridge().process(
        _intent({
            "place_x": 0.5, "place_y": -0.18, "place_z": 0.34,
            "carry_z": 0.45, "object": "red_cup",
        }),
    )
    assert decision.final_verdict == "execute"


def test_place_contract_version_bumped() -> None:
    """ minor bump on the schema-superset edit."""
    view = ContractChecker().view("manipulation.place")
    assert view is not None
    assert view.contract_version == "1.2.0"

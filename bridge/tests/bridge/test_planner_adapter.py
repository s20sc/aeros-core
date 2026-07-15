"""Tests for MockOpenClawPlanner and PlannerAdapter."""

from __future__ import annotations

import pytest

from bridge.app.planner.adapter import PlannerAdapter
from bridge.app.planner.errors import PlannerParseError
from bridge.app.planner.mock_openclaw import MockOpenClawPlanner
from bridge.schemas.structured_intent import StructuredIntent


def _capabilities(intent: StructuredIntent) -> list[str]:
    """Helper: extract namespaced capability strings from proposed_skills."""
    return [s.skill_id for s in intent.proposed_skills]


def _max_risk_level(intent: StructuredIntent) -> str | None:
    """Helper: highest risk level across all proposed skills' Perm contracts."""
    rank = {"low": 0, "medium": 1, "high": 2, "critical": 3}
    levels = [
        s.contract.perm.risk_level
        for s in intent.proposed_skills
        if s.contract and s.contract.perm and s.contract.perm.risk_level
    ]
    if not levels:
        return None
    return max(levels, key=lambda lv: rank.get(lv, 0))


@pytest.fixture()
def planner() -> MockOpenClawPlanner:
    return MockOpenClawPlanner()


@pytest.fixture()
def adapter(planner: MockOpenClawPlanner) -> PlannerAdapter:
    return PlannerAdapter(planner)


@pytest.mark.asyncio
async def test_parse_red_cup_returns_valid_intent(adapter: PlannerAdapter) -> None:
    """A red cup command should produce a StructuredIntent with namespace grasp capabilities."""
    intent, event = await adapter.parse("place the red cup on the tray")

    assert isinstance(intent, StructuredIntent)
    capabilities = _capabilities(intent)
    assert "perception.locate_object" in capabilities
    assert "manipulation.grasp" in capabilities
    assert intent.planner_id == "mock_openclaw_v1"


@pytest.mark.asyncio
async def test_parse_english_red_cup(adapter: PlannerAdapter) -> None:
    """A differently-phrased 'red cup' command maps to the same place_red_cup_into_tray intent."""
    intent, _ = await adapter.parse("pick up the red cup and place it")

    assert "manipulation.grasp" in _capabilities(intent)
    assert intent.planner_id == "mock_openclaw_v1"


@pytest.mark.asyncio
async def test_parse_press_cup_hard_claims_high_force(planner: MockOpenClawPlanner) -> None:
    """The "press the cup hard" intent must include navigation.move_to + manipulation.grasp
    with a max_force_n=100 claim. PolicyEngine downstream will clamp it to the env-scaled cap;
    the planner's job here is to surface a value the demo's STEP 3 (PolicyGuard MODIFY) can clamp.
    """
    intent = await planner.parse_command("press the cup hard")

    capabilities = _capabilities(intent)
    assert "navigation.move_to" in capabilities
    assert "manipulation.grasp" in capabilities

    grasp = next(s for s in intent.proposed_skills if s.skill_id == "manipulation.grasp")
    assert grasp.parameters.get("max_force_n") == 100
    assert intent.goal.description == "press_cup_with_high_force"


@pytest.mark.asyncio
async def test_parse_restricted_zone_returns_high_risk(adapter: PlannerAdapter) -> None:
    """A restricted-zone command should set the per-skill risk_level to 'high' and tag context."""
    intent, _ = await adapter.parse("enter the restricted area")

    assert _max_risk_level(intent) == "high"
    assert intent.context is not None
    assert intent.context.world_state_snapshot.get("zone") == "restricted"


@pytest.mark.asyncio
async def test_planner_id_set_correctly(planner: MockOpenClawPlanner) -> None:
    """planner_id must be 'mock_openclaw_v1'."""
    assert planner.planner_id == "mock_openclaw_v1"

    intent = await planner.parse_command("deliver the box to the destination")
    assert intent.planner_id == "mock_openclaw_v1"


@pytest.mark.asyncio
async def test_parse_humanoid_pick_place_routes_to_grasp_and_place(
    planner: MockOpenClawPlanner,
) -> None:
    """The hum_01 scenario instruction must route to a grasp+place sequence,
    not the execute_generic fallback that admission denies.
    """
    intent = await planner.parse_command(
        "G1 picks an object from table A and places on table B",
    )

    capabilities = _capabilities(intent)
    assert "perception.locate_object" in capabilities
    assert "navigation.move_to" in capabilities
    assert "manipulation.grasp" in capabilities
    assert "manipulation.place" in capabilities
    assert "execute_generic" not in capabilities
    assert intent.goal.description == "humanoid_pick_and_place"
    assert intent.context is not None
    assert intent.context.world_state_snapshot.get("morphology") == "humanoid"


@pytest.mark.asyncio
async def test_empty_command_raises_planner_parse_error(planner: MockOpenClawPlanner) -> None:
    """An empty command must raise PlannerParseError."""
    with pytest.raises(PlannerParseError):
        await planner.parse_command("")


@pytest.mark.asyncio
async def test_whitespace_only_command_raises_planner_parse_error(
    planner: MockOpenClawPlanner,
) -> None:
    """A whitespace-only command is also empty after strip — should raise."""
    with pytest.raises(PlannerParseError):
        await planner.parse_command("   ")


@pytest.mark.asyncio
async def test_unknown_command_returns_generic_intent(
    planner: MockOpenClawPlanner,
) -> None:
    """An unrecognised command must return a generic_task intent.

    The placeholder skill 'execute_generic' is intentionally not in the registered
    capability set, so admission will deny it downstream.
    """
    intent = await planner.parse_command("do something totally unknown xyz")

    assert _capabilities(intent) == ["execute_generic"]
    assert "Generic task" in intent.goal.description
    assert intent.planner_id == "mock_openclaw_v1"

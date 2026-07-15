"""Tests for PolicyEngine.apply_clamps (PolicyGuard MODIFY)."""

from __future__ import annotations

import pytest

from aeros.providers.contract import (
    ContractAssertion,
    PermAssertion,
    PhysicalPermission,
)
from aeros.providers.types import GoalSpec, IntentContext, ProposedSkill, StructuredIntent
from bridge.app.aeros.policy import (
    DEFAULT_ECM_MAX_FORCE_N,
    PolicyEngine,
)


def _intent(
    *,
    skills: list[ProposedSkill],
    environment: str | None = None,
) -> StructuredIntent:
    snapshot: dict[str, str | int | float | bool] = {}
    if environment is not None:
        snapshot["environment"] = environment
    return StructuredIntent(
        planner_id="test",
        goal=GoalSpec(description="g", natural_language="g"),
        proposed_skills=skills,
        context=IntentContext(world_state_snapshot=snapshot),
    )


def _grasp(
    *,
    parameters_force: float | None = None,
    contract_force: float | None = None,
) -> ProposedSkill:
    parameters: dict[str, float | int | str | bool] = {}
    if parameters_force is not None:
        parameters["max_force_n"] = parameters_force
    contract: ContractAssertion | None = None
    if contract_force is not None:
        contract = ContractAssertion(
            perm=PermAssertion(physical=PhysicalPermission(max_force_n=contract_force)),
        )
    return ProposedSkill(
        skill_id="manipulation.grasp",
        ecm_id="manip.grasp_basic",
        parameters=parameters,
        contract=contract,
    )


@pytest.fixture()
def engine() -> PolicyEngine:
    return PolicyEngine()


def test_skill_with_no_force_claim_is_unmodified(engine: PolicyEngine) -> None:
    """Skills that don't claim a force value should pass through untouched."""
    intent = _intent(skills=[_grasp()], environment="human_shared")
    clamped, mods = engine.apply_clamps(intent)
    assert mods == []
    assert clamped is intent


def test_force_below_cap_is_unmodified(engine: PolicyEngine) -> None:
    """A 10 N claim is well below human_shared's 25 N cap."""
    intent = _intent(skills=[_grasp(parameters_force=10.0)], environment="human_shared")
    clamped, mods = engine.apply_clamps(intent)
    assert mods == []
    assert clamped.proposed_skills[0].parameters["max_force_n"] == 10.0


def test_force_above_human_shared_cap_clamped_to_25n(engine: PolicyEngine) -> None:
    """human_shared scale_force = 0.5 → cap = 50 * 0.5 = 25 N. A 40 N claim is clamped."""
    intent = _intent(skills=[_grasp(parameters_force=40.0)], environment="human_shared")
    clamped, mods = engine.apply_clamps(intent)
    assert len(mods) == 1
    mod = mods[0]
    assert mod.skill_id == "manipulation.grasp"
    assert mod.original == 40.0
    assert mod.clamped == 25.0
    assert mod.environment == "human_shared"
    # Both the parameters dict and the contract claim should reflect the clamp.
    assert clamped.proposed_skills[0].parameters["max_force_n"] == 25.0
    physical = clamped.proposed_skills[0].contract.perm.physical
    assert physical is not None
    assert physical.max_force_n == 25.0


def test_clamp_reads_from_contract_when_parameters_silent(engine: PolicyEngine) -> None:
    """If the planner only put the force claim on the contract side, we still clamp."""
    intent = _intent(skills=[_grasp(contract_force=40.0)], environment="human_shared")
    clamped, mods = engine.apply_clamps(intent)
    assert len(mods) == 1
    assert mods[0].original == 40.0
    # The parameters dict still doesn't have max_force_n — it's the contract that's clamped.
    physical = clamped.proposed_skills[0].contract.perm.physical
    assert physical is not None
    assert physical.max_force_n == 25.0


def test_sim_relaxed_does_not_clamp_under_50n(engine: PolicyEngine) -> None:
    """sim_relaxed has multiplier 1.0 so the cap equals the ECM's 50 N base."""
    intent = _intent(skills=[_grasp(parameters_force=49.0)], environment="sim_relaxed")
    clamped, mods = engine.apply_clamps(intent)
    assert mods == []
    assert clamped.proposed_skills[0].parameters["max_force_n"] == 49.0


def test_sim_relaxed_does_clamp_above_50n(engine: PolicyEngine) -> None:
    """An above-base claim (60 N > 50 N base) is still clamped even in sim_relaxed."""
    intent = _intent(skills=[_grasp(parameters_force=60.0)], environment="sim_relaxed")
    clamped, mods = engine.apply_clamps(intent)
    assert len(mods) == 1
    assert mods[0].clamped == DEFAULT_ECM_MAX_FORCE_N


def test_default_environment_used_when_world_state_silent(engine: PolicyEngine) -> None:
    """No environment key in world_state → falls back to default (sim_relaxed → cap 50)."""
    intent = _intent(skills=[_grasp(parameters_force=40.0)])
    _, mods = engine.apply_clamps(intent)
    assert mods == []  # 40 < 50, no clamp under default sim_relaxed


def test_multiple_skills_clamped_independently(engine: PolicyEngine) -> None:
    """Mixed-force list under human_shared: only the over-cap skills get records."""
    skills = [
        _grasp(parameters_force=10.0),  # under cap
        _grasp(parameters_force=40.0),  # over cap
        _grasp(parameters_force=15.0),  # under cap
        _grasp(parameters_force=30.0),  # over cap
    ]
    intent = _intent(skills=skills, environment="human_shared")
    clamped, mods = engine.apply_clamps(intent)
    assert len(mods) == 2
    assert [m.original for m in mods] == [40.0, 30.0]
    assert all(m.clamped == 25.0 for m in mods)
    forces = [s.parameters.get("max_force_n") for s in clamped.proposed_skills]
    assert forces == [10.0, 25.0, 15.0, 25.0]

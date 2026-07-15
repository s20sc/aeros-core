"""Regression for : simulated grasp force must not trip the drift watcher.

The simulated Franka previously reported ``force_applied=255 N`` because the
MuJoCo gripper control range was returned as if it were a physical force.
When a "press the cup hard" intent landed inside an evolution canary window,
PolicyEngine clamped ``max_force_n`` to the sim_relaxed cap (50 N), the
executor then dispatched the grasp, the sim reported 255 N, and the
contract-drift watcher rolled the canary back.

These tests pin two invariants so the regression cannot recur:

1. The simulated grasp force constant stays under every env-policy-scaled
   cap (sim_relaxed, real_restricted, human_shared, test_audit) AND under
   the 1.2x drift threshold for the cap PolicyEngine actually emits today
   (DEFAULT_ECM_MAX_FORCE_N = 50 N in sim_relaxed).
2. Routing a press-the-cup-hard-shaped skill through ExecutorBridge with
   the new force does not emit a ``drift_detected`` event.
"""

from __future__ import annotations

from typing import Any

import pytest

from aeros.providers.types import (
    GoalSpec,
    IntentContext,
    ProposedSkill,
    StructuredIntent,
)
from aeros.sim.franka_robot import _GRIPPER_SIM_GRASP_FORCE_N
from bridge.app.aeros.env_policy import EnvPolicyRegistry
from bridge.app.aeros.executor_bridge import ExecutorBridge, _FORCE_DRIFT_RATIO
from bridge.app.aeros.policy import DEFAULT_ECM_MAX_FORCE_N


def _intent(skill: ProposedSkill) -> StructuredIntent:
    return StructuredIntent(
        planner_id="test",
        goal=GoalSpec(description="x", natural_language="x"),
        proposed_skills=[skill],
        context=IntentContext(),
    )


class _GraspEcm:
    """Mimics GraspAndPlaceECM.execute()'s grasp-branch return shape."""

    capabilities = ["manipulation.grasp"]

    def __init__(self, force_n: float) -> None:
        self._force_n = force_n

    async def execute(
        self, *, skill: ProposedSkill, world_state: dict[str, Any]
    ) -> dict[str, Any]:
        return {
            "success": True,
            "grasp_force_n": float(self._force_n),
            "object_id": "unknown",
        }


def test_sim_grasp_force_under_all_env_caps() -> None:
    """The placeholder force must clear every env-scaled cap with drift margin.

    Even the most restrictive env (human_shared, max_force_mult=0.5 → 25 N)
    must leave headroom against the 1.2x drift threshold so a canary that
    clamps max_force_n to the env cap does not roll back on a clean grasp.
    """
    registry = EnvPolicyRegistry.from_yaml()
    for name in registry.names():
        env = registry.get(name)
        cap = env.scale_force(DEFAULT_ECM_MAX_FORCE_N)
        drift_floor = cap * _FORCE_DRIFT_RATIO
        assert _GRIPPER_SIM_GRASP_FORCE_N < drift_floor, (
            f"sim grasp force {_GRIPPER_SIM_GRASP_FORCE_N} N would trip "
            f"drift in env {name!r} (cap={cap} N, drift_floor={drift_floor} N)"
        )


@pytest.mark.asyncio
async def test_press_the_cup_hard_canary_clean_through_executor() -> None:
    """Repro of : a clamped press-cup grasp must not emit drift_detected."""
    # The shape the planner emits for "press the cup hard" after PolicyEngine
    # has clamped max_force_n to DEFAULT_ECM_MAX_FORCE_N (sim_relaxed).
    skill = ProposedSkill(
        skill_id="manipulation.grasp",
        ecm_id="manip.grasp_basic",
        parameters={"max_force_n": DEFAULT_ECM_MAX_FORCE_N},
    )
    ecm = _GraspEcm(force_n=_GRIPPER_SIM_GRASP_FORCE_N)
    executor = ExecutorBridge({"manipulation.grasp": ecm}, robot=None)
    result = await executor.execute(_intent(skill), execution_id="the change")

    drift_events = [e for e in result.trace if e.event_type == "drift_detected"]
    assert drift_events == [], (
        f"sim grasp force {_GRIPPER_SIM_GRASP_FORCE_N} N tripped drift "
        f"against clamped claim {DEFAULT_ECM_MAX_FORCE_N} N: {drift_events}"
    )
    assert result.success is True

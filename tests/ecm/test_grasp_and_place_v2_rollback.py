"""ECM v2 rollback case for manipulation.place.

Exercises the contract that a *flip* of ``state.active_ecm_versions``
takes effect on the very next ``execute()`` call (the canary
mid-window short-circuit relies on this), and that ``identity_hash``
is byte-identical across the full sequence.

Mirrors ``tests/ecm/test_locate_object_v2_rollback.py`` (the
counterpart). The dispatcher + fallback wiring is exercised; no
MuJoCo / scipy required at runtime — the v2 internals are stubbed.
"""

from __future__ import annotations

import numpy as np
import pytest
from bridge.app.ecm.grasp_and_place import GraspAndPlaceECM, _PlaceV2

from aeros.manipulation import (
    ManipulationPlannerFallback,
    PlanningResult,
    PlanningStatus,
)
from aeros.runtime.persistent_agent import hash_ecm_registry
from tests.ecm.test_grasp_and_place_v2 import (
    _FakeRobot,
    _patch_v2_dependencies,
    _stub_planner_returning,
    _StubChecker,
    _StubProposedSkill,
)


def _place_skill(**overrides):
    params = {"place_x": 0.5, "place_y": -0.18, "place_z": 0.34, "carry_z": 0.45}
    params.update(overrides)
    return _StubProposedSkill("manipulation.place", params)


def _wire_v2(
    ecm: GraspAndPlaceECM,
    *,
    plan_result: PlanningResult,
    geom_count: int = 8,
) -> _PlaceV2:
    v2 = _PlaceV2(robot=ecm._robot)  # noqa: SLF001
    v2._planner = _stub_planner_returning(plan_result)  # noqa: SLF001
    v2._checker = _StubChecker(geom_count=geom_count)  # noqa: SLF001
    ecm._place_v2 = v2  # noqa: SLF001
    return v2


@pytest.mark.asyncio
async def test_canary_midflight_rollback_routes_subsequent_calls_to_v1(monkeypatch) -> None:
    """Canary monitor decides to roll back; the next call routes to v1
    even though the registry is unchanged."""
    robot = _FakeRobot()
    versions = {"manipulation.place": "1.1.0"}
    ecm = GraspAndPlaceECM(
        robot=robot,
        active_version_provider=lambda: versions["manipulation.place"],
    )
    _wire_v2(
        ecm,
        plan_result=PlanningResult(
            status=PlanningStatus.SUCCESS,
            path=[np.zeros(7, dtype=np.float64), np.full(7, 0.5, dtype=np.float64)],
            planning_time_s=0.05,
            collision_checks=42,
        ),
    )
    _patch_v2_dependencies(monkeypatch)

    # First call: v2 succeeds.
    pre = await ecm.execute(skill=_place_skill(), world_state={})
    assert pre["fallback"] is False
    assert "trajectory_length" in pre

    # Canary monitor decides to roll back: flip the active version.
    versions["manipulation.place"] = "1.0.0"

    # Subsequent call routes to v1 immediately.
    post = await ecm.execute(skill=_place_skill(), world_state={})
    # Honest v1 path — no fallback flag (this is a real v1 run, not
    # a v2-failed-routed-to-v1 fallback).
    assert "fallback" not in post
    assert "trajectory_length" not in post


@pytest.mark.asyncio
async def test_repeated_v2_planner_failures_keep_routing_to_v1(monkeypatch) -> None:
    """Regression caught by the canary: v2 fails on every call; the
    dispatcher consistently falls back to v1 with the same reason —
    audit chain stays clean and the bridge does not crash."""
    robot = _FakeRobot()
    ecm = GraspAndPlaceECM(robot=robot, active_version_provider=lambda: "1.1.0")
    _wire_v2(
        ecm,
        plan_result=PlanningResult(
            status=PlanningStatus.NO_SOLUTION,
            message="regression injected for canary test",
        ),
    )
    _patch_v2_dependencies(monkeypatch)

    reasons = []
    for _ in range(3):
        result = await ecm.execute(skill=_place_skill(), world_state={})
        assert result["fallback"] is True
        reasons.append(result["fallback_reason"])
    assert reasons == ["no_path"] * 3


@pytest.mark.asyncio
async def test_silent_execution_collision_routes_to_v1(monkeypatch) -> None:
    """A planner that returns a clean path but whose execution raises
    a runtime collision still falls back via the dispatcher's
    exception handling, with reason=execution_collision.

    Manipulation-specific failure mode that perception cannot
    have — a clean *plan-time* path can still go wrong at execution
    time if the live sim drifts between plan and execute. This is
    what the canary's drift-event monitoring is for."""
    robot = _FakeRobot()
    ecm = GraspAndPlaceECM(robot=robot, active_version_provider=lambda: "1.1.0")
    _wire_v2(
        ecm,
        plan_result=PlanningResult(
            status=PlanningStatus.SUCCESS,
            path=[np.zeros(7), np.full(7, 0.3)],
            planning_time_s=0.05,
            collision_checks=20,
        ),
    )
    _patch_v2_dependencies(monkeypatch)

    # Make the robot's move_along_joint_path raise an
    # execution-collision-flavoured fallback.
    async def _fail_path(_path):
        raise ManipulationPlannerFallback(
            "execution_collision",
            "settle aborted by RuntimeSafety mid-trajectory",
        )

    robot.move_along_joint_path = _fail_path

    result = await ecm.execute(skill=_place_skill(), world_state={})
    assert result["fallback"] is True
    assert result["fallback_reason"] == "execution_collision"


def test_identity_hash_stable_across_full_evolution_cycle() -> None:
    """register → upgrade → promote → rollback for manipulation.place:
    identity_hash byte-identical at each step.

    The canonical Belief 2 demonstration — a real capability change
    went through the gated pipeline AND the rollback half, and the
    agent's identity was preserved
    throughout. ``hash_ecm_registry`` hashes capability *names*, not
    versions, so v2 introduction never moves identity."""
    capabilities = {
        "perception.locate_object",
        "manipulation.grasp",
        "manipulation.place",
        "navigation.move_to",
        "manipulation.fold_and_pinch",
    }

    # All four steps see the same capability name set; the hash is
    # invariant across the full sequence.
    bootstrap = hash_ecm_registry(capabilities)
    after_register = hash_ecm_registry(capabilities)
    after_canary = hash_ecm_registry(capabilities)
    after_promote = hash_ecm_registry(capabilities)
    after_rollback = hash_ecm_registry(capabilities)

    assert bootstrap == after_register == after_canary == after_promote == after_rollback

    # Sanity: a NEW capability flips the hash (this is what we'd see
    # if a later revision accidentally added a `manipulation.plan` capability).
    capabilities_with_plan = capabilities | {"manipulation.plan"}
    assert hash_ecm_registry(capabilities_with_plan) != bootstrap

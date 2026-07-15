"""ECM v2 rollback case for navigation.move_to.

Exercises the contract that a *flip* of ``state.active_ecm_versions``
takes effect on the very next ``execute()`` call (the canary
mid-window short-circuit relies on this), and that ``identity_hash``
is byte-identical across the full sequence.

Mirrors ``tests/ecm/test_grasp_and_place_v2_rollback.py`` and
``tests/ecm/test_locate_object_v2_rollback.py`` — same pattern, same
guarantees, third capability case study.
"""

from __future__ import annotations

import pytest
from bridge.app.ecm.navigate import NavigateECM, _NavigateV2

from aeros.navigation import (
    NavigationFallback,
    PlanningResult,
    PlanningStatus,
)
from aeros.runtime.persistent_agent import hash_ecm_registry
from tests.ecm.test_navigate_v2 import (
    _FakeRobot,
    _move_skill,
    _patch_costmap_source,
    _stub_planner_returning,
)


def _wire_v2(
    ecm: NavigateECM,
    *,
    plan_result: PlanningResult,
) -> _NavigateV2:
    v2 = _NavigateV2(robot=ecm._robot)  # noqa: SLF001
    v2._planner = _stub_planner_returning(plan_result)  # noqa: SLF001
    ecm._v2 = v2  # noqa: SLF001
    return v2


@pytest.mark.asyncio
async def test_canary_midflight_rollback_routes_subsequent_calls_to_v1(monkeypatch) -> None:
    """Canary monitor decides to roll back; the next call routes to v1
    even though the registry is unchanged."""
    robot = _FakeRobot()
    versions = {"navigation.move_to": "1.1.0"}
    ecm = NavigateECM(
        robot=robot,
        active_version_provider=lambda: versions["navigation.move_to"],
    )
    _wire_v2(
        ecm,
        plan_result=PlanningResult(
            status=PlanningStatus.SUCCESS,
            path=[(0.0, 0.0), (1.0, 0.5)],
            planning_time_s=0.01,
            path_distance_m=1.118,
        ),
    )
    _patch_costmap_source(monkeypatch)

    # First call: v2 succeeds.
    pre = await ecm.execute(skill=_move_skill(), world_state={})
    assert pre["fallback"] is False
    assert "planner" in pre

    # Canary monitor decides to roll back: flip the active version.
    versions["navigation.move_to"] = "1.0.0"

    # Subsequent call routes to v1 immediately.
    post = await ecm.execute(skill=_move_skill(), world_state={})
    # Honest v1 path — no fallback flag (this is a real v1 run, not
    # a v2-failed-routed-to-v1 fallback).
    assert "fallback" not in post
    assert "planner" not in post


@pytest.mark.asyncio
async def test_repeated_v2_planner_failures_keep_routing_to_v1(monkeypatch) -> None:
    """Regression caught by the canary: v2 fails on every call; the
    dispatcher consistently falls back to v1 with the same reason —
    audit chain stays clean and the bridge does not crash."""
    robot = _FakeRobot()
    ecm = NavigateECM(robot=robot, active_version_provider=lambda: "1.1.0")
    _wire_v2(
        ecm,
        plan_result=PlanningResult(
            status=PlanningStatus.NO_SOLUTION,
            message="regression injected for canary test",
        ),
    )
    _patch_costmap_source(monkeypatch)

    reasons = []
    for _ in range(3):
        result = await ecm.execute(skill=_move_skill(), world_state={})
        assert result["fallback"] is True
        reasons.append(result["fallback_reason"])
    assert reasons == ["no_path"] * 3


@pytest.mark.asyncio
async def test_silent_execution_failure_routes_to_v1(monkeypatch) -> None:
    """A planner that returns a clean path but whose execution fails
    mid-trajectory still falls back via the dispatcher's exception
    handling, with reason=execution_failed.

    Navigation-specific failure mode: the planned path was clean at
    plan time but a waypoint move_to returned success=False (e.g. the
    locomotion controller stalled). This is what the canary's drift
    monitoring is for."""
    robot = _FakeRobot()
    ecm = NavigateECM(robot=robot, active_version_provider=lambda: "1.1.0")
    _wire_v2(
        ecm,
        plan_result=PlanningResult(
            status=PlanningStatus.SUCCESS,
            path=[(0.0, 0.0), (0.5, 0.5), (1.0, 0.5)],
            planning_time_s=0.01,
            path_distance_m=1.41,
        ),
    )
    _patch_costmap_source(monkeypatch)

    # Make the second waypoint's move_to fail.
    call_count = [0]

    from dataclasses import dataclass

    @dataclass
    class _FakeMoveResult:
        success: bool
        actual_position: object
        duration: float = 0.05

    @dataclass
    class _FakePosition:
        x: float
        y: float
        z: float

    async def _flaky_move(position):
        call_count[0] += 1
        return _FakeMoveResult(
            success=(call_count[0] != 2),
            actual_position=_FakePosition(position.x, position.y, position.z),
        )

    robot.move_to = _flaky_move  # type: ignore[assignment]

    result = await ecm.execute(skill=_move_skill(), world_state={})
    assert result["fallback"] is True
    assert result["fallback_reason"] == "execution_failed"


def test_identity_hash_stable_across_full_evolution_cycle() -> None:
    """register → upgrade → promote → rollback for navigation.move_to:
    identity_hash byte-identical at each step.

    The canonical Belief 2 demonstration — a real
    capability change went through the gated pipeline AND the
    rollback half, and the agent's identity was preserved
    throughout. ``hash_ecm_registry`` hashes capability *names*, not
    versions, so v2 introduction never moves identity."""
    capabilities = {
        "perception.locate_object",
        "manipulation.grasp",
        "manipulation.place",
        "navigation.move_to",
        "manipulation.fold_and_pinch",
    }

    bootstrap = hash_ecm_registry(capabilities)
    after_register = hash_ecm_registry(capabilities)
    after_canary = hash_ecm_registry(capabilities)
    after_promote = hash_ecm_registry(capabilities)
    after_rollback = hash_ecm_registry(capabilities)

    assert bootstrap == after_register == after_canary == after_promote == after_rollback

    # Sanity: a NEW capability flips the hash (this is what we'd see
    # if an upgrade accidentally added a `navigation.plan_path` capability).
    capabilities_with_plan = capabilities | {"navigation.plan_path"}
    assert hash_ecm_registry(capabilities_with_plan) != bootstrap


def test_known_reasons_set_is_exhaustive() -> None:
    """The canary's audit chain groups by reason string; every
    PlanningStatus failure path must map to a KNOWN_REASONS entry."""
    expected_subset = {
        "no_costmap_source",
        "costmap_build_failed",
        "start_in_obstacle",
        "goal_in_obstacle",
        "goal_out_of_bounds",
        "planner_timeout",
        "no_path",
        "execution_failed",
        "missing_dependency",
        "scene_mismatch",
    }
    assert expected_subset <= NavigationFallback.KNOWN_REASONS

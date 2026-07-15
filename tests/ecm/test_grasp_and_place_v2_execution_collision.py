"""ECM v2 execution-collision fallback for manipulation.place.

The motion planner can produce a collision-free path that the robot
backend then aborts mid-execution — typically because RuntimeSafety
detects an unmodelled obstacle, or because state has drifted between
plan-time and execute-time. Pre- the v2 ECM ignored
``move_along_joint_path`` returning ``success=False``: it proceeded
to ``place_held_object_at`` / ``release`` and stamped the result with
``fallback=False``, masking a real execution-collision event.

This test pins the corrected behaviour: when the joint-path executor
returns ``success=False``, the v2 ECM must raise
``ManipulationPlannerFallback("execution_collision")`` so the
dispatcher routes to v1 and stamps ``fallback=True`` /
``fallback_reason='execution_collision'``.

The fixtures mirror ``tests/ecm/test_grasp_and_place_v2.py`` so the
v2 path runs in pure-python (stubbed planner / IK / collision
checker / robot) — no MuJoCo / scipy required.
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
from tests.ecm.test_grasp_and_place_v2 import (
    _FakeMoveResult,
    _FakePosition,
    _FakeRobot,
    _patch_v2_dependencies,
    _stub_planner_returning,
    _StubChecker,
    _StubProposedSkill,
)


def _place_skill():
    return _StubProposedSkill(
        "manipulation.place",
        {"place_x": 0.5, "place_y": -0.18, "place_z": 0.34, "carry_z": 0.45},
    )


class _AbortingRobot(_FakeRobot):
    """Robot whose ``move_along_joint_path`` reports ``success=False``.

    Mirrors the RuntimeSafety abort path: the simulator (or hardware)
    decided mid-trajectory that the arm cannot complete the planned
    move and halted in an unexpected pose. ``release`` /
    ``place_held_object_at`` MUST NOT be invoked after this point —
    the regression below pins both contracts.
    """

    async def move_along_joint_path(self, path: list) -> _FakeMoveResult:
        self.move_calls.append(list(path))
        return _FakeMoveResult(
            success=False,
            actual_position=_FakePosition(0.4, -0.1, 0.5),  # mid-trajectory pose
        )


@pytest.mark.asyncio
async def test_execution_collision_does_not_release_or_place(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Pre-: ``release`` was called even though execution aborted.

    The fix must (a) raise ``ManipulationPlannerFallback`` with reason
    ``execution_collision`` and (b) NOT call ``place_held_object_at`` or
    ``release`` — those are the v1 fallback's responsibility once the
    dispatcher routes to it.
    """
    robot = _AbortingRobot()
    plan_result = PlanningResult(
        status=PlanningStatus.SUCCESS,
        path=[
            np.zeros(7, dtype=np.float64),
            np.full(7, 0.5, dtype=np.float64),
            np.full(7, 1.0, dtype=np.float64),
        ],
        planning_time_s=0.05,
        iterations=20,
        collision_checks=80,
        message="path found",
    )
    v2 = _PlaceV2(robot=robot)
    v2._planner = _stub_planner_returning(plan_result)  # noqa: SLF001
    v2._checker = _StubChecker()  # noqa: SLF001
    _patch_v2_dependencies(monkeypatch)

    with pytest.raises(ManipulationPlannerFallback) as excinfo:
        await v2.execute(skill=_place_skill(), world_state={})

    assert excinfo.value.reason == "execution_collision"
    assert "execution_collision" in str(excinfo.value)
    # Critical: the v2 path bailed before doing the side-effecting
    # cup placement / gripper release. The dispatcher's v1 fallback
    # owns those steps.
    assert robot.released == 0
    assert robot.placed == []


@pytest.mark.asyncio
async def test_dispatcher_routes_execution_collision_to_v1(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """End-to-end: the dispatcher must surface fallback=True / reason.

    The investor demo's STEP 2 trichotomy (v2-success / v2→v1-fallback /
    v1-native) renders the ``fallback_reason`` line directly off this
    response shape, so we pin it here.
    """
    robot = _AbortingRobot()
    ecm = GraspAndPlaceECM(robot=robot, active_version_provider=lambda: "1.1.0")
    plan_result = PlanningResult(
        status=PlanningStatus.SUCCESS,
        path=[
            np.zeros(7, dtype=np.float64),
            np.full(7, 0.5, dtype=np.float64),
            np.full(7, 1.0, dtype=np.float64),
        ],
        planning_time_s=0.05,
        iterations=20,
        collision_checks=80,
        message="path found",
    )
    v2 = _PlaceV2(robot=robot)
    v2._planner = _stub_planner_returning(plan_result)  # noqa: SLF001
    v2._checker = _StubChecker()  # noqa: SLF001
    ecm._place_v2 = v2  # noqa: SLF001
    _patch_v2_dependencies(monkeypatch)

    result = await ecm.execute(skill=_place_skill(), world_state={})

    assert result["fallback"] is True
    assert result["fallback_reason"] == "execution_collision"
    # v1 keys come from the v1 fallback execution; ``released=True``
    # confirms the v1 path actually ran (and not the v2 path masking
    # the collision with its own release call).
    assert result["released"] is True
    # Reason is one of the canonical KNOWN_REASONS — guard against typos.
    assert "execution_collision" in ManipulationPlannerFallback.KNOWN_REASONS


@pytest.mark.asyncio
async def test_clean_execution_still_succeeds(monkeypatch: pytest.MonkeyPatch) -> None:
    """Sanity: a successful execution still flows through cleanly.

    The fix must not regress the happy path; ``move_result.success ==
    True`` continues to produce the v1-superset response with
    ``fallback=False``.
    """
    robot = _FakeRobot()  # default move_along_joint_path returns success=True
    ecm = GraspAndPlaceECM(robot=robot, active_version_provider=lambda: "1.1.0")
    plan_result = PlanningResult(
        status=PlanningStatus.SUCCESS,
        path=[
            np.zeros(7, dtype=np.float64),
            np.full(7, 0.5, dtype=np.float64),
            np.full(7, 1.0, dtype=np.float64),
            np.full(7, 1.5, dtype=np.float64),
        ],
        planning_time_s=0.07,
        iterations=42,
        collision_checks=130,
        message="path found",
    )
    v2 = _PlaceV2(robot=robot)
    v2._planner = _stub_planner_returning(plan_result)  # noqa: SLF001
    v2._checker = _StubChecker()  # noqa: SLF001
    ecm._place_v2 = v2  # noqa: SLF001
    _patch_v2_dependencies(monkeypatch)

    result = await ecm.execute(skill=_place_skill(), world_state={})

    assert result["fallback"] is False
    assert result["fallback_reason"] is None
    assert robot.released == 1
    assert len(robot.placed) == 1

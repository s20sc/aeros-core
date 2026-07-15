"""Unit tests for the RRT-Connect planner — no MuJoCo / sim deps.

The planner is exercised against a pure-numpy stub collision checker
so these tests run on default install (no ``[planner]`` extras
required). MuJoCo-backed integration tests live in
``tests/ecm/test_grasp_and_place_v2_integration.py``.
"""

from __future__ import annotations

import numpy as np
import pytest

from aeros.manipulation import (
    ManipulationPlannerFallback,
    PlanningStatus,
    RRTConnectPlanner,
)
from aeros.manipulation.planner import time_parameterise


class StubChecker:
    """Free-space collision checker — every config is collision-free."""

    def __init__(self) -> None:
        self._count = 0

    @property
    def collision_check_count(self) -> int:
        return self._count

    def is_config_collision_free(self, qpos):  # noqa: ARG002
        self._count += 1
        return True

    def is_edge_collision_free(self, start, end, step):  # noqa: ARG002
        self._count += 1
        return True


class BlockingChecker:
    """Reject every candidate — start and goal are themselves blocked."""

    def __init__(self, *, block_start: bool = False, block_goal: bool = False):
        self._count = 0
        self.block_start = block_start
        self.block_goal = block_goal
        # Hash a config to a stable bytes key for membership.
        self._known_blocked: set[bytes] = set()

    def remember_block(self, qpos):
        self._known_blocked.add(np.asarray(qpos, dtype=np.float64).tobytes())

    @property
    def collision_check_count(self) -> int:
        return self._count

    def is_config_collision_free(self, qpos):
        self._count += 1
        if qpos.tobytes() in self._known_blocked:
            return False
        return True

    def is_edge_collision_free(self, start, end, step):  # noqa: ARG002
        self._count += 1
        return (
            start.tobytes() not in self._known_blocked and end.tobytes() not in self._known_blocked
        )


class WallChecker:
    """A wall in q[1] with a doorway when q[2] is raised above 0.5.

    Mimics "obstacle in the way; route around by raising another DOF
    over it" — analogous to the Franka workshop pillar (RRT must lift
    its arm above carry_z to clear).
    """

    def __init__(self) -> None:
        self._count = 0
        self._wall_min = -0.05
        self._wall_max = 0.05
        self._doorway_q2_min = 0.5

    @property
    def collision_check_count(self) -> int:
        return self._count

    def _in_wall(self, qpos) -> bool:
        in_slab = self._wall_min <= float(qpos[1]) <= self._wall_max
        through_door = float(qpos[2]) >= self._doorway_q2_min
        return in_slab and not through_door

    def is_config_collision_free(self, qpos):
        self._count += 1
        return not self._in_wall(qpos)

    def is_edge_collision_free(self, start, end, step):
        self._count += 1
        diff = end - start
        dist = float(np.linalg.norm(diff))
        if dist == 0.0:
            return not self._in_wall(start)
        n = max(int(np.ceil(dist / step)), 1)
        for i in range(n + 1):
            alpha = i / n
            if self._in_wall(start + alpha * diff):
                return False
        return True


# ----- happy-path planning ----- #


def test_plan_succeeds_in_free_space():
    planner = RRTConnectPlanner(rng=np.random.default_rng(seed=42))
    checker = StubChecker()
    start = np.zeros(7, dtype=np.float64)
    goal = np.array([0.5, -0.3, 0.2, -1.0, 0.4, 0.6, 0.1])
    lower = np.full(7, -2.5)
    upper = np.full(7, 2.5)

    result = planner.plan(
        checker=checker,
        start=start,
        goal=goal,
        joint_lower=lower,
        joint_upper=upper,
        timeout_s=2.0,
        max_iterations=2000,
    )

    assert result.status == PlanningStatus.SUCCESS, result.message
    assert len(result.path) >= 2
    np.testing.assert_array_equal(result.path[0], start)
    np.testing.assert_allclose(result.path[-1], goal, atol=planner._goal_tolerance)  # noqa: SLF001
    assert result.collision_checks > 0
    assert result.planning_time_s >= 0.0


def test_plan_reports_collision_at_start():
    planner = RRTConnectPlanner(rng=np.random.default_rng(seed=1))
    checker = BlockingChecker()
    start = np.zeros(7, dtype=np.float64)
    goal = np.ones(7, dtype=np.float64) * 0.3
    checker.remember_block(start)

    result = planner.plan(
        checker=checker,
        start=start,
        goal=goal,
        joint_lower=np.full(7, -2.5),
        joint_upper=np.full(7, 2.5),
        timeout_s=1.0,
    )
    assert result.status == PlanningStatus.COLLISION_AT_START
    assert result.path == []


def test_plan_reports_collision_at_goal():
    planner = RRTConnectPlanner(rng=np.random.default_rng(seed=1))
    checker = BlockingChecker()
    start = np.zeros(7, dtype=np.float64)
    goal = np.ones(7, dtype=np.float64) * 0.3
    checker.remember_block(goal)

    result = planner.plan(
        checker=checker,
        start=start,
        goal=goal,
        joint_lower=np.full(7, -2.5),
        joint_upper=np.full(7, 2.5),
        timeout_s=1.0,
    )
    assert result.status == PlanningStatus.COLLISION_AT_GOAL


def test_plan_invalid_input_shape_mismatch():
    planner = RRTConnectPlanner()
    checker = StubChecker()
    result = planner.plan(
        checker=checker,
        start=np.zeros(7),
        goal=np.zeros(6),
        joint_lower=np.full(7, -2.5),
        joint_upper=np.full(7, 2.5),
        timeout_s=1.0,
    )
    assert result.status == PlanningStatus.INVALID_INPUT


def test_plan_invalid_input_outside_limits():
    planner = RRTConnectPlanner()
    checker = StubChecker()
    result = planner.plan(
        checker=checker,
        start=np.full(7, 10.0),  # well outside ±2.5
        goal=np.zeros(7),
        joint_lower=np.full(7, -2.5),
        joint_upper=np.full(7, 2.5),
        timeout_s=1.0,
    )
    assert result.status == PlanningStatus.INVALID_INPUT


def test_plan_routes_around_wall():
    """RRT-Connect must produce a path that doesn't cross the y=0 wall."""
    planner = RRTConnectPlanner(rng=np.random.default_rng(seed=7))
    checker = WallChecker()
    # start at q[1] = -0.5 (one side); goal at q[1] = +0.5 (other side).
    # The straight line crosses the wall — RRT must detour.
    start = np.array([0.0, -0.5, 0.0, 0.0, 0.0, 0.0, 0.0])
    goal = np.array([0.0, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0])

    result = planner.plan(
        checker=checker,
        start=start,
        goal=goal,
        joint_lower=np.full(7, -2.5),
        joint_upper=np.full(7, 2.5),
        timeout_s=2.0,
        max_iterations=4000,
    )
    # The wall is in q[1]; the planner must use other DOFs to route
    # around. A successful plan must yield > 2 waypoints (the simplex
    # path is impossible because of the wall).
    assert result.status == PlanningStatus.SUCCESS, result.message
    assert len(result.path) > 2
    # Every adjacent pair must be edge-collision-free under the same
    # checker the planner used.
    for i in range(len(result.path) - 1):
        assert checker.is_edge_collision_free(
            result.path[i],
            result.path[i + 1],
            planner._collision_step_size,  # noqa: SLF001
        )


# ----- simplification ----- #


def test_simplification_reduces_waypoint_count():
    planner = RRTConnectPlanner(
        rng=np.random.default_rng(seed=0),
        simplify_iterations=200,
    )
    checker = StubChecker()
    start = np.zeros(7, dtype=np.float64)
    goal = np.full(7, 1.0, dtype=np.float64)

    result = planner.plan(
        checker=checker,
        start=start,
        goal=goal,
        joint_lower=np.full(7, -2.5),
        joint_upper=np.full(7, 2.5),
        timeout_s=2.0,
    )
    # Free-space simplifies to 2 (start + goal).
    assert result.status == PlanningStatus.SUCCESS
    assert len(result.path) == 2


def test_simplification_off_keeps_intermediate_waypoints():
    planner = RRTConnectPlanner(
        rng=np.random.default_rng(seed=0),
        simplify_iterations=0,
    )
    checker = StubChecker()
    start = np.zeros(7, dtype=np.float64)
    goal = np.full(7, 1.0, dtype=np.float64)

    result = planner.plan(
        checker=checker,
        start=start,
        goal=goal,
        joint_lower=np.full(7, -2.5),
        joint_upper=np.full(7, 2.5),
        timeout_s=2.0,
    )
    assert result.status == PlanningStatus.SUCCESS
    # Without simplification, a 7-DOF path is rarely just 2 waypoints.
    assert len(result.path) >= 3


# ----- fallback exception ----- #


def test_fallback_exception_carries_reason_and_detail():
    exc = ManipulationPlannerFallback("planner_timeout", "exceeded 200ms")
    assert exc.reason == "planner_timeout"
    assert exc.detail == "exceeded 200ms"
    assert "planner_timeout" in str(exc)
    assert "exceeded 200ms" in str(exc)
    assert "planner_timeout" in ManipulationPlannerFallback.KNOWN_REASONS


def test_fallback_exception_accepts_unknown_reason_with_warning():
    # Unknown strings are *allowed* — audit chain may not group them
    # under a known category, but raising must not blow up. This is
    # the same shape 's PerceptionFallback uses.
    exc = ManipulationPlannerFallback("custom_reason")
    assert exc.reason == "custom_reason"
    assert "custom_reason" not in ManipulationPlannerFallback.KNOWN_REASONS


# ----- trajectory time-parameterisation ----- #


def test_time_parameterise_smooths_path():
    path = [
        np.zeros(7, dtype=np.float64),
        np.full(7, 0.5, dtype=np.float64),
        np.full(7, 1.0, dtype=np.float64),
    ]
    smoothed = time_parameterise(path, samples_per_segment=4)
    # 2 segments × 4 samples + 1 = 9.
    assert len(smoothed) == 9
    # First and last must remain anchored at the input endpoints.
    np.testing.assert_array_equal(smoothed[0], path[0])
    np.testing.assert_allclose(smoothed[-1], path[-1], atol=1e-6)


def test_time_parameterise_preserves_short_paths():
    path = [np.zeros(7, dtype=np.float64)]
    out = time_parameterise(path, samples_per_segment=4)
    assert len(out) == 1


# ----- obstacle spec ----- #


def test_obstacle_spec_rejects_zero_extents():
    from aeros.manipulation import ObstacleSpec

    with pytest.raises(ValueError):
        ObstacleSpec(name="bad", position=(0, 0, 0), half_extents=(0.0, 0.1, 0.1))

"""A* unit tests for  (navigation.move_to ECM v2).

Synthetic costmaps in pure-numpy. No MuJoCo / sim dependencies; the
planner only sees the ``Costmap`` interface.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from aeros.navigation import AStarPlanner, ObstacleSpec, PlanningStatus
from aeros.navigation.astar import _octile_heuristic
from aeros.navigation.costmap import CELL_LETHAL, Costmap


def _empty_costmap(side_m: float = 2.0, resolution_m: float = 0.1) -> Costmap:
    half = side_m / 2.0
    return Costmap.from_obstacles(
        [],
        bounds_xy=(-half, -half, half, half),
        resolution_m=resolution_m,
    )


def _planner(seed: int = 42) -> AStarPlanner:
    return AStarPlanner(rng=np.random.default_rng(seed))


def test_astar_straight_line_no_obstacles() -> None:
    cm = _empty_costmap()
    planner = _planner()
    result = planner.plan(
        costmap=cm,
        start_xy=(-0.5, 0.0),
        goal_xy=(0.5, 0.0),
    )
    assert result.status == PlanningStatus.SUCCESS
    assert len(result.path) >= 2
    assert result.path[0] == pytest.approx((-0.5, 0.0))
    assert result.path[-1] == pytest.approx((0.5, 0.0))
    # Distance ~1 m for a straight 1 m walk.
    assert 0.95 < result.path_distance_m < 1.6, result.path_distance_m


def test_astar_routes_around_obstacle() -> None:
    obstacles = [
        ObstacleSpec(name="wall", position=(0.0, 0.0), half_extents=(0.05, 0.3)),
    ]
    cm = Costmap.from_obstacles(
        obstacles,
        bounds_xy=(-1.0, -1.0, 1.0, 1.0),
        resolution_m=0.05,
    )
    planner = _planner()
    result = planner.plan(
        costmap=cm,
        start_xy=(-0.5, 0.0),
        goal_xy=(0.5, 0.0),
    )
    assert result.status == PlanningStatus.SUCCESS
    # Straight-line distance is 1.0 m; routing around the 0.6 m wall
    # adds at least the wall's height (~0.3 m on each side).
    assert result.path_distance_m > 1.05, result.path_distance_m
    # No waypoint sits inside the wall's lethal cells.
    for x, y in result.path:
        cell = cm.world_to_grid((x, y))
        assert cm.cell_value(cell) < int(CELL_LETHAL), (x, y, cell)


def test_astar_no_path_when_walled_off() -> None:
    # Three walls forming a U around the goal, blocking every route.
    obstacles = [
        ObstacleSpec(name="left", position=(0.2, 0.0), half_extents=(0.025, 0.5)),
        ObstacleSpec(name="top", position=(0.4, 0.4), half_extents=(0.225, 0.025)),
        ObstacleSpec(name="bot", position=(0.4, -0.4), half_extents=(0.225, 0.025)),
        ObstacleSpec(name="right", position=(0.6, 0.0), half_extents=(0.025, 0.4)),
    ]
    cm = Costmap.from_obstacles(
        obstacles,
        bounds_xy=(-1.0, -1.0, 1.0, 1.0),
        resolution_m=0.05,
    )
    planner = _planner()
    result = planner.plan(
        costmap=cm,
        start_xy=(-0.5, 0.0),
        goal_xy=(0.4, 0.0),
    )
    assert result.status == PlanningStatus.NO_SOLUTION


def test_astar_start_in_obstacle_returns_specific_status() -> None:
    obstacles = [
        ObstacleSpec(name="box", position=(0.0, 0.0), half_extents=(0.2, 0.2)),
    ]
    cm = Costmap.from_obstacles(
        obstacles,
        bounds_xy=(-1.0, -1.0, 1.0, 1.0),
        resolution_m=0.05,
    )
    planner = _planner()
    result = planner.plan(
        costmap=cm,
        start_xy=(0.0, 0.0),
        goal_xy=(0.5, 0.0),
    )
    assert result.status == PlanningStatus.START_IN_OBSTACLE


def test_astar_goal_in_obstacle_returns_specific_status() -> None:
    obstacles = [
        ObstacleSpec(name="box", position=(0.5, 0.0), half_extents=(0.1, 0.1)),
    ]
    cm = Costmap.from_obstacles(
        obstacles,
        bounds_xy=(-1.0, -1.0, 1.0, 1.0),
        resolution_m=0.05,
    )
    planner = _planner()
    result = planner.plan(
        costmap=cm,
        start_xy=(-0.5, 0.0),
        goal_xy=(0.5, 0.0),
    )
    assert result.status == PlanningStatus.GOAL_IN_OBSTACLE


def test_astar_goal_out_of_bounds() -> None:
    cm = _empty_costmap(side_m=1.0)
    planner = _planner()
    result = planner.plan(
        costmap=cm,
        start_xy=(0.0, 0.0),
        goal_xy=(10.0, 10.0),
    )
    assert result.status == PlanningStatus.GOAL_OUT_OF_BOUNDS


def test_astar_diagonal_corner_squeeze_blocked() -> None:
    # Two boxes diagonally adjacent — the planner must NOT slip
    # through the closed corner between them. Without corner-cutting
    # prevention, A* on an 8-connected grid would happily diagonal
    # across the gap; the textbook fix forbids it.
    obstacles = [
        ObstacleSpec(name="ul", position=(-0.05, 0.05), half_extents=(0.04, 0.04)),
        ObstacleSpec(name="lr", position=(0.05, -0.05), half_extents=(0.04, 0.04)),
    ]
    cm = Costmap.from_obstacles(
        obstacles,
        bounds_xy=(-1.0, -1.0, 1.0, 1.0),
        resolution_m=0.02,
    )
    planner = _planner()
    result = planner.plan(
        costmap=cm,
        start_xy=(-0.2, -0.2),
        goal_xy=(0.2, 0.2),
    )
    assert result.status == PlanningStatus.SUCCESS
    # The straight diagonal would be √(0.4²+0.4²) = 0.566; routing
    # around either box adds at least one obstacle width.
    assert result.path_distance_m > 0.6, result.path_distance_m


def test_astar_simplification_reduces_waypoints_on_clear_grid() -> None:
    cm = _empty_costmap(side_m=4.0, resolution_m=0.1)
    planner = AStarPlanner(
        simplify_iterations=200,
        rng=np.random.default_rng(7),
    )
    # Run with simplification disabled to get a baseline.
    plain = AStarPlanner(simplify_iterations=0).plan(
        costmap=cm,
        start_xy=(-1.5, -1.0),
        goal_xy=(1.5, 1.0),
    )
    smoothed = planner.plan(
        costmap=cm,
        start_xy=(-1.5, -1.0),
        goal_xy=(1.5, 1.0),
    )
    assert plain.status == PlanningStatus.SUCCESS
    assert smoothed.status == PlanningStatus.SUCCESS
    # Simplification on an open grid should drop waypoints.
    assert len(smoothed.path) <= len(plain.path)


def test_octile_heuristic_admissible_on_grid_paths() -> None:
    """Heuristic ≤ A* grid-cost on a sample of synthetic grids.

    Admissibility is a property of A*'s 8-connected grid path, not of
    the post-simplified Euclidean path (which can be shorter than the
    heuristic). We disable simplification for this test so the
    measured path length is the grid-constrained cost the heuristic
    is supposed to bound.
    """
    rng = np.random.default_rng(0)
    cm = _empty_costmap(side_m=5.0, resolution_m=0.1)
    planner = AStarPlanner(simplify_iterations=0)
    for _ in range(8):
        sx = float(rng.uniform(-2.0, 2.0))
        sy = float(rng.uniform(-2.0, 2.0))
        gx = float(rng.uniform(-2.0, 2.0))
        gy = float(rng.uniform(-2.0, 2.0))
        result = planner.plan(
            costmap=cm,
            start_xy=(sx, sy),
            goal_xy=(gx, gy),
        )
        if result.status != PlanningStatus.SUCCESS:
            continue
        si, sj = cm.world_to_grid((sx, sy))
        gi, gj = cm.world_to_grid((gx, gy))
        # Octile heuristic is in cell units; convert to metres.
        h_cells = _octile_heuristic(si, sj, gi, gj)
        h_m = h_cells * cm.resolution_m
        # A* grid path distance, allowing slack for the start/goal
        # endpoints being anchored at the actual requested xy rather
        # than the cell centre (each anchor adds at most one cell of
        # extra distance).
        assert h_m <= result.path_distance_m + 2 * cm.resolution_m, (
            sx,
            sy,
            gx,
            gy,
            h_m,
            result.path_distance_m,
        )


def test_astar_trivial_same_start_and_goal_cell() -> None:
    cm = _empty_costmap()
    planner = _planner()
    result = planner.plan(
        costmap=cm,
        start_xy=(0.0, 0.0),
        goal_xy=(0.001, 0.001),
    )
    assert result.status == PlanningStatus.SUCCESS
    assert len(result.path) == 2


def test_astar_planner_metadata() -> None:
    p = _planner()
    assert p.name == "a_star"
    assert p.version == "0.1.0"


def test_astar_max_iterations_caps_search() -> None:
    cm = _empty_costmap(side_m=10.0, resolution_m=0.05)
    planner = _planner()
    result = planner.plan(
        costmap=cm,
        start_xy=(-4.0, -4.0),
        goal_xy=(4.0, 4.0),
        max_iterations=50,  # tiny — guarantees exhaustion
    )
    assert result.status == PlanningStatus.NO_SOLUTION
    assert result.iterations <= 51

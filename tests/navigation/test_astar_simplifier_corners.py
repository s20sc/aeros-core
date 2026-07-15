"""A* line-of-sight simplifier respects diagonal corner-cut rule.

The A* expansion in ``aeros.navigation.astar.AStarPlanner.plan`` blocks
diagonal moves whose two adjacent cardinal cells are not BOTH free —
without that gate the planner can squeeze through a one-cell pinch in
an L-shaped wall. The post-success simplifier (``_line_of_sight_clear``)
runs a Bresenham line check; pre- it accepted the diagonal as
long as **either** cardinal was free. So the simplifier reintroduced
corner-cuts the planner had explicitly forbidden, and the world-frame
path could pass through the closed corner of the obstacle in
non-axis-aligned scenes.

These tests build a synthetic costmap with a single L-shaped pinch
and assert ``_line_of_sight_clear`` rejects the diagonal step that
crosses the closed corner. They are the executable mirror of the bug
description and pin the both-cardinals-free predicate against future
regressions.
"""

from __future__ import annotations

import numpy as np
import pytest

from aeros.navigation.astar import AStarPlanner, _line_of_sight_clear
from aeros.navigation.costmap import CELL_FREE, CELL_LETHAL, Costmap


def _costmap_with_blocked_cells(
    blocked: list[tuple[int, int]],
    *,
    width: int = 5,
    height: int = 5,
    resolution_m: float = 0.1,
) -> Costmap:
    """Build a costmap from explicit blocked cell list.

    Going through ``Costmap.from_obstacles`` would inflate cells beyond
    what we want; constructing the grid array directly gives us exact
    cell-level control over the pinch geometry.
    """
    grid = np.full((height, width), int(CELL_FREE), dtype=np.int8)
    for i, j in blocked:
        grid[j, i] = int(CELL_LETHAL)
    return Costmap(
        grid=grid,
        resolution_m=resolution_m,
        origin_xy=(0.0, 0.0),
    )


def test_los_refuses_diagonal_through_closed_corner() -> None:
    """L-pinch: cells (1,0) and (0,1) are blocked, forming a closed
    corner at (0,0)→(1,1). The A* expansion refuses to step (0,0)→(1,1)
    because BOTH cardinals are blocked. The simplifier MUST refuse too.

    Pre- the simplifier accepted the diagonal because its check
    only required ONE cardinal to be free.
    """
    cm = _costmap_with_blocked_cells([(1, 0), (0, 1)])

    # Both cardinals blocked → the diagonal is unambiguously a corner cut.
    assert _line_of_sight_clear(cm, (0, 0), (1, 1), int(CELL_LETHAL)) is False


def test_los_refuses_diagonal_when_only_one_cardinal_blocked() -> None:
    """Only cell (1,0) blocked, (0,1) free. The A* expansion refuses
    the (0,0)→(1,1) diagonal because BOTH cardinals must be free; the
    simplifier MUST also refuse, otherwise it reintroduces a corner-cut
    the planner explicitly forbade.

    Pre- the simplifier accepted this diagonal — the bug.
    """
    cm = _costmap_with_blocked_cells([(1, 0)])

    assert _line_of_sight_clear(cm, (0, 0), (1, 1), int(CELL_LETHAL)) is False


def test_los_accepts_diagonal_when_both_cardinals_free() -> None:
    """Sanity: the both-cardinals-free predicate must still admit
    legitimate diagonal moves. This guards against a future fix that
    over-tightens the predicate to refuse all diagonals."""
    cm = _costmap_with_blocked_cells([])

    assert _line_of_sight_clear(cm, (0, 0), (1, 1), int(CELL_LETHAL)) is True
    assert _line_of_sight_clear(cm, (0, 0), (3, 3), int(CELL_LETHAL)) is True


def test_planner_simplified_path_does_not_corner_cut() -> None:
    """End-to-end: an L-shaped pinch causes the planner to take the
    long way around; the simplifier must NOT re-collapse it into a
    diagonal that cuts the closed corner.

    The geometry: a 9×9 grid with two walls forming an L at the
    centre. The diagonal across the pinch is forbidden by both A* and
    (post-) the simplifier, so the simplified path's grid
    waypoints must NOT include the corner-cut diagonal.
    """
    # Walls forming a closed inside-corner at (4, 4):
    #   * Vertical wall at i=4, j in {3, 4} blocks the y-direction step.
    #   * Horizontal wall at j=4, i in {3, 4} blocks the x-direction step.
    blocked = [(4, 3), (4, 4), (3, 4)]
    cm = _costmap_with_blocked_cells(blocked, width=9, height=9)

    planner = AStarPlanner(rng=np.random.default_rng(0), simplify_iterations=200)
    result = planner.plan(
        costmap=cm,
        start_xy=cm.grid_to_world((1, 1)),
        goal_xy=cm.grid_to_world((7, 7)),
    )

    assert result.path, "expected a valid path around the pinch"

    # The simplified path's straight-line LoS check between consecutive
    # waypoints must not cross the closed corner. We replay the LoS
    # check between every consecutive pair of waypoints to confirm none
    # of them slip through.
    for prev, nxt in zip(result.path[:-1], result.path[1:], strict=False):
        a = cm.world_to_grid(prev)
        b = cm.world_to_grid(nxt)
        assert _line_of_sight_clear(cm, a, b, int(CELL_LETHAL)), (
            f"simplified path segment {prev}→{nxt} (grid {a}→{b}) crosses a "
            f"closed corner — the simplifier reintroduced an A*-forbidden "
            f"shortcut."
        )


def test_los_refuses_long_diagonal_with_pinch_in_middle() -> None:
    """A longer diagonal (0,0)→(4,4) that has a pinch at (2,2) must be
    refused — the Bresenham step lands on a diagonal transition between
    (1,1) and (2,2) where both adjacent cardinals at the (1,1)→(2,2)
    step are blocked."""
    # Pinch at (2,2): cells (2,1) and (1,2) blocked, (2,2) itself free.
    cm = _costmap_with_blocked_cells([(2, 1), (1, 2)], width=5, height=5)

    assert _line_of_sight_clear(cm, (0, 0), (4, 4), int(CELL_LETHAL)) is False

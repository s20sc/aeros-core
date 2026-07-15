"""A* path planner for navigation.move_to ECM v2.

8-connected grid A* over a :class:`Costmap`. The algorithm is a
textbook routine (Hart, Nilsson & Raphael 1968; octile heuristic from
van Eck & Wezel 2010); the implementation is fresh. NOTICE attributes
the structural inspiration from
``dimos/navigation/replanning_a_star/min_cost_astar.py``; no source
code is copied verbatim.

Diagonal moves cost √2 and are blocked through corners (both adjacent
cardinal cells must be free) — a textbook fix omitted by dimos's
implementation that we keep here so the planner does not squeeze
through closed obstacle corners.

The planner is collision-checker-free: it consumes a :class:`Costmap`
directly, traversing cells with cost ``< cost_threshold``. The
cell-cost-aware path total breaks ties between equal-length paths in
favour of corridors that stay further from inflated obstacles.
"""

from __future__ import annotations

import heapq
import logging
import math
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import TYPE_CHECKING

import numpy as np

from aeros.navigation.costmap import CELL_LETHAL, Costmap

if TYPE_CHECKING:
    pass

logger = logging.getLogger(__name__)


# 8-connected neighbour offsets (dx, dy) and movement costs.
_STRAIGHT = 1.0
_DIAG = math.sqrt(2.0)
_NEIGHBOUR_OFFSETS: tuple[tuple[int, int], ...] = (
    (1, 0),
    (-1, 0),
    (0, 1),
    (0, -1),
    (1, 1),
    (1, -1),
    (-1, 1),
    (-1, -1),
)
_NEIGHBOUR_COSTS: tuple[float, ...] = (
    _STRAIGHT,
    _STRAIGHT,
    _STRAIGHT,
    _STRAIGHT,
    _DIAG,
    _DIAG,
    _DIAG,
    _DIAG,
)


class PlanningStatus(str, Enum):
    """Outcome of a single :meth:`AStarPlanner.plan` call.

    Mapping to :attr:`aeros.navigation.NavigationFallback.KNOWN_REASONS`
    is intentionally tight — each non-``SUCCESS`` status maps to one
    stable fallback reason string, so the audit chain groups events by
    status without inspecting free-form messages.
    """

    SUCCESS = "success"
    TIMEOUT = "timeout"
    NO_SOLUTION = "no_solution"
    START_IN_OBSTACLE = "start_in_obstacle"
    GOAL_IN_OBSTACLE = "goal_in_obstacle"
    GOAL_OUT_OF_BOUNDS = "goal_out_of_bounds"
    INVALID_INPUT = "invalid_input"


@dataclass(frozen=True)
class PlanningResult:
    """Outcome bundle the v2 ECM hands back to callers.

    Successful results carry ``path`` (world-frame ``(x, y)`` waypoints,
    length ≥ 2 with start at index 0 and goal at -1), ``planning_time_s``,
    ``iterations`` (cells popped from the open set), and the cumulative
    ``path_distance_m``. Failure results carry an empty ``path`` and a
    status describing the specific failure mode.
    """

    status: PlanningStatus
    path: list[tuple[float, float]] = field(default_factory=list)
    planning_time_s: float = 0.0
    iterations: int = 0
    path_distance_m: float = 0.0
    message: str = ""


def _octile_heuristic(ax: int, ay: int, bx: int, by: int) -> float:
    """Octile distance — admissible for an 8-connected grid with √2 diagonals.

    ``h(a, b) = (dx + dy) + (sqrt(2) - 2) * min(dx, dy)``. Equivalent to
    ``max(dx, dy) + (sqrt(2) - 1) * min(dx, dy)`` with both forms making
    the linear-vs-diagonal cost decomposition explicit.
    """
    dx = abs(bx - ax)
    dy = abs(by - ay)
    return (dx + dy) + (_DIAG - 2.0 * _STRAIGHT) * min(dx, dy)


class AStarPlanner:
    """8-connected grid A* over a :class:`Costmap`.

    Parameters:
      cost_threshold: cells with value ``>= cost_threshold`` are
        impassable. Default 100 (lethal).
      simplify_iterations: post-success line-of-sight shortcutting
        rounds. 0 disables. Each round picks two random waypoints
        and replaces the intermediate path with a straight line if
        every cell on the line is traversable.
      rng: ``numpy.random.Generator``; defaults to a freshly-seeded
        instance. Tests pin the seed for determinism.
    """

    def __init__(
        self,
        *,
        cost_threshold: int = int(CELL_LETHAL),
        simplify_iterations: int = 50,
        rng: np.random.Generator | None = None,
    ) -> None:
        self._cost_threshold = int(cost_threshold)
        self._simplify_iterations = int(simplify_iterations)
        self._rng = rng or np.random.default_rng()

    @property
    def name(self) -> str:
        return "a_star"

    @property
    def version(self) -> str:
        return "0.1.0"

    def plan(
        self,
        *,
        costmap: Costmap,
        start_xy: tuple[float, float],
        goal_xy: tuple[float, float],
        timeout_s: float = 1.0,
        max_iterations: int = 20000,
    ) -> PlanningResult:
        """Plan a collision-free world-frame path from ``start_xy`` to ``goal_xy``.

        Both endpoints are world-frame ``(x, y)`` tuples in metres. The
        returned path's first waypoint is exactly ``start_xy``; the last
        is exactly ``goal_xy``; intermediate waypoints are at cell
        centres of the planned grid path. ``timeout_s`` and
        ``max_iterations`` are independent budgets — the planner
        returns ``TIMEOUT`` when wall-clock exceeds the former,
        ``NO_SOLUTION`` when iteration count exceeds the latter without
        finding the goal.
        """
        t0 = time.monotonic()

        start_ij = costmap.world_to_grid(start_xy)
        goal_ij = costmap.world_to_grid(goal_xy)

        if not costmap.in_bounds(goal_ij):
            return PlanningResult(
                status=PlanningStatus.GOAL_OUT_OF_BOUNDS,
                planning_time_s=time.monotonic() - t0,
                message=f"goal {goal_xy} -> grid {goal_ij} outside costmap bounds",
            )

        # The start may legally be slightly outside the grid (e.g. the
        # robot is at the workshop edge); we clamp into bounds and check
        # the clamped cell. If the start is far outside it's effectively
        # GOAL_OUT_OF_BOUNDS for the *start* — but since A* needs a
        # valid start cell, treat as INVALID_INPUT.
        if not costmap.in_bounds(start_ij):
            return PlanningResult(
                status=PlanningStatus.INVALID_INPUT,
                planning_time_s=time.monotonic() - t0,
                message=f"start {start_xy} -> grid {start_ij} outside costmap bounds",
            )

        if costmap.cell_value(start_ij) >= self._cost_threshold:
            return PlanningResult(
                status=PlanningStatus.START_IN_OBSTACLE,
                planning_time_s=time.monotonic() - t0,
                message=f"start cell {start_ij} value={costmap.cell_value(start_ij)} >= threshold",
            )

        if costmap.cell_value(goal_ij) >= self._cost_threshold:
            return PlanningResult(
                status=PlanningStatus.GOAL_IN_OBSTACLE,
                planning_time_s=time.monotonic() - t0,
                message=f"goal cell {goal_ij} value={costmap.cell_value(goal_ij)} >= threshold",
            )

        # Trivial: start cell == goal cell.
        if start_ij == goal_ij:
            return PlanningResult(
                status=PlanningStatus.SUCCESS,
                path=[start_xy, goal_xy],
                planning_time_s=time.monotonic() - t0,
                iterations=0,
                path_distance_m=_segment_distance(start_xy, goal_xy),
                message="start cell == goal cell",
            )

        # Standard A*. Open set is a min-heap of (f, h, node). Tie on f
        # breaks by remaining-distance heuristic so smoother paths win.
        open_heap: list[tuple[float, float, tuple[int, int]]] = []
        h0 = _octile_heuristic(start_ij[0], start_ij[1], goal_ij[0], goal_ij[1])
        heapq.heappush(open_heap, (h0, h0, start_ij))

        g_score: dict[tuple[int, int], float] = {start_ij: 0.0}
        parent: dict[tuple[int, int], tuple[int, int]] = {}
        closed: set[tuple[int, int]] = set()

        iterations = 0
        while open_heap:
            iterations += 1
            if iterations > max_iterations:
                return PlanningResult(
                    status=PlanningStatus.NO_SOLUTION,
                    planning_time_s=time.monotonic() - t0,
                    iterations=iterations,
                    message=f"max_iterations={max_iterations} exhausted",
                )
            if time.monotonic() - t0 > timeout_s:
                return PlanningResult(
                    status=PlanningStatus.TIMEOUT,
                    planning_time_s=time.monotonic() - t0,
                    iterations=iterations,
                    message=f"timeout after {iterations} iterations",
                )

            _, _, current = heapq.heappop(open_heap)
            if current in closed:
                continue
            if current == goal_ij:
                path_grid = _reconstruct(parent, current, start_ij)
                if self._simplify_iterations > 0:
                    path_grid = self._simplify(costmap, path_grid)
                path_world = _path_world(costmap, path_grid, start_xy, goal_xy)
                return PlanningResult(
                    status=PlanningStatus.SUCCESS,
                    path=path_world,
                    planning_time_s=time.monotonic() - t0,
                    iterations=iterations,
                    path_distance_m=_path_distance(path_world),
                    message="path found",
                )
            closed.add(current)

            cx, cy = current
            for k, (dx, dy) in enumerate(_NEIGHBOUR_OFFSETS):
                nx, ny = cx + dx, cy + dy
                neighbour = (nx, ny)
                if neighbour in closed:
                    continue
                if not costmap.in_bounds(neighbour):
                    continue
                neighbour_cost = costmap.cell_value(neighbour)
                if neighbour_cost >= self._cost_threshold:
                    continue
                # Diagonal corner-cutting prevention: both adjacent
                # cardinal cells must be traversable. Without this
                # the planner can squeeze through closed corners.
                if dx != 0 and dy != 0:
                    if costmap.cell_value((cx + dx, cy)) >= self._cost_threshold:
                        continue
                    if costmap.cell_value((cx, cy + dy)) >= self._cost_threshold:
                        continue

                # Cell cost added on entry encourages corridors away
                # from inflated obstacle rings. Movement cost is the
                # straight/diagonal step length.
                step_cost = _NEIGHBOUR_COSTS[k] + float(neighbour_cost) / 100.0
                tentative_g = g_score[current] + step_cost
                if tentative_g >= g_score.get(neighbour, math.inf):
                    continue

                parent[neighbour] = current
                g_score[neighbour] = tentative_g
                h = _octile_heuristic(nx, ny, goal_ij[0], goal_ij[1])
                heapq.heappush(open_heap, (tentative_g + h, h, neighbour))

        return PlanningResult(
            status=PlanningStatus.NO_SOLUTION,
            planning_time_s=time.monotonic() - t0,
            iterations=iterations,
            message="open set exhausted without reaching goal",
        )

    # ----- internals ----- #

    def _simplify(
        self,
        costmap: Costmap,
        path: list[tuple[int, int]],
    ) -> list[tuple[int, int]]:
        """Random line-of-sight shortcutting.

        Picks two random waypoint indices and replaces the intermediate
        path with a straight grid line if every cell on the line is
        traversable. Reduces zigzag artefacts of A* on a regular grid
        without changing the path's homotopy class.
        """
        if len(path) <= 2:
            return path
        for _ in range(self._simplify_iterations):
            if len(path) <= 2:
                break
            i = int(self._rng.integers(0, len(path) - 1))
            j = int(self._rng.integers(i + 1, len(path)))
            if j - i <= 1:
                continue
            if _line_of_sight_clear(
                costmap,
                path[i],
                path[j],
                self._cost_threshold,
            ):
                path = path[: i + 1] + path[j:]
        return path


# ----- helpers ----- #


def _segment_distance(a: tuple[float, float], b: tuple[float, float]) -> float:
    return math.hypot(b[0] - a[0], b[1] - a[1])


def _path_distance(path: list[tuple[float, float]]) -> float:
    total = 0.0
    for k in range(1, len(path)):
        total += _segment_distance(path[k - 1], path[k])
    return total


def _reconstruct(
    parent: dict[tuple[int, int], tuple[int, int]],
    end: tuple[int, int],
    start: tuple[int, int],
) -> list[tuple[int, int]]:
    out = [end]
    cur = end
    while cur in parent:
        cur = parent[cur]
        out.append(cur)
    out.reverse()
    if out[0] != start:
        out.insert(0, start)
    return out


def _path_world(
    costmap: Costmap,
    path_grid: list[tuple[int, int]],
    start_xy: tuple[float, float],
    goal_xy: tuple[float, float],
) -> list[tuple[float, float]]:
    """Convert a grid path to a world-frame path, anchoring endpoints.

    The first waypoint is the requested start (so the robot doesn't
    teleport to the start cell centre); the last is the requested goal
    (so the robot lands at the requested xy, not just inside the goal
    cell). Intermediate waypoints are grid-cell centres.
    """
    world: list[tuple[float, float]] = [start_xy]
    # Drop the first/last grid points if they're the start/goal cells —
    # we replace them with the exact requested xy.
    interior = path_grid[1:-1] if len(path_grid) >= 2 else []
    for ij in interior:
        world.append(costmap.grid_to_world(ij))
    world.append(goal_xy)
    # Deduplicate consecutive identical points (rare but happens at
    # cell-edge starts).
    deduped: list[tuple[float, float]] = [world[0]]
    for pt in world[1:]:
        if pt != deduped[-1]:
            deduped.append(pt)
    if len(deduped) < 2:
        deduped = [start_xy, goal_xy]
    return deduped


def _line_of_sight_clear(
    costmap: Costmap,
    a: tuple[int, int],
    b: tuple[int, int],
    cost_threshold: int,
) -> bool:
    """Bresenham line: every cell on the integer line from a to b traversable.

    Mirrors the A* main-loop corner-cut prevention exactly: when a step
    transitions diagonally (both x and y change), **both** adjacent
    cardinal cells must be traversable, otherwise the "line" would
    slip through a closed corner that A* itself would refuse. An
    earlier check accepted the diagonal when *either* cardinal was
    free, which let the post-success simplifier reintroduce shortcuts
    the planner explicitly forbade — a path-safety bug in non-axis-
    aligned scenes.
    """
    x0, y0 = a
    x1, y1 = b
    dx = abs(x1 - x0)
    dy = -abs(y1 - y0)
    sx = 1 if x0 < x1 else -1
    sy = 1 if y0 < y1 else -1
    err = dx + dy
    x, y = x0, y0
    while True:
        if costmap.cell_value((x, y)) >= cost_threshold:
            return False
        if x == x1 and y == y1:
            return True
        e2 = 2 * err
        step_x = e2 >= dy
        step_y = e2 <= dx
        if step_x and step_y:
            # Diagonal step — both adjacent cardinals must be traversable
            # (matches the A* expansion's both-cardinals-free predicate).
            if (
                costmap.cell_value((x + sx, y)) >= cost_threshold
                or costmap.cell_value((x, y + sy)) >= cost_threshold
            ):
                return False
        if step_x:
            err += dy
            x += sx
        if step_y:
            err += dx
            y += sy

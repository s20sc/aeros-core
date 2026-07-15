"""2-D occupancy costmap for navigation.move_to ECM v2.

A :class:`Costmap` is a dense int8 numpy array with a world-frame
origin + resolution. Cells carry traversal costs:

  * ``CELL_FREE`` (0) — fully traversable
  * ``CELL_LETHAL`` (100) — blocked
  * intermediate values 1..99 reserved for inflation gradient (a
    future v3 will use them; v1 of the planner treats anything
    ``< CELL_LETHAL`` as free for grid traversal but the cost is
    summed into the path total so smoother corridors win ties).

Two builders ship today:

  * :meth:`Costmap.from_obstacles` — a list of axis-aligned bounding
    boxes in world frame, optionally inflated by ``inflation_radius_m``.
  * :meth:`Costmap.from_mujoco` — read non-floor geoms from a
    ``MuJoCoRuntime`` handle (the live-sim backend) and wrap each in
    its world-frame AABB.

Both builders return a :class:`Costmap` ready for
:meth:`AStarPlanner.plan`. The dimos influence is in the choice of
data layout (`grid[y, x]` int8, world↔grid affine) and lethal-cell
threshold; the implementation is fresh.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from aeros.navigation.obstacles import ObstacleSpec

if TYPE_CHECKING:
    from collections.abc import Iterable

    from numpy.typing import NDArray


CELL_FREE = np.int8(0)
CELL_LETHAL = np.int8(100)
# Intermediate inflation cost — used to discourage A* from skimming
# obstacle edges without outright blocking the cell. The ring of
# inflation cells around each lethal cell carries this cost; A* sums
# it into the path total, so equal-length corridors at different
# distances from obstacles tie-break toward the safer one.
CELL_INFLATED = np.int8(50)


@dataclass(frozen=True)
class Costmap:
    """Dense 2-D occupancy grid in world-frame coordinates.

    The grid axis order is ``grid[y, x]`` (row-major), matching numpy
    convention. ``world_to_grid`` and ``grid_to_world`` use the
    convention that grid cell ``(0, 0)`` corresponds to world point
    ``origin_xy``; world point at ``(origin_xy + (i+0.5, j+0.5) * res)``
    sits at the centre of cell ``(j, i)``.

    Parameters:
      grid: int8 array of shape ``(height, width)``; cell values per
        the module-level constants.
      resolution_m: metres per cell.
      origin_xy: world-frame ``(x, y)`` of the grid's bottom-left
        cell corner.
    """

    grid: NDArray[np.int8]
    resolution_m: float
    origin_xy: tuple[float, float]

    @property
    def width(self) -> int:
        return int(self.grid.shape[1])

    @property
    def height(self) -> int:
        return int(self.grid.shape[0])

    @property
    def shape(self) -> tuple[int, int]:
        return (self.height, self.width)

    def world_to_grid(self, xy: tuple[float, float]) -> tuple[int, int]:
        """Convert world-frame ``(x, y)`` to grid cell ``(i, j)``.

        ``i`` is the column index (x axis), ``j`` is the row index (y
        axis). Returns the cell that *contains* the point — i.e. the
        floor of the per-axis offset. Cells outside the grid are
        returned unclamped; callers check with :meth:`in_bounds`.
        """
        x, y = float(xy[0]), float(xy[1])
        ox, oy = self.origin_xy
        i = int(np.floor((x - ox) / self.resolution_m))
        j = int(np.floor((y - oy) / self.resolution_m))
        return i, j

    def grid_to_world(self, ij: tuple[int, int]) -> tuple[float, float]:
        """Convert grid cell ``(i, j)`` to its world-frame centre xy."""
        i, j = int(ij[0]), int(ij[1])
        ox, oy = self.origin_xy
        x = ox + (i + 0.5) * self.resolution_m
        y = oy + (j + 0.5) * self.resolution_m
        return x, y

    def in_bounds(self, ij: tuple[int, int]) -> bool:
        i, j = int(ij[0]), int(ij[1])
        return 0 <= i < self.width and 0 <= j < self.height

    def cell_value(self, ij: tuple[int, int]) -> int:
        """Cell value at ``(i, j)``, or ``CELL_LETHAL`` for out-of-bounds.

        The out-of-bounds default is intentional: A* checks costs as
        ``< cost_threshold``; out-of-bounds cells must never be
        traversable.
        """
        if not self.in_bounds(ij):
            return int(CELL_LETHAL)
        i, j = int(ij[0]), int(ij[1])
        return int(self.grid[j, i])

    def is_traversable(self, ij: tuple[int, int], cost_threshold: int = int(CELL_LETHAL)) -> bool:
        return self.cell_value(ij) < cost_threshold

    @staticmethod
    def from_obstacles(
        obstacles: Iterable[ObstacleSpec],
        *,
        bounds_xy: tuple[float, float, float, float] = (-5.0, -5.0, 5.0, 5.0),
        resolution_m: float = 0.05,
        inflation_radius_m: float = 0.0,
    ) -> Costmap:
        """Build a costmap by rasterising AABB obstacles into a dense grid.

        Parameters:
          obstacles: iterable of :class:`ObstacleSpec` in world frame.
            Each AABB's footprint becomes :data:`CELL_LETHAL`. Z is
            ignored (planar costmap).
          bounds_xy: world-frame ``(min_x, min_y, max_x, max_y)`` of
            the costmap extent. Cells outside this box are not in the
            grid; A* treats them as lethal via :meth:`cell_value`.
          resolution_m: metres per cell.
          inflation_radius_m: optional radius (metres) to inflate each
            obstacle by; cells within the radius (but not the AABB
            itself) get :data:`CELL_INFLATED` rather than
            :data:`CELL_LETHAL`. ``0.0`` disables inflation.

        Returns:
          :class:`Costmap` ready for the planner.
        """
        min_x, min_y, max_x, max_y = bounds_xy
        if min_x >= max_x or min_y >= max_y:
            raise ValueError(
                f"bounds_xy must have min < max in both axes; got {bounds_xy}",
            )
        if resolution_m <= 0.0:
            raise ValueError(f"resolution_m must be positive; got {resolution_m}")

        width = int(np.ceil((max_x - min_x) / resolution_m))
        height = int(np.ceil((max_y - min_y) / resolution_m))
        grid = np.zeros((height, width), dtype=np.int8)
        origin = (float(min_x), float(min_y))

        inflate_cells = int(np.ceil(inflation_radius_m / resolution_m))

        for obs in obstacles:
            cx, cy = obs.position
            hx, hy = obs.half_extents
            # AABB extents in world frame, then converted to grid bounds
            # with an extra ring of inflate_cells on each side. Clip to
            # the grid; obstacles partially outside the grid still mark
            # the in-grid portion lethal.
            i_lo = int(np.floor((cx - hx - inflation_radius_m - min_x) / resolution_m))
            i_hi = int(np.ceil((cx + hx + inflation_radius_m - min_x) / resolution_m))
            j_lo = int(np.floor((cy - hy - inflation_radius_m - min_y) / resolution_m))
            j_hi = int(np.ceil((cy + hy + inflation_radius_m - min_y) / resolution_m))
            i_lo = max(0, i_lo)
            j_lo = max(0, j_lo)
            i_hi = min(width, i_hi)
            j_hi = min(height, j_hi)
            if i_lo >= i_hi or j_lo >= j_hi:
                continue

            # Lethal core is the obstacle's actual AABB; inflation ring
            # is the difference between the inflated and core extents.
            core_i_lo = max(
                0,
                int(np.floor((cx - hx - min_x) / resolution_m)),
            )
            core_i_hi = min(
                width,
                int(np.ceil((cx + hx - min_x) / resolution_m)),
            )
            core_j_lo = max(
                0,
                int(np.floor((cy - hy - min_y) / resolution_m)),
            )
            core_j_hi = min(
                height,
                int(np.ceil((cy + hy - min_y) / resolution_m)),
            )

            if inflate_cells > 0:
                grid[j_lo:j_hi, i_lo:i_hi] = np.maximum(
                    grid[j_lo:j_hi, i_lo:i_hi],
                    CELL_INFLATED,
                )
            if core_i_lo < core_i_hi and core_j_lo < core_j_hi:
                grid[core_j_lo:core_j_hi, core_i_lo:core_i_hi] = CELL_LETHAL

        return Costmap(grid=grid, resolution_m=float(resolution_m), origin_xy=origin)

    @staticmethod
    def from_mujoco(
        rt: object,
        *,
        bounds_xy: tuple[float, float, float, float] = (-5.0, -5.0, 5.0, 5.0),
        resolution_m: float = 0.05,
        inflation_radius_m: float = 0.0,
    ) -> Costmap:
        """Build a costmap from a live ``MuJoCoRuntime`` handle.

        Enumerates non-floor (non-plane) geoms with non-zero contype,
        wraps each in its world-frame AABB, and rasterises into a
        :class:`Costmap`. The actual MuJoCo enumeration lives in
        :mod:`aeros.navigation.mujoco_source` so this module stays
        free of MuJoCo at import time (the [sim] extra is heavy).
        """
        from aeros.navigation.mujoco_source import obstacles_from_mujoco

        obstacles = obstacles_from_mujoco(rt)
        return Costmap.from_obstacles(
            obstacles,
            bounds_xy=bounds_xy,
            resolution_m=resolution_m,
            inflation_radius_m=inflation_radius_m,
        )

"""Costmap unit tests for  (navigation.move_to ECM v2).

Pure dataclass + numpy; no MuJoCo / sim dependencies. The costmap
contract is tight enough that these tests are short — round-trip
coordinate conversion, AABB rasterisation, inflation gradient.
"""

from __future__ import annotations

import numpy as np
import pytest

from aeros.navigation import ObstacleSpec
from aeros.navigation.costmap import CELL_FREE, CELL_INFLATED, CELL_LETHAL, Costmap


def test_world_to_grid_round_trip_at_cell_centre() -> None:
    cm = Costmap.from_obstacles(
        [],
        bounds_xy=(-1.0, -1.0, 1.0, 1.0),
        resolution_m=0.1,
    )
    # Cell (5, 5) centre is at (-1.0 + 5.5*0.1, -1.0 + 5.5*0.1) = (-0.45, -0.45).
    centre = cm.grid_to_world((5, 5))
    assert centre == pytest.approx((-0.45, -0.45))
    assert cm.world_to_grid(centre) == (5, 5)


def test_world_to_grid_clamps_to_floor() -> None:
    cm = Costmap.from_obstacles(
        [],
        bounds_xy=(-1.0, -1.0, 1.0, 1.0),
        resolution_m=0.1,
    )
    # Inside cell (5, 5) — anything strictly inside (-0.5, -0.4).
    assert cm.world_to_grid((-0.5, -0.5)) == (5, 5)
    assert cm.world_to_grid((-0.45, -0.45)) == (5, 5)
    # Comfortably inside cell (6, 6) (avoid float-imprecision edge cases
    # right on cell boundaries).
    assert cm.world_to_grid((-0.39, -0.39)) == (6, 6)


def test_in_bounds_excludes_outside_grid() -> None:
    cm = Costmap.from_obstacles(
        [],
        bounds_xy=(0.0, 0.0, 1.0, 1.0),
        resolution_m=0.1,
    )
    assert cm.in_bounds((0, 0)) is True
    assert cm.in_bounds((9, 9)) is True
    assert cm.in_bounds((10, 10)) is False
    assert cm.in_bounds((-1, 0)) is False


def test_cell_value_out_of_bounds_returns_lethal() -> None:
    cm = Costmap.from_obstacles(
        [],
        bounds_xy=(0.0, 0.0, 1.0, 1.0),
        resolution_m=0.1,
    )
    assert cm.cell_value((100, 100)) == int(CELL_LETHAL)


def test_from_obstacles_marks_aabb_lethal() -> None:
    obstacles = [
        ObstacleSpec(name="box", position=(0.0, 0.0), half_extents=(0.1, 0.1)),
    ]
    cm = Costmap.from_obstacles(
        obstacles,
        bounds_xy=(-1.0, -1.0, 1.0, 1.0),
        resolution_m=0.1,
    )
    # Cells inside the AABB ([-0.1, 0.1]^2) — grid indices (9..10, 9..10).
    assert cm.cell_value((9, 9)) == int(CELL_LETHAL)
    assert cm.cell_value((10, 10)) == int(CELL_LETHAL)
    # Cells outside the AABB.
    assert cm.cell_value((5, 5)) == int(CELL_FREE)
    assert cm.cell_value((15, 15)) == int(CELL_FREE)


def test_from_obstacles_inflation_grows_footprint_with_inflated_value() -> None:
    obstacles = [
        ObstacleSpec(name="box", position=(0.0, 0.0), half_extents=(0.05, 0.05)),
    ]
    cm = Costmap.from_obstacles(
        obstacles,
        bounds_xy=(-1.0, -1.0, 1.0, 1.0),
        resolution_m=0.05,
        inflation_radius_m=0.2,
    )
    # Lethal core stays at cells around (20, 20).
    assert cm.cell_value((20, 20)) == int(CELL_LETHAL)
    # Inflation ring (4 cells out at 5 cm/cell = 0.2 m radius) carries
    # the inflated cost rather than lethal.
    assert cm.cell_value((24, 20)) == int(CELL_INFLATED)
    # Far outside the inflation ring stays free.
    assert cm.cell_value((30, 20)) == int(CELL_FREE)


def test_empty_obstacle_list_yields_all_free_grid() -> None:
    cm = Costmap.from_obstacles(
        [],
        bounds_xy=(-1.0, -1.0, 1.0, 1.0),
        resolution_m=0.1,
    )
    assert int((cm.grid != int(CELL_FREE)).sum()) == 0
    assert cm.shape == (20, 20)


def test_invalid_bounds_rejected() -> None:
    with pytest.raises(ValueError, match="min < max"):
        Costmap.from_obstacles([], bounds_xy=(1.0, 0.0, 0.0, 1.0), resolution_m=0.1)


def test_invalid_resolution_rejected() -> None:
    with pytest.raises(ValueError, match="resolution_m must be positive"):
        Costmap.from_obstacles([], bounds_xy=(0.0, 0.0, 1.0, 1.0), resolution_m=0.0)


def test_obstacle_partially_outside_grid_marks_in_grid_portion() -> None:
    obstacles = [
        # Centre at the corner; half of the AABB is off-grid.
        ObstacleSpec(name="corner", position=(0.0, 0.0), half_extents=(0.2, 0.2)),
    ]
    cm = Costmap.from_obstacles(
        obstacles,
        bounds_xy=(0.0, 0.0, 1.0, 1.0),
        resolution_m=0.1,
    )
    # Cells (0..2, 0..2) are inside the in-grid portion of the AABB.
    assert cm.cell_value((0, 0)) == int(CELL_LETHAL)
    assert cm.cell_value((1, 1)) == int(CELL_LETHAL)


def test_obstacle_spec_rejects_nonpositive_half_extents() -> None:
    with pytest.raises(ValueError, match="half_extents must all be > 0"):
        ObstacleSpec(name="bad", position=(0.0, 0.0), half_extents=(0.0, 0.1))
    with pytest.raises(ValueError, match="half_extents must all be > 0"):
        ObstacleSpec(name="bad", position=(0.0, 0.0), half_extents=(0.1, -0.1))

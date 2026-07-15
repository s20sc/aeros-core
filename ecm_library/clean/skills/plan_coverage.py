"""Skill: plan_coverage — generate boustrophedon coverage path over grid cells."""

from __future__ import annotations

import asyncio
import logging

logger = logging.getLogger(__name__)


async def execute(robot, context: dict) -> dict:
    """Plan a boustrophedon (lawnmower) coverage path over grid cells.

    Orders cells in alternating row directions to minimize travel distance.
    Returns ordered waypoint list for execute_clean to follow.
    """
    grid_cells: list[dict] = context.get("grid_cells", [])
    context.get("cols", 1)  # cols available for callers; not used in boustrophedon logic

    if not grid_cells:
        logger.error("plan_coverage: no grid_cells in context")
        return {"status": "failed", "reason": "no_grid_cells"}

    logger.info("plan_coverage: planning boustrophedon path over %d cells", len(grid_cells))

    await asyncio.sleep(0.01)  # simulate path planning

    # Group cells by row, then alternate direction for boustrophedon pattern
    rows_map: dict[int, list[dict]] = {}
    for cell in grid_cells:
        row = cell.get("row", 0)
        rows_map.setdefault(row, []).append(cell)

    ordered_cells: list[dict] = []
    for row_idx in sorted(rows_map.keys()):
        row_cells = sorted(rows_map[row_idx], key=lambda c: c.get("col", 0))
        # Reverse every other row for boustrophedon
        if row_idx % 2 == 1:
            row_cells = list(reversed(row_cells))
        ordered_cells.extend(row_cells)

    waypoints = [
        {"x": cell["center_x"], "y": cell["center_y"], "cell_id": cell["id"]}
        for cell in ordered_cells
    ]

    logger.info("plan_coverage: %d waypoints planned", len(waypoints))
    return {
        "status": "success",
        "waypoints": waypoints,
        "waypoint_count": len(waypoints),
        "path_type": "boustrophedon",
    }

"""Skill: segment_area — divide cleaning area into uniform grid cells."""

from __future__ import annotations

import asyncio
import logging
import math

logger = logging.getLogger(__name__)

_DEFAULT_CELL_SIZE_M = 0.30  # 30 cm grid cells


async def execute(robot, context: dict) -> dict:
    """Divide the target area into a grid of cleaning cells.

    Takes area bounds (min_x, min_y, max_x, max_y) and cell size,
    returns a list of cell center coordinates.
    """
    area_bounds: dict = context.get("area_bounds", {"min_x": 0.0, "min_y": 0.0, "max_x": 3.0, "max_y": 2.0})
    cell_size_m: float = context.get("cell_size_m", _DEFAULT_CELL_SIZE_M)

    min_x = area_bounds.get("min_x", 0.0)
    min_y = area_bounds.get("min_y", 0.0)
    max_x = area_bounds.get("max_x", 3.0)
    max_y = area_bounds.get("max_y", 2.0)

    logger.info("segment_area: bounds=(%.1f,%.1f)→(%.1f,%.1f) cell_size=%.2fm",
                min_x, min_y, max_x, max_y, cell_size_m)

    await asyncio.sleep(0.01)  # simulate grid computation

    cols = max(1, math.ceil((max_x - min_x) / cell_size_m))
    rows = max(1, math.ceil((max_y - min_y) / cell_size_m))

    cells: list[dict] = []
    for row in range(rows):
        for col in range(cols):
            cx = min_x + (col + 0.5) * cell_size_m
            cy = min_y + (row + 0.5) * cell_size_m
            cells.append({
                "id": row * cols + col,
                "row": row,
                "col": col,
                "center_x": round(cx, 4),
                "center_y": round(cy, 4),
                "cleaned": False,
            })

    logger.info("segment_area: %d cells (%d rows x %d cols)", len(cells), rows, cols)
    return {
        "status": "success",
        "grid_cells": cells,
        "total_cells": len(cells),
        "rows": rows,
        "cols": cols,
        "cell_size_m": cell_size_m,
    }

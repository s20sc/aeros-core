"""Skill: execute_clean — execute cleaning motion along planned coverage path."""

from __future__ import annotations

import asyncio
import logging

logger = logging.getLogger(__name__)


async def execute(robot, context: dict) -> dict:
    """Visit each waypoint in the coverage path and activate cleaning tool.

    Navigates to each waypoint, activates the cleaning actuator, then moves on.
    Tracks which cells were successfully cleaned.
    """
    waypoints: list[dict] = context.get("waypoints", [])
    cleaning_dwell_s: float = context.get("mock_cleaning_dwell_s", 0.01)
    nav_delay_s: float = context.get("mock_nav_delay_s", 0.01)

    if not waypoints:
        logger.error("execute_clean: no waypoints in context")
        return {"status": "failed", "reason": "no_waypoints"}

    logger.info("execute_clean: starting coverage cleaning over %d waypoints", len(waypoints))

    cleaned_cells: list[int] = []
    skipped_cells: list[int] = []

    for wp in waypoints:
        cell_id = wp.get("cell_id", -1)
        wx, wy = wp.get("x", 0.0), wp.get("y", 0.0)

        # Navigate to cell
        await asyncio.sleep(nav_delay_s)

        # Check if cell is blocked (mock: never blocked unless context says so)
        blocked_ids: list[int] = context.get("mock_blocked_cell_ids", [])
        if cell_id in blocked_ids:
            logger.debug("execute_clean: cell %d blocked, skipping", cell_id)
            skipped_cells.append(cell_id)
            continue

        # Activate cleaning tool at this cell
        await asyncio.sleep(cleaning_dwell_s)
        cleaned_cells.append(cell_id)
        logger.debug("execute_clean: cleaned cell %d at (%.3f, %.3f)", cell_id, wx, wy)

    total = len(waypoints)
    cleaned = len(cleaned_cells)
    coverage_pct = round(100.0 * cleaned / total, 1) if total > 0 else 0.0

    logger.info("execute_clean: complete, cleaned %d/%d cells (%.1f%%)", cleaned, total, coverage_pct)
    return {
        "status": "success",
        "cleaned_cells": cleaned_cells,
        "skipped_cells": skipped_cells,
        "grid_cells_cleaned": cleaned,
        "grid_cells_total": total,
        "coverage_pct": coverage_pct,
    }

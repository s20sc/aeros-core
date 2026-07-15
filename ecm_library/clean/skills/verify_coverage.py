"""Skill: verify_coverage — check coverage completeness and identify missed cells."""

from __future__ import annotations

import asyncio
import logging

logger = logging.getLogger(__name__)

_DEFAULT_TARGET_COVERAGE_PCT = 95.0


async def execute(robot, context: dict) -> dict:
    """Verify that the cleaning run met the target coverage percentage.

    Compares cleaned cells against total grid cells, identifies missed cells,
    and returns pass/fail verdict with list of cells requiring re-cleaning.
    """
    grid_cells: list[dict] = context.get("grid_cells", [])
    cleaned_cells: list[int] = context.get("cleaned_cells", [])
    target_coverage_pct: float = context.get("target_coverage_pct", _DEFAULT_TARGET_COVERAGE_PCT)

    if not grid_cells:
        logger.warning("verify_coverage: no grid_cells in context, assuming 100%% coverage")
        return {"status": "success", "coverage_pct": 100.0, "verdict": "PASS", "missed_cells": []}

    logger.info("verify_coverage: verifying coverage, target=%.1f%%", target_coverage_pct)

    await asyncio.sleep(0.02)  # simulate verification scan

    total_cells = len(grid_cells)
    cleaned_set = set(cleaned_cells)
    all_cell_ids = {cell["id"] for cell in grid_cells}

    missed_cell_ids = sorted(all_cell_ids - cleaned_set)
    coverage_pct = round(100.0 * len(cleaned_set) / total_cells, 1) if total_cells > 0 else 0.0

    verdict = "PASS" if coverage_pct >= target_coverage_pct else "FAIL"

    logger.info(
        "verify_coverage: coverage=%.1f%% target=%.1f%% verdict=%s missed=%d cells",
        coverage_pct, target_coverage_pct, verdict, len(missed_cell_ids),
    )

    return {
        "status": "success",
        "coverage_pct": coverage_pct,
        "target_coverage_pct": target_coverage_pct,
        "grid_cells_total": total_cells,
        "grid_cells_cleaned": len(cleaned_set),
        "missed_cells": missed_cell_ids,
        "verdict": verdict,
    }

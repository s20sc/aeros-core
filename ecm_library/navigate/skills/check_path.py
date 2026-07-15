"""Skill: check_path — verify path to target is free of obstacles."""

from __future__ import annotations

import asyncio
import logging

logger = logging.getLogger(__name__)


async def execute(robot, context: dict) -> dict:
    """Check if path to target is clear using sensor data.

    Queries lidar/costmap for obstacles along planned path.
    Returns feasibility verdict and nearest obstacle distance.
    """
    target = context.get("target", "home")
    max_obstacle_distance = context.get("max_obstacle_distance_m", 0.3)

    logger.info("check_path: evaluating path to target '%s'", target)

    # Simulate sensor scan
    await asyncio.sleep(0.03)

    # Mock: path is always clear unless context["force_blocked"] is set
    is_blocked = bool(context.get("force_blocked", False))
    nearest_obstacle_m = 0.05 if is_blocked else 2.5

    is_clear = not is_blocked and nearest_obstacle_m > max_obstacle_distance

    logger.info(
        "check_path: is_clear=%s nearest_obstacle=%.2fm",
        is_clear,
        nearest_obstacle_m,
    )

    return {
        "status": "success",
        "is_clear": is_clear,
        "nearest_obstacle_m": nearest_obstacle_m,
    }

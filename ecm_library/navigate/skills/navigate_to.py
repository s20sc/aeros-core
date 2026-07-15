"""Skill: navigate_to — navigate to a waypoint or coordinate target."""

from __future__ import annotations

import asyncio
import logging

logger = logging.getLogger(__name__)


async def execute(robot, context: dict) -> dict:
    """Navigate to target position with progress monitoring.

    Resolves waypoint names to coordinates, moves to position,
    and verifies arrival within tolerance.
    """
    target = context.get("target", "home")
    tolerance = context.get("tolerance", 0.15)
    waypoints: dict = context.get("waypoints", {})

    logger.info("navigate_to: target=%s tolerance=%.3fm", target, tolerance)

    # 1. Resolve waypoint name or use raw coordinate
    if isinstance(target, str):
        if target not in waypoints:
            logger.warning("navigate_to: waypoint '%s' not found, using origin", target)
            target_x, target_y = 0.0, 0.0
        else:
            pos = waypoints[target]
            target_x = pos.get("x", 0.0)
            target_y = pos.get("y", 0.0)
    else:
        target_x = float(target.get("x", 0.0))
        target_y = float(target.get("y", 0.0))

    logger.debug("navigate_to: resolved target to (%.3f, %.3f)", target_x, target_y)

    # 2. Check path before moving
    logger.info("navigate_to: checking path to target")
    await asyncio.sleep(0.05)  # simulate path check

    # 3. Execute navigation motion (mock: simulate travel)
    logger.info("navigate_to: moving toward (%.3f, %.3f)", target_x, target_y)
    await asyncio.sleep(0.15)  # simulate travel time

    # 4. Verify arrival within tolerance (mock: small residual error)
    position_error_m = 0.05  # mock 5cm error
    arrived = position_error_m <= tolerance

    if arrived:
        logger.info("navigate_to: arrived at target, error=%.3fm", position_error_m)
        return {"status": "success", "position_error_m": position_error_m}

    logger.warning("navigate_to: did not arrive within tolerance, error=%.3fm", position_error_m)
    return {"status": "failed", "reason": "outside_tolerance", "position_error_m": position_error_m}

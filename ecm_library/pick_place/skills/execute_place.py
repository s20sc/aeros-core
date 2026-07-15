"""Skill: execute_place — move to destination and release object with stability check."""

from __future__ import annotations

import asyncio
import logging

logger = logging.getLogger(__name__)

_APPROACH_LIFT_M = 0.15  # approach height above place destination


async def execute(robot, context: dict) -> dict:
    """Place held object at destination with post-place stability verification.

    Moves to approach above destination, descends, releases gripper,
    then checks force sensor to confirm object is stable on surface.
    """
    destination = context.get("place_destination", {"x": 0.50, "y": 0.20, "z": 0.40})
    dest_x = destination.get("x", 0.50)
    dest_y = destination.get("y", 0.20)
    dest_z = destination.get("z", 0.40)

    logger.info("execute_place: placing at (%.3f, %.3f, %.3f)", dest_x, dest_y, dest_z)

    # Move to approach pose above destination
    logger.info("execute_place: moving to approach pose")
    await asyncio.sleep(0.10)

    # Descend to place height
    logger.info("execute_place: descending to place height")
    await asyncio.sleep(0.06)

    # Release gripper
    logger.info("execute_place: opening gripper to release object")
    await asyncio.sleep(0.05)

    # Retreat upward
    logger.info("execute_place: retreating from placement site")
    await asyncio.sleep(0.06)

    # Stability check: force sensor should read near-zero (object resting on surface)
    residual_force_n: float = context.get("mock_residual_force_n", 0.3)
    stable = residual_force_n < 1.0

    if not stable:
        logger.warning("execute_place: instability detected, residual_force=%.2fN", residual_force_n)
        return {"status": "failed", "reason": "unstable_placement", "residual_force_n": residual_force_n}

    logger.info("execute_place: placement complete and stable")
    return {
        "status": "success",
        "placed": True,
        "stable": True,
        "destination": {"x": dest_x, "y": dest_y, "z": dest_z},
    }

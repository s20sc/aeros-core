"""Skill: recover_drop — recovery procedure when object is dropped during transport."""

from __future__ import annotations

import asyncio
import logging

logger = logging.getLogger(__name__)


async def execute(robot, context: dict) -> dict:
    """Recover from a dropped object event.

    Stops arm motion, opens gripper fully, attempts to re-detect and
    re-grasp the dropped object from its estimated drop location.
    """
    last_position = context.get("last_known_position", {"x": 0.35, "y": 0.0, "z": 0.45})
    retry_grasp: bool = context.get("retry_grasp", True)

    logger.warning("recover_drop: object drop detected, initiating recovery")

    # Step 1: Halt arm and fully open gripper
    logger.info("recover_drop: halting arm and opening gripper")
    await asyncio.sleep(0.05)

    # Step 2: Scan drop zone to locate dropped object
    logger.info("recover_drop: scanning for dropped object near (%.3f, %.3f, %.3f)",
                last_position.get("x", 0), last_position.get("y", 0), last_position.get("z", 0))
    await asyncio.sleep(0.08)

    # Mock: object found unless context says otherwise
    object_found: bool = context.get("mock_object_found_after_drop", True)
    if not object_found:
        logger.error("recover_drop: dropped object not found, recovery failed")
        return {"status": "failed", "reason": "object_not_found_after_drop"}

    if not retry_grasp:
        logger.info("recover_drop: object located but retry_grasp=False, reporting location")
        return {"status": "partial", "object_located": True, "position": last_position}

    # Step 3: Re-attempt grasp from drop location
    logger.info("recover_drop: re-attempting grasp at drop location")
    await asyncio.sleep(0.12)

    logger.info("recover_drop: recovery grasp successful")
    return {
        "status": "success",
        "recovered": True,
        "recovery_position": last_position,
    }

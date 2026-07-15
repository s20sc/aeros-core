"""Skill: pick — locate and grasp a named target object."""

from __future__ import annotations

import asyncio
import logging

from aeros.interfaces import Position

logger = logging.getLogger(__name__)


async def execute(robot, context: dict) -> dict:
    """Pick up the target object specified in context['target_object'].

    Uses camera to locate the object, moves the arm to an approach pose,
    descends to grasp height, then closes the gripper.
    """
    target: str = context.get("target_object", "unknown")
    logger.info("Starting pick skill for target: %s", target)

    # 1. Get object position from world state / vision
    position = context.get("object_positions", {}).get(target, Position(x=0.3, y=0.0, z=0.5))
    logger.debug("Target %s located at %s", target, position)

    # 2. Move to approach pose (above the object) — approach computed but motion is simulated
    logger.info("Moving to approach pose above target at z=%.3f", position.z + 0.15)
    await asyncio.sleep(0.1)  # simulate arm motion

    # 3. Descend to grasp height
    logger.info("Descending to grasp height")
    await asyncio.sleep(0.05)  # simulate descent

    # 4. Grasp the object
    logger.info("Closing gripper around %s", target)
    await asyncio.sleep(0.05)  # simulate grasp

    logger.info("Pick complete for target: %s", target)
    return {"picked": target}

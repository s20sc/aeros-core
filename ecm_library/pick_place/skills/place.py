"""Skill: place — move to a destination and release the held object."""

from __future__ import annotations

import asyncio
import logging

from aeros.interfaces import Position

logger = logging.getLogger(__name__)


async def execute(robot, context: dict) -> dict:
    """Place the currently held object at the target destination.

    Retrieves the destination from context, moves the arm to an approach
    pose, descends to release height, then opens the gripper and retreats.
    """
    logger.info("Starting place skill")

    # Retrieve destination from context or use a safe default
    destination: Position = context.get("place_destination", Position(x=0.5, y=0.2, z=0.4))
    logger.debug("Place destination: %s", destination)

    # 1. Move to approach pose above destination
    logger.info("Moving to approach pose above destination at z=%.3f", destination.z + 0.15)
    await asyncio.sleep(0.1)  # simulate arm motion

    # 2. Descend to release height
    logger.info("Descending to release height")
    await asyncio.sleep(0.05)  # simulate descent

    # 3. Open gripper to release object
    logger.info("Opening gripper to release object")
    await asyncio.sleep(0.05)  # simulate release

    # 4. Retreat to approach height
    logger.info("Retreating from placement site")
    await asyncio.sleep(0.05)  # simulate retreat

    logger.info("Place skill complete")
    return {"placed": True, "destination": {"x": destination.x, "y": destination.y, "z": destination.z}}

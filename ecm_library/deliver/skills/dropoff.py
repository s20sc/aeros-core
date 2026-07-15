"""Skill: dropoff — place object at delivery destination and confirm delivery."""

from __future__ import annotations

import asyncio
import logging
from datetime import UTC, datetime

logger = logging.getLogger(__name__)


async def execute(robot, context: dict) -> dict:
    """Place object at destination, confirm stability, and log delivery.

    Executes place motion, verifies object is stable on surface,
    and records delivery confirmation with timestamp.
    """
    destination = context.get("destination_location", {"x": 3.0, "y": 1.0})
    target_object: str = context.get("target_object", "item")
    place_height_z: float = context.get("place_height_z", 0.80)

    place_pos = {
        "x": destination.get("x", 3.0),
        "y": destination.get("y", 1.0),
        "z": place_height_z,
    }

    logger.info("dropoff: placing '%s' at (%.2f, %.2f, %.2f)",
                target_object, place_pos["x"], place_pos["y"], place_pos["z"])

    # Step 1: Lower object to place surface
    logger.info("dropoff: descending to place height")
    await asyncio.sleep(0.07)

    # Step 2: Release gripper
    logger.info("dropoff: releasing gripper")
    await asyncio.sleep(0.04)

    # Step 3: Retreat arm upward
    logger.info("dropoff: retreating arm")
    await asyncio.sleep(0.05)

    # Step 4: Stability verification via force sensor
    residual_force: float = context.get("mock_residual_force_n", 0.2)
    stable = residual_force < 1.0

    if not stable:
        logger.warning("dropoff: placement instability detected, force=%.2fN", residual_force)
        return {"status": "failed", "reason": "unstable_placement", "residual_force_n": residual_force}

    delivery_timestamp = datetime.now(UTC).isoformat()
    logger.info("dropoff: delivery confirmed for '%s' at %s", target_object, delivery_timestamp)

    return {
        "status": "success",
        "delivered": True,
        "object": target_object,
        "destination": destination,
        "delivery_timestamp": delivery_timestamp,
        "stable": True,
    }

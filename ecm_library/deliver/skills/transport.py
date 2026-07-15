"""Skill: transport — navigate to destination at reduced speed while holding object."""

from __future__ import annotations

import asyncio
import logging

logger = logging.getLogger(__name__)

_TRANSPORT_SPEED_LIMIT = 0.4  # m/s, reduced speed when carrying


async def execute(robot, context: dict) -> dict:
    """Navigate to delivery destination at reduced speed to avoid dropping object.

    Monitors force sensor during transit to detect accidental drops.
    Returns success with distance traveled on arrival.
    """
    destination = context.get("destination_location", {"x": 3.0, "y": 1.0})
    speed_limit: float = context.get("transport_speed_limit_ms", _TRANSPORT_SPEED_LIMIT)
    check_interval_s: float = context.get("mock_check_interval_s", 0.04)

    dest_x = destination.get("x", 3.0)
    dest_y = destination.get("y", 1.0)

    logger.info("transport: carrying object to (%.2f, %.2f) at max %.2f m/s",
                dest_x, dest_y, speed_limit)

    # Simulate navigation with periodic force checks
    steps = 3
    for step in range(steps):
        await asyncio.sleep(check_interval_s)

        # Check force sensor to detect drops (mock: always holding unless context says otherwise)
        still_holding: bool = not bool(context.get("mock_drop_during_transport", False))
        if not still_holding:
            logger.warning("transport: object drop detected at step %d/%d", step + 1, steps)
            return {
                "status": "failed",
                "reason": "object_dropped",
                "step": step + 1,
                "destination": destination,
            }

        logger.debug("transport: step %d/%d — holding confirmed", step + 1, steps)

    # Verify arrival
    position_error_m = 0.07  # mock arrival error
    logger.info("transport: arrived at destination, error=%.3fm", position_error_m)

    return {
        "status": "success",
        "destination": destination,
        "position_error_m": position_error_m,
        "transport_speed_ms": speed_limit,
    }

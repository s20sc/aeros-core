"""Skill: pickup — navigate to source location and pick up the target object."""

from __future__ import annotations

import asyncio
import logging

logger = logging.getLogger(__name__)


async def execute(robot, context: dict) -> dict:
    """Navigate to source and pick up the target object.

    Combines navigation to source location with object detection and grasping.
    Leaves robot at source holding the object on success.
    """
    source_location = context.get("source_location", {"x": 1.0, "y": 0.0})
    target_object: str = context.get("target_object", "item")
    nav_tolerance: float = context.get("tolerance", 0.20)

    logger.info("pickup: navigating to source for object '%s'", target_object)

    # Step 1: Navigate to source
    await asyncio.sleep(0.12)  # simulate navigation
    nav_error_m = 0.08  # mock position error
    if nav_error_m > nav_tolerance:
        logger.error("pickup: failed to reach source, nav_error=%.3fm", nav_error_m)
        return {"status": "failed", "reason": "navigation_failed", "nav_error_m": nav_error_m}

    logger.info("pickup: arrived at source, error=%.3fm", nav_error_m)

    # Step 2: Detect object at source
    logger.info("pickup: detecting '%s' at source", target_object)
    await asyncio.sleep(0.06)  # simulate detection

    object_found: bool = context.get("mock_object_at_source", True)
    if not object_found:
        logger.error("pickup: object '%s' not found at source", target_object)
        return {"status": "failed", "reason": "object_not_found"}

    # Step 3: Execute grasp
    logger.info("pickup: executing grasp on '%s'", target_object)
    await asyncio.sleep(0.10)  # simulate grasp

    grasp_force_n: float = context.get("mock_grasp_force_n", 7.2)
    if grasp_force_n < 2.0:
        logger.warning("pickup: insufficient grasp force %.1fN", grasp_force_n)
        return {"status": "failed", "reason": "grasp_failed", "force_n": grasp_force_n}

    logger.info("pickup: object '%s' grasped successfully, force=%.1fN", target_object, grasp_force_n)
    return {
        "status": "success",
        "object": target_object,
        "picked": True,
        "source_location": source_location,
        "grasp_force_n": grasp_force_n,
    }

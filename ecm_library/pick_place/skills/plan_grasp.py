"""Skill: plan_grasp — compute approach and grasp poses from object position."""

from __future__ import annotations

import asyncio
import logging

logger = logging.getLogger(__name__)

_APPROACH_LIFT_M = 0.15  # approach height above object


async def execute(robot, context: dict) -> dict:
    """Compute approach and grasp poses given a detected object position.

    Takes object position from context (output of detect_object),
    applies grasp offset heuristics, and returns the pose sequence.
    """
    position = context.get("object_position")
    if position is None:
        logger.error("plan_grasp: no object_position in context")
        return {"status": "failed", "reason": "missing_object_position"}

    obj_x = position.get("x", 0.35)
    obj_y = position.get("y", 0.0)
    obj_z = position.get("z", 0.45)

    logger.info("plan_grasp: computing grasp for object at (%.3f, %.3f, %.3f)", obj_x, obj_y, obj_z)

    # Simulate grasp planning computation
    await asyncio.sleep(0.04)

    approach_pose = {"x": obj_x, "y": obj_y, "z": obj_z + _APPROACH_LIFT_M}
    grasp_pose = {"x": obj_x, "y": obj_y, "z": obj_z}

    logger.info("plan_grasp: approach=%.3f,%.3f,%.3f grasp=%.3f,%.3f,%.3f",
                approach_pose["x"], approach_pose["y"], approach_pose["z"],
                grasp_pose["x"], grasp_pose["y"], grasp_pose["z"])

    return {
        "status": "success",
        "approach_pose": approach_pose,
        "grasp_pose": grasp_pose,
        "gripper_width_m": 0.06,
    }

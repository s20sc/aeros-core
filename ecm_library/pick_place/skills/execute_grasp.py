"""Skill: execute_grasp — move arm to grasp pose and close gripper with force verification."""

from __future__ import annotations

import asyncio
import logging

logger = logging.getLogger(__name__)

_MIN_GRASP_FORCE_N = 2.0   # minimum force indicating successful grasp
_MAX_GRASP_FORCE_N = 30.0  # safety maximum


async def execute(robot, context: dict) -> dict:
    """Execute grasp: move to approach, descend to grasp, close gripper, verify force.

    Reads approach_pose and grasp_pose from context (output of plan_grasp).
    Verifies grasp success via simulated force sensor reading.
    """
    approach_pose = context.get("approach_pose")
    grasp_pose = context.get("grasp_pose")

    if approach_pose is None or grasp_pose is None:
        logger.error("execute_grasp: missing approach_pose or grasp_pose in context")
        return {"status": "failed", "reason": "missing_grasp_plan"}

    logger.info("execute_grasp: moving to approach pose")
    await asyncio.sleep(0.10)  # simulate arm motion to approach

    logger.info("execute_grasp: descending to grasp pose")
    await asyncio.sleep(0.06)  # simulate descent

    logger.info("execute_grasp: closing gripper")
    await asyncio.sleep(0.05)  # simulate gripper close

    # Verify grasp via force sensor (mock: fixed reading unless context overrides)
    measured_force_n: float = context.get("mock_grasp_force_n", 8.5)

    if measured_force_n < _MIN_GRASP_FORCE_N:
        logger.warning("execute_grasp: insufficient grasp force %.1fN < %.1fN min",
                       measured_force_n, _MIN_GRASP_FORCE_N)
        return {"status": "failed", "reason": "insufficient_grasp_force", "force_n": measured_force_n}

    if measured_force_n > _MAX_GRASP_FORCE_N:
        logger.error("execute_grasp: excessive grasp force %.1fN, releasing", measured_force_n)
        return {"status": "failed", "reason": "excessive_grasp_force", "force_n": measured_force_n}

    logger.info("execute_grasp: grasp verified, force=%.1fN", measured_force_n)
    return {"status": "success", "grasped": True, "force_n": measured_force_n}

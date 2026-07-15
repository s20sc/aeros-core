"""Skill: detect_object — vision-based object detection returning pose estimates."""

from __future__ import annotations

import asyncio
import logging

logger = logging.getLogger(__name__)

# Preset mock detections keyed by object name
_MOCK_DETECTIONS: dict[str, dict] = {
    "cup": {"x": 0.35, "y": 0.05, "z": 0.48, "confidence": 0.93},
    "box": {"x": 0.40, "y": -0.10, "z": 0.42, "confidence": 0.87},
    "bottle": {"x": 0.30, "y": 0.12, "z": 0.50, "confidence": 0.91},
}
_DEFAULT_DETECTION = {"x": 0.35, "y": 0.0, "z": 0.45, "confidence": 0.80}


async def execute(robot, context: dict) -> dict:
    """Detect target object using camera and return pose estimate.

    Runs mock detection pipeline: image capture, model inference,
    pose estimation from depth data.
    """
    target = context.get("target_object", "cup")
    logger.info("detect_object: searching for '%s'", target)

    # Simulate image capture + inference latency
    await asyncio.sleep(0.08)

    detection = context.get("mock_detections", _MOCK_DETECTIONS).get(target, _DEFAULT_DETECTION)
    confidence = detection.get("confidence", 0.80)
    min_confidence = context.get("min_confidence", 0.50)

    if confidence < min_confidence:
        logger.warning("detect_object: low confidence %.2f for '%s'", confidence, target)
        return {"status": "failed", "reason": "low_confidence", "confidence": confidence}

    logger.info(
        "detect_object: found '%s' at (%.3f, %.3f, %.3f) confidence=%.2f",
        target, detection["x"], detection["y"], detection["z"], confidence,
    )
    return {
        "status": "success",
        "object": target,
        "position": {"x": detection["x"], "y": detection["y"], "z": detection["z"]},
        "confidence": confidence,
    }

"""Skill: analyze_image — run object detection and anomaly detection on captured images."""

from __future__ import annotations

import asyncio
import logging

logger = logging.getLogger(__name__)

# Mock anomaly templates for demonstration
_MOCK_ANOMALIES = [
    {"type": "scratch", "severity": "minor", "location": {"x": 120, "y": 340}, "confidence": 0.82},
    {"type": "dent", "severity": "moderate", "location": {"x": 560, "y": 210}, "confidence": 0.74},
]


async def execute(robot, context: dict) -> dict:
    """Analyze images for object presence, surface defects, and anomalies.

    Processes each image with mock inference pipeline.
    Returns detection results and anomaly list per image.
    """
    images: list[dict] = context.get("images", [])
    inject_anomalies: bool = context.get("mock_inject_anomalies", False)
    inference_delay_s: float = context.get("mock_inference_delay_s", 0.03)

    if not images:
        logger.warning("analyze_image: no images provided in context")
        return {"status": "failed", "reason": "no_images", "detections": [], "anomalies": []}

    logger.info("analyze_image: analyzing %d images", len(images))

    detections: list[dict] = []
    all_anomalies: list[dict] = []

    for img in images:
        await asyncio.sleep(inference_delay_s)  # simulate inference

        detection = {
            "image_index": img.get("index", 0),
            "angle_deg": img.get("angle_deg", 0),
            "objects_detected": ["surface"],
            "object_count": 1,
        }
        detections.append(detection)

        # Inject mock anomalies on specific angles for testing
        if inject_anomalies and img.get("angle_deg", 0) == 90:
            for anomaly in _MOCK_ANOMALIES:
                all_anomalies.append({**anomaly, "image_index": img.get("index", 0)})
            logger.info("analyze_image: %d anomaly(ies) found at angle=90°", len(_MOCK_ANOMALIES))

    logger.info("analyze_image: complete, detections=%d anomalies=%d",
                len(detections), len(all_anomalies))

    return {
        "status": "success",
        "detections": detections,
        "anomalies": all_anomalies,
        "anomaly_count": len(all_anomalies),
    }

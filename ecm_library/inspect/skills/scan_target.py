"""Skill: scan_target — capture images from multiple viewpoints around target."""

from __future__ import annotations

import asyncio
import logging

logger = logging.getLogger(__name__)

# Default scan angles in degrees (azimuth offsets from front-facing)
_DEFAULT_SCAN_ANGLES = [0, 45, 90, 135, 180, 225, 270, 315]


async def execute(robot, context: dict) -> dict:
    """Capture multi-angle images of target by repositioning camera.

    Visits each viewpoint, captures an image, and collects metadata.
    Returns list of (mock) image records with angle and timestamp.
    """
    target_id: str = context.get("target_id", "unknown")
    scan_angles: list[int] = context.get("scan_angles", _DEFAULT_SCAN_ANGLES)
    capture_delay_s: float = context.get("mock_capture_delay_s", 0.02)

    logger.info("scan_target: starting scan of '%s', %d viewpoints", target_id, len(scan_angles))

    images: list[dict] = []
    for i, angle_deg in enumerate(scan_angles):
        logger.debug("scan_target: moving to viewpoint %d (angle=%d°)", i + 1, angle_deg)
        await asyncio.sleep(capture_delay_s)  # simulate reposition + capture

        images.append({
            "index": i,
            "angle_deg": angle_deg,
            "target_id": target_id,
            "mock_path": f"/tmp/inspect_{target_id}_{angle_deg:03d}.jpg",
            "width_px": 1920,
            "height_px": 1080,
        })
        logger.debug("scan_target: captured image at angle %d°", angle_deg)

    logger.info("scan_target: completed scan, %d images captured", len(images))
    return {
        "status": "success",
        "target_id": target_id,
        "image_count": len(images),
        "images": images,
    }

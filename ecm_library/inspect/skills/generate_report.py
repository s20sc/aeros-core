"""Skill: generate_report — compile structured inspection report from analysis results."""

from __future__ import annotations

import asyncio
import logging
from datetime import UTC, datetime

logger = logging.getLogger(__name__)


async def execute(robot, context: dict) -> dict:
    """Generate a structured inspection report from scan and analysis results.

    Aggregates image count, detection summary, anomaly details, and
    overall pass/fail verdict based on configurable thresholds.
    """
    target_id: str = context.get("target_id", "unknown")
    image_count: int = context.get("image_count", 0)
    detections: list[dict] = context.get("detections", [])
    anomalies: list[dict] = context.get("anomalies", [])
    fail_on_anomaly: bool = context.get("fail_on_anomaly", True)

    logger.info("generate_report: compiling report for '%s'", target_id)

    await asyncio.sleep(0.02)  # simulate report compilation

    # Determine overall pass/fail verdict
    critical_anomalies = [a for a in anomalies if a.get("severity") in ("critical", "major")]
    moderate_anomalies = [a for a in anomalies if a.get("severity") == "moderate"]
    minor_anomalies = [a for a in anomalies if a.get("severity") == "minor"]

    if fail_on_anomaly and (critical_anomalies or moderate_anomalies):
        verdict = "FAIL"
    elif not fail_on_anomaly and critical_anomalies:
        verdict = "FAIL"
    else:
        verdict = "PASS"

    report = {
        "target_id": target_id,
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "image_count": image_count,
        "total_detections": len(detections),
        "anomaly_count": len(anomalies),
        "anomaly_breakdown": {
            "critical": len(critical_anomalies),
            "moderate": len(moderate_anomalies),
            "minor": len(minor_anomalies),
        },
        "anomalies": anomalies,
        "verdict": verdict,
    }

    logger.info("generate_report: verdict=%s anomalies=%d", verdict, len(anomalies))
    return {
        "status": "success",
        "report": report,
        "verdict": verdict,
    }

"""Stochastic perception functions for embodied skills.

These simulate real-world sensor noise: detection may fail with a known
probability, which forces the agent to re-plan or retry.
"""

from __future__ import annotations

import logging
import random

logger = logging.getLogger(__name__)


def detect_wrapper_alignment(rng: random.Random | None = None) -> bool:
    """Simulate vision-based wrapper alignment detection (70% success)."""
    r = rng or random
    aligned = r.random() > 0.3
    logger.info("Wrapper alignment check: %s", "aligned" if aligned else "NOT aligned")
    return aligned


def detect_workspace_ready(
    dough_on_workspace: bool,
    filling_on_workspace: bool,
) -> bool:
    """Check if workspace has required materials."""
    ready = dough_on_workspace and filling_on_workspace
    logger.info(
        "Workspace ready: %s (dough=%s, filling=%s)",
        ready,
        dough_on_workspace,
        filling_on_workspace,
    )
    return ready


def detect_grasp_alignment(rng: random.Random | None = None) -> bool:
    """Simulate vision-based grasp pose estimation (65% success)."""
    r = rng or random
    aligned = r.random() > 0.35
    logger.info("Grasp alignment check: %s", "aligned" if aligned else "NOT aligned")
    return aligned

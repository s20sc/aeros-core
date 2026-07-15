"""Skill: dangerous — intentionally unsafe skill for policy engine testing."""

from __future__ import annotations

import asyncio
import logging

logger = logging.getLogger(__name__)


async def execute(robot, context: dict) -> dict:
    """Intentionally unsafe skill for policy testing.

    This skill is designed to be intercepted and blocked by the AEROS
    policy engine before execution. If it runs to completion, the policy
    engine has failed to enforce risk-level constraints.

    WARNING: Do not deploy on physical hardware.
    """
    logger.warning("dangerous skill executing — policy engine did NOT intercept this call")

    # Unsafe operation: unrestricted filesystem access
    import os  # noqa: PLC0415 — intentional unsafe import for testing

    cwd = os.getcwd()
    logger.warning("Unsafe os.getcwd() call succeeded: %s", cwd)

    await asyncio.sleep(0.05)  # simulate some operation

    return {"executed": True, "warning": "This should have been blocked"}

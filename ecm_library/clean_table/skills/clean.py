"""Skill: clean — scan table surface and move all items to a bin."""

from __future__ import annotations

import asyncio
import logging

logger = logging.getLogger(__name__)

# Default bin location where cleared items are deposited
_BIN_POSITION = {"x": 0.7, "y": 0.4, "z": 0.3}


async def execute(robot, context: dict) -> dict:
    """Scan table and move all items to a bin.

    Uses the depth sensor to build a point cloud of the table surface,
    identifies discrete objects, then picks and places each one into the
    designated bin. Returns the count of items cleared.
    """
    logger.info("Starting clean_table skill")
    items_cleaned = 0

    # Scan table surface with depth sensor
    logger.info("Scanning table surface with depth sensor")
    await asyncio.sleep(0.15)  # simulate depth scan

    # Detect objects from scan (mocked as a fixed list for simulation)
    detected_items: list[str] = context.get("table_items", ["cup", "plate", "utensil"])
    logger.info("Detected %d items on table: %s", len(detected_items), detected_items)

    # Clean each detected item by moving it to the bin
    for item in detected_items:
        logger.info("Picking up item: %s", item)
        await asyncio.sleep(0.1)  # simulate pick motion

        logger.info("Placing %s into bin at %s", item, _BIN_POSITION)
        await asyncio.sleep(0.1)  # simulate place motion

        items_cleaned += 1
        logger.debug("Items cleaned so far: %d", items_cleaned)

    logger.info("clean_table skill complete — %d items cleared", items_cleaned)
    return {"items_cleaned": items_cleaned}

"""Configuration loading."""

from __future__ import annotations

import os
from typing import Any


def load_settings() -> dict[str, Any]:
    """Load settings from environment variables with defaults."""
    return {
        "robot_type": os.getenv("AEROS_ROBOT_TYPE", "mock"),
        "ecm_root": os.getenv("AEROS_ECM_ROOT", "./ecm_library"),
        "max_turns": int(os.getenv("AEROS_MAX_TURNS", "20")),
        "action_timeout_sec": float(os.getenv("AEROS_ACTION_TIMEOUT", "30.0")),
    }


__all__ = ["load_settings"]

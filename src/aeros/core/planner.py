"""Default planner implementation."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from aeros.interfaces import PlannerABC


class ReactivePlanner(PlannerABC):
    """Simple reactive planner: map goal keywords to fixed action sequences."""

    def __init__(
        self,
        skill_library: dict[str, Callable[..., list[dict[str, Any]]]] | None = None,
    ) -> None:
        self.skill_library = skill_library or {}

    async def plan(
        self,
        goal: str,
        observation: dict[str, Any],
        context: dict[str, Any],
    ) -> list[dict[str, Any]]:
        """Map goal to a pre-defined skill plan."""
        goal_lower = goal.lower()
        for skill_name, skill_fn in self.skill_library.items():
            if skill_name.lower() in goal_lower:
                return skill_fn(observation, context)
        # Default: observe and propose a single null action
        return [{"type": "observe"}]

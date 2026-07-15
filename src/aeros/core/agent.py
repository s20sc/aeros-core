"""Async agent loop with re-planning and timeout support."""

from __future__ import annotations

import asyncio
import logging
from typing import Any

from aeros.interfaces import Agent, PlannerABC, Position, Robot, WorldState

logger = logging.getLogger(__name__)


class AsyncAgent(Agent):
    """Async agent loop with re-planning on failure.

    The loop follows the sense → plan → act cycle:
    1. Perceive the world (robot position + world state snapshot).
    2. Ask the planner for actions.
    3. Execute each action with a timeout.
    4. On failure, attempt re-planning up to ``max_retries`` times.
    """

    def __init__(
        self,
        planner: PlannerABC,
        robot: Robot,
        world_state: WorldState,
        max_turns: int = 20,
        action_timeout_sec: float = 30.0,
        max_retries: int = 3,
    ) -> None:
        self.planner = planner
        self.robot = robot
        self.world_state = world_state
        self.max_turns = max_turns
        self.action_timeout_sec = action_timeout_sec
        self.max_retries = max_retries

    async def run(self, goal: str) -> dict[str, Any]:
        """Run the agent loop until goal is achieved or max_turns reached."""
        observation = await self._perceive()

        for turn in range(self.max_turns):
            logger.info("Turn %d: planning...", turn + 1)
            actions = await self.planner.plan(goal, observation, {})

            for action in actions:
                logger.info("Executing action: %s", action)
                try:
                    result = await asyncio.wait_for(
                        self._execute_action(action),
                        timeout=self.action_timeout_sec,
                    )
                    observation = await self._perceive()
                    if self._goal_achieved(goal, observation):
                        return {"status": "success", "turns": turn + 1, "result": result}
                except TimeoutError:
                    logger.warning("Action timed out: %s", action)
                    if not await self._handle_failure(goal, observation):
                        return {"status": "failed", "turn": turn + 1, "reason": "timeout"}

        return {"status": "max_turns_exceeded", "turns": self.max_turns}

    async def _perceive(self) -> dict[str, Any]:
        """Gather observation from robot and world state."""
        position = await self.robot.get_position()
        healthy = await self.robot.is_healthy()
        return {
            "position": position,
            "healthy": healthy,
            "world": self.world_state.snapshot() if hasattr(self.world_state, "snapshot") else {},
        }

    async def _execute_action(self, action: dict[str, Any]) -> dict[str, Any]:
        """Execute a single action via the robot."""
        action_type = action.get("type", "observe")

        if action_type == "move":
            target = action.get("target", {})
            pos = Position(
                x=target.get("x", 0.0),
                y=target.get("y", 0.0),
                z=target.get("z", 0.0),
            )
            move_result = await self.robot.move_to(pos)
            return {"status": "ok" if move_result.success else "failed", "result": move_result}

        if action_type == "grasp":
            grasp_result = await self.robot.grasp(action.get("target", ""))
            return {"status": "ok" if grasp_result.success else "failed", "result": grasp_result}

        if action_type == "release":
            release_result = await self.robot.release()
            return {
                "status": "ok" if release_result.success else "failed",
                "result": release_result,
            }

        if action_type == "stop":
            await self.robot.stop()
            return {"status": "ok"}

        # Default: observe (no-op action)
        return {"status": "ok", "action": action}

    async def _handle_failure(self, goal: str, observation: dict[str, Any]) -> bool:
        """Handle action failure. Returns True if should retry, False to abort."""
        for attempt in range(self.max_retries):
            backoff = 2**attempt
            logger.info("Retry %d/%d after %ds", attempt + 1, self.max_retries, backoff)
            await asyncio.sleep(backoff)
            new_plan = await self.planner.plan(goal, observation, {"retry": attempt + 1})
            if new_plan:
                return True
        return False

    def _goal_achieved(self, goal: str, observation: dict[str, Any]) -> bool:
        """Check if the goal has been achieved.

        Default implementation checks for a ``goal_achieved`` flag in the
        world state.  Subclasses can override with domain-specific logic.
        """
        world = observation.get("world", {})
        return bool(world.get("goal_achieved", False))

    async def shutdown(self) -> None:
        """Graceful shutdown — stop the robot."""
        await self.robot.stop()
        logger.info("Agent shut down")

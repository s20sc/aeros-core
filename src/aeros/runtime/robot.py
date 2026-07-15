"""Mock robot implementation for testing without hardware."""

from __future__ import annotations

import asyncio
import logging
import random
from dataclasses import dataclass

from aeros.interfaces import (
    GraspResult,
    JointStates,
    MoveResult,
    Position,
    ReleaseResult,
    Robot,
)

logger = logging.getLogger(__name__)


@dataclass
class MockRobotConfig:
    """Configuration for MockRobot behaviour."""

    success_rate: float = 1.0
    action_delay: float = 0.0
    random_seed: int | None = None


class MockRobot(Robot):
    """Mock robot for testing without hardware.

    Supports configurable success rate, simulated delay, and random fault
    injection via ``MockRobotConfig``.
    """

    def __init__(
        self,
        config: MockRobotConfig | None = None,
        initial_position: Position | None = None,
    ) -> None:
        self._config = config or MockRobotConfig()
        self._position = initial_position or Position()
        self._joints = JointStates()
        self._held_object: str | None = None
        self._healthy = True
        self._rng = random.Random(self._config.random_seed)

    # -- helpers -------------------------------------------------------------

    def _should_succeed(self) -> bool:
        return self._rng.random() < self._config.success_rate

    async def _simulate_delay(self) -> None:
        if self._config.action_delay > 0:
            await asyncio.sleep(self._config.action_delay)

    # -- Robot ABC -----------------------------------------------------------

    async def move_to(self, position: Position) -> MoveResult:
        await self._simulate_delay()
        success = self._should_succeed()
        if success:
            self._position = position
        logger.info("MockRobot move_to %s -> success=%s", position, success)
        return MoveResult(success=success, actual_position=self._position)

    async def grasp(self, target: str) -> GraspResult:
        await self._simulate_delay()
        success = self._should_succeed()
        if success:
            self._held_object = target
        logger.info("MockRobot grasp '%s' -> success=%s", target, success)
        return GraspResult(
            success=success,
            force_applied=5.0 if success else 0.0,
            object_id=target if success else None,
        )

    async def release(self) -> ReleaseResult:
        await self._simulate_delay()
        self._held_object = None
        logger.info("MockRobot release")
        return ReleaseResult(success=True)

    async def get_joint_states(self) -> JointStates:
        return self._joints

    async def get_position(self) -> Position:
        return self._position

    async def stop(self) -> None:
        logger.info("MockRobot stop")

    async def is_healthy(self) -> bool:
        return self._healthy

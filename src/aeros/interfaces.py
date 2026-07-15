# SPDX-License-Identifier: Apache-2.0
"""Core interfaces and data types for AEROS components.

These interfaces define the contract between the agent runtime and its
subcomponents (planner, ECM, robot, world state).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

# ---------------------------------------------------------------------------
# Data types (frozen dataclasses)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Position:
    """6-DoF pose (position + quaternion orientation)."""

    x: float = 0.0
    y: float = 0.0
    z: float = 0.0
    qx: float = 0.0
    qy: float = 0.0
    qz: float = 0.0
    qw: float = 1.0


@dataclass(frozen=True)
class JointStates:
    """Named joint positions."""

    names: tuple[str, ...] = ()
    positions: tuple[float, ...] = ()


@dataclass(frozen=True)
class MoveResult:
    """Outcome of a move_to command."""

    success: bool
    actual_position: Position
    duration: float = 0.0


@dataclass(frozen=True)
class GraspResult:
    """Outcome of a grasp command."""

    success: bool
    force_applied: float = 0.0
    object_id: str | None = None


@dataclass(frozen=True)
class ReleaseResult:
    """Outcome of a release command."""

    success: bool


# ---------------------------------------------------------------------------
# Robot ABC
# ---------------------------------------------------------------------------


class Robot(ABC):
    """Abstract robot interface. All robot backends implement this."""

    @abstractmethod
    async def move_to(self, position: Position) -> MoveResult:
        """Move end-effector / base to the given pose."""
        ...

    @abstractmethod
    async def grasp(self, target: str) -> GraspResult:
        """Grasp the named object."""
        ...

    @abstractmethod
    async def release(self) -> ReleaseResult:
        """Release the currently held object."""
        ...

    @abstractmethod
    async def get_joint_states(self) -> JointStates:
        """Return current joint positions."""
        ...

    @abstractmethod
    async def get_position(self) -> Position:
        """Return current end-effector / base position."""
        ...

    @abstractmethod
    async def stop(self) -> None:
        """Emergency stop — halt all motion."""
        ...

    @abstractmethod
    async def is_healthy(self) -> bool:
        """Return True if the robot is in a healthy operating state."""
        ...


# ---------------------------------------------------------------------------
# Agent ABC
# ---------------------------------------------------------------------------


class Agent(ABC):
    """Abstract base for the agent execution loop."""

    @abstractmethod
    async def run(self, goal: str) -> dict[str, Any]:
        """Run the agent loop until goal is achieved or max turns reached."""
        ...


# ---------------------------------------------------------------------------
# Planner ABC
# ---------------------------------------------------------------------------


class PlannerABC(ABC):
    """Abstract interface for action planning."""

    @abstractmethod
    async def plan(
        self,
        goal: str,
        observation: dict[str, Any],
        context: dict[str, Any],
    ) -> list[dict[str, Any]]:
        """Given goal + observation, return a list of actions to execute."""
        ...


# Alias for convenience
Planner = PlannerABC


# ---------------------------------------------------------------------------
# ECM ABC
# ---------------------------------------------------------------------------


class ECMBase(ABC):
    """Abstract base for Embodied Capability Modules (ECM)."""

    @abstractmethod
    def install(self) -> None:
        """Called once when ECM is registered."""
        ...

    @abstractmethod
    def activate(self) -> None:
        """Called when ECM is activated for a task."""
        ...

    @abstractmethod
    def deactivate(self) -> None:
        """Called when ECM is deactivated."""
        ...

    @abstractmethod
    def uninstall(self) -> None:
        """Called when ECM is removed."""
        ...


# ---------------------------------------------------------------------------
# WorldState ABC
# ---------------------------------------------------------------------------


class WorldState(ABC):
    """Abstract interface for shared world state."""

    @abstractmethod
    def get(self, key: str) -> Any:
        """Get a value from world state."""
        ...

    @abstractmethod
    def update(self, key: str, value: Any) -> None:
        """Update a value in world state."""
        ...

    @abstractmethod
    def subscribe(self, key: str, callback: Callable[[str, Any, Any], None]) -> None:
        """Subscribe to changes on a key."""
        ...

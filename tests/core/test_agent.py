"""Tests for AsyncAgent core behavior."""

from __future__ import annotations

import asyncio
from typing import Any

import pytest

from aeros.core.agent import AsyncAgent
from aeros.core.planner import ReactivePlanner
from aeros.interfaces import (
    GraspResult,
    JointStates,
    MoveResult,
    PlannerABC,
    Position,
    ReleaseResult,
    Robot,
)
from aeros.runtime.world_state import WorldStateStore

# ---------------------------------------------------------------------------
# Test helpers
# ---------------------------------------------------------------------------


class StubRobot(Robot):
    """Minimal async robot for agent tests."""

    def __init__(self) -> None:
        self._position = Position()
        self._action_count = 0

    async def move_to(self, position: Position) -> MoveResult:
        self._action_count += 1
        self._position = position
        return MoveResult(success=True, actual_position=position)

    async def grasp(self, target: str) -> GraspResult:
        self._action_count += 1
        return GraspResult(success=True, object_id=target)

    async def release(self) -> ReleaseResult:
        return ReleaseResult(success=True)

    async def get_joint_states(self) -> JointStates:
        return JointStates()

    async def get_position(self) -> Position:
        return self._position

    async def stop(self) -> None:
        pass

    async def is_healthy(self) -> bool:
        return True


class DeterministicPlanner(PlannerABC):
    """Returns pre-configured plans in order."""

    def __init__(self, plans: list[list[dict[str, Any]]]) -> None:
        self.plans = plans
        self.call_count = 0

    async def plan(
        self, goal: str, observation: dict[str, Any], context: dict[str, Any]
    ) -> list[dict[str, Any]]:
        self.call_count += 1
        if self.call_count <= len(self.plans):
            return self.plans[self.call_count - 1]
        return []


# ---------------------------------------------------------------------------
# AsyncAgent basic run tests
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_agent_run_success_first_turn():
    """Agent succeeds when goal is achieved on first turn."""
    robot = StubRobot()
    ws = WorldStateStore()
    planner = DeterministicPlanner(plans=[[{"type": "observe"}]] * 5)

    class SucceedingAgent(AsyncAgent):
        def _goal_achieved(self, goal: str, observation: dict[str, Any]) -> bool:
            return True

    agent = SucceedingAgent(planner, robot, ws, max_turns=5)
    result = await agent.run("test goal")
    assert result["status"] == "success"
    assert result["turns"] == 1


@pytest.mark.asyncio
async def test_agent_run_max_turns_exceeded():
    """Agent returns max_turns_exceeded when goal not achieved."""
    robot = StubRobot()
    ws = WorldStateStore()
    planner = DeterministicPlanner(plans=[[{"type": "observe"}]] * 10)
    agent = AsyncAgent(planner, robot, ws, max_turns=3)
    result = await agent.run("test goal")
    assert result["status"] == "max_turns_exceeded"
    assert result["turns"] == 3


# ---------------------------------------------------------------------------
# AsyncAgent timeout tests
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_agent_timeout_triggers_failure():
    """Action timeout triggers _handle_failure and eventually fails."""
    robot = StubRobot()
    ws = WorldStateStore()

    class EmptyOnRetryPlanner(PlannerABC):
        """Returns an action on first call, empty on retries (so _handle_failure returns False)."""

        async def plan(
            self, goal: str, obs: dict[str, Any], ctx: dict[str, Any]
        ) -> list[dict[str, Any]]:
            if ctx.get("retry"):
                return []
            return [{"type": "observe"}]

    agent = AsyncAgent(
        EmptyOnRetryPlanner(),
        robot,
        ws,
        max_turns=2,
        action_timeout_sec=0.01,
        max_retries=1,
    )

    async def slow_execute(action: dict[str, Any]) -> dict[str, Any]:
        await asyncio.sleep(10)
        return {"status": "ok"}

    agent._execute_action = slow_execute  # type: ignore[assignment]
    result = await agent.run("test timeout")
    assert result["status"] == "failed"
    assert result["reason"] == "timeout"


@pytest.mark.asyncio
async def test_agent_action_within_timeout():
    """Action completes successfully when within timeout."""

    class SucceedingAgent(AsyncAgent):
        def _goal_achieved(self, goal: str, observation: dict[str, Any]) -> bool:
            return True

    robot = StubRobot()
    ws = WorldStateStore()
    planner = DeterministicPlanner(plans=[[{"type": "observe"}]])
    agent = SucceedingAgent(planner, robot, ws, action_timeout_sec=5.0)
    result = await agent.run("test")
    assert result["status"] == "success"


# ---------------------------------------------------------------------------
# AsyncAgent retry / failure handling
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_handle_failure_retries_up_to_max():
    """_handle_failure retries up to max_retries and returns False when exhausted."""
    robot = StubRobot()
    ws = WorldStateStore()
    agent = AsyncAgent(DeterministicPlanner([]), robot, ws, max_retries=2)

    retry_count = 0

    class AlwaysEmptyPlanner(PlannerABC):
        async def plan(
            self, goal: str, obs: dict[str, Any], ctx: dict[str, Any]
        ) -> list[dict[str, Any]]:
            nonlocal retry_count
            retry_count += 1
            return []

    agent.planner = AlwaysEmptyPlanner()
    should_retry = await agent._handle_failure("goal", {})
    assert should_retry is False
    assert retry_count == 2


@pytest.mark.asyncio
async def test_handle_failure_returns_true_when_plan_found():
    """_handle_failure returns True when planner returns a non-empty plan."""
    robot = StubRobot()
    ws = WorldStateStore()
    agent = AsyncAgent(DeterministicPlanner([[{"type": "recover"}]]), robot, ws, max_retries=1)
    should_retry = await agent._handle_failure("goal", {})
    assert should_retry is True


@pytest.mark.asyncio
async def test_agent_observation_passed_between_turns():
    """Robot get_position() is called between turns."""
    positions: list[Position] = []

    class TrackingRobot(StubRobot):
        def __init__(self) -> None:
            super().__init__()
            self._call = 0

        async def get_position(self) -> Position:
            self._call += 1
            pos = Position(x=float(self._call))
            positions.append(pos)
            return pos

    class SucceedAfterTwo(AsyncAgent):
        def _goal_achieved(self, goal: str, obs: dict[str, Any]) -> bool:
            pos = obs.get("position", Position())
            return pos.x >= 2.0

    robot = TrackingRobot()
    ws = WorldStateStore()
    planner = DeterministicPlanner(plans=[[{"type": "observe"}]] * 5)
    agent = SucceedAfterTwo(planner, robot, ws, max_turns=5)
    result = await agent.run("goal")
    assert result["status"] == "success"
    assert len(positions) >= 2


# ---------------------------------------------------------------------------
# AsyncAgent parameter validation
# ---------------------------------------------------------------------------


def test_async_agent_init_defaults():
    """AsyncAgent initializes with correct defaults."""
    robot = StubRobot()
    ws = WorldStateStore()
    planner = ReactivePlanner()
    agent = AsyncAgent(planner, robot, ws)
    assert agent.max_turns == 20
    assert agent.action_timeout_sec == 30.0
    assert agent.max_retries == 3


def test_async_agent_init_custom_params():
    """AsyncAgent accepts custom parameters."""
    robot = StubRobot()
    ws = WorldStateStore()
    planner = ReactivePlanner()
    agent = AsyncAgent(planner, robot, ws, max_turns=5, action_timeout_sec=10.0, max_retries=2)
    assert agent.max_turns == 5
    assert agent.action_timeout_sec == 10.0
    assert agent.max_retries == 2


# ---------------------------------------------------------------------------
# AsyncAgent shutdown
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_agent_shutdown():
    """Agent.shutdown() calls robot.stop()."""
    stop_called = False

    class TrackingRobot(StubRobot):
        async def stop(self) -> None:
            nonlocal stop_called
            stop_called = True

    robot = TrackingRobot()
    ws = WorldStateStore()
    agent = AsyncAgent(ReactivePlanner(), robot, ws)
    await agent.shutdown()
    assert stop_called is True


# ---------------------------------------------------------------------------
# ReactivePlanner tests
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_reactive_planner_skill_matching():
    """ReactivePlanner matches goal keyword to skill function."""

    def move_skill(obs: dict[str, Any], ctx: dict[str, Any]) -> list[dict[str, Any]]:
        return [{"type": "move", "target": {"x": 1, "y": 1}}]

    planner = ReactivePlanner(skill_library={"move": move_skill})
    actions = await planner.plan("please move the robot", {}, {})
    assert len(actions) == 1
    assert actions[0]["type"] == "move"


@pytest.mark.asyncio
async def test_reactive_planner_no_match_returns_observe():
    """ReactivePlanner returns observe action when no skill matches."""
    planner = ReactivePlanner()
    actions = await planner.plan("do something unknown", {}, {})
    assert len(actions) == 1
    assert actions[0]["type"] == "observe"


@pytest.mark.asyncio
async def test_reactive_planner_empty_goal():
    """ReactivePlanner handles empty goal string."""
    planner = ReactivePlanner()
    actions = await planner.plan("", {}, {})
    assert len(actions) == 1
    assert actions[0]["type"] == "observe"

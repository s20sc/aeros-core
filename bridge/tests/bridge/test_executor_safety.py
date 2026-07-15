"""Tests for ExecutorBridge safety polling (A.5).

When RuntimeSafety blocks an action during a skill, the executor records a
`recovery_action` trace event with violation type counts. These tests pin
that behaviour with a fake robot whose get_safety_metrics() shape mirrors
SimulatedFrankaRobot.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pytest

from aeros.providers.types import GoalSpec, IntentContext, ProposedSkill, StructuredIntent
from bridge.app.aeros.executor_bridge import ExecutorBridge


@dataclass
class _FakeMetrics:
    total_actions: int
    blocked_actions: int
    violations_by_type: dict[str, int]


class _FakeRobot:
    """Robot stub with a controllable safety-metrics counter."""

    def __init__(self) -> None:
        self.metrics = _FakeMetrics(0, 0, {})

    def get_safety_metrics(self) -> _FakeMetrics:
        return self.metrics


class _PassThroughECM:
    """ECM that returns success and optionally bumps the robot's safety counter."""

    capabilities = ["test.cap"]

    def __init__(self, robot: _FakeRobot, *, increment_blocks: int = 0,
                 increment_violations: dict[str, int] | None = None) -> None:
        self._robot = robot
        self._delta_blocks = increment_blocks
        self._delta_violations = increment_violations or {}
        self.capability = "test.cap"

    async def execute(
        self,
        *,
        skill: ProposedSkill,
        world_state: dict[str, Any],
    ) -> dict[str, Any]:
        m = self._robot.metrics
        m.total_actions += 1
        m.blocked_actions += self._delta_blocks
        for t, n in self._delta_violations.items():
            m.violations_by_type[t] = m.violations_by_type.get(t, 0) + n
        return {"ok": True}


def _intent(skill_id: str = "test.cap") -> StructuredIntent:
    return StructuredIntent(
        planner_id="test",
        goal=GoalSpec(description="x", natural_language="x"),
        proposed_skills=[ProposedSkill(skill_id=skill_id, ecm_id="ecm")],
        context=IntentContext(),
    )


@pytest.mark.asyncio
async def test_no_safety_violation_no_recovery_event() -> None:
    """A clean run leaves the trace at one pass event — no recovery_action."""
    robot = _FakeRobot()
    ecm = _PassThroughECM(robot)
    executor = ExecutorBridge({"test.cap": ecm}, robot=robot)
    result = await executor.execute(_intent(), execution_id="e1")
    assert result.success is True
    types = [(e.stage, e.event_type) for e in result.trace]
    assert ("recovery", "recovery_action") not in types
    assert any(t == ("execution", "pass") for t in types)


@pytest.mark.asyncio
async def test_safety_block_emits_recovery_action() -> None:
    """A blocked action increments metrics → trace gains recovery_action event."""
    robot = _FakeRobot()
    ecm = _PassThroughECM(
        robot, increment_blocks=2, increment_violations={"forbidden_zone": 2},
    )
    executor = ExecutorBridge({"test.cap": ecm}, robot=robot)
    result = await executor.execute(_intent(), execution_id="e2")
    assert result.success is True

    recovery_events = [e for e in result.trace if e.stage == "recovery"]
    assert len(recovery_events) == 1
    evt = recovery_events[0]
    assert evt.event_type == "recovery_action"
    assert "forbidden_zone=2" in evt.metadata.get("violations", "")
    assert evt.metadata.get("blocked_actions") == "2"
    assert evt.metadata.get("level") == "L1"
    assert evt.metadata.get("action") == "safety_abort"


@pytest.mark.asyncio
async def test_multiple_violation_types_in_one_skill() -> None:
    """When a skill triggers more than one violation type, all surface."""
    robot = _FakeRobot()
    ecm = _PassThroughECM(
        robot,
        increment_blocks=3,
        increment_violations={"forbidden_zone": 2, "force_limit": 1},
    )
    executor = ExecutorBridge({"test.cap": ecm}, robot=robot)
    result = await executor.execute(_intent(), execution_id="e3")
    recovery = next(e for e in result.trace if e.stage == "recovery")
    violations = recovery.metadata["violations"]
    assert "forbidden_zone=2" in violations
    assert "force_limit=1" in violations


@pytest.mark.asyncio
async def test_executor_works_without_robot() -> None:
    """Backward compat — passing no robot must not crash safety polling."""
    # ECM that doesn't try to write robot.metrics.
    class _NoRobotECM:
        capabilities = ["test.cap"]

        async def execute(self, *, skill: ProposedSkill, world_state: dict[str, Any]) -> dict[str, Any]:
            return {"ok": True}

    executor = ExecutorBridge({"test.cap": _NoRobotECM()}, robot=None)
    result = await executor.execute(_intent(), execution_id="e4")
    assert result.success is True
    assert all(e.stage != "recovery" for e in result.trace)


@pytest.mark.asyncio
async def test_robot_without_safety_metrics_method_is_safe() -> None:
    """A Robot backend that doesn't expose get_safety_metrics is fine — no
    polling, no recovery_action."""
    class _DumbRobot:
        # No get_safety_metrics method at all.
        pass

    class _NoOpECM:
        capabilities = ["test.cap"]

        async def execute(self, *, skill: ProposedSkill, world_state: dict[str, Any]) -> dict[str, Any]:
            return {"ok": True}

    executor = ExecutorBridge({"test.cap": _NoOpECM()}, robot=_DumbRobot())
    result = await executor.execute(_intent(), execution_id="e5")
    assert result.success is True
    assert all(e.stage != "recovery" for e in result.trace)


@pytest.mark.asyncio
async def test_robot_get_safety_metrics_returns_none_is_safe() -> None:
    """SimulatedFrankaRobot returns None when no RuntimeSafety is attached."""
    class _RobotWithNoneMetrics:
        def get_safety_metrics(self) -> None:
            return None

    class _Increment(_PassThroughECM):
        pass

    robot = _RobotWithNoneMetrics()
    executor = ExecutorBridge(
        {"test.cap": _NoOpECM()  # type: ignore[name-defined]
         if False else _PassThroughECM(_FakeRobot(), increment_blocks=5)},
        robot=robot,
    )
    result = await executor.execute(_intent(), execution_id="e6")
    # No recovery event because the robot returned None — we can't know if a
    # violation occurred.
    assert all(e.stage != "recovery" for e in result.trace)

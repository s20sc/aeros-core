"""Regression tests for the CLI success path.

Verifies that common goal strings cause the agent to terminate with
``status == 'success'`` rather than ``max_turns_exceeded``.
"""

from __future__ import annotations

import pytest

from aeros.cli.main import _make_demo_skills, _run_agent
from aeros.runtime.robot import MockRobot
from aeros.runtime.world_state import WorldStateStore


@pytest.mark.asyncio
async def test_make_demo_skills_sets_goal_achieved() -> None:
    """Demo skills must set world_state goal_achieved to True when invoked."""
    world_state = WorldStateStore()
    skills = _make_demo_skills(world_state)
    assert len(skills) > 0, "skill library must not be empty"
    # Invoke the first skill and confirm the flag is set
    first_skill = next(iter(skills.values()))
    first_skill({}, {})
    assert world_state.get("goal_achieved") is True


@pytest.mark.asyncio
async def test_run_agent_make_dumplings_succeeds() -> None:
    """'make dumplings' goal should return status='success' within a few turns."""
    robot = MockRobot()
    result = await _run_agent("make dumplings", robot, max_turns=5)
    assert result.get("status") == "success", f"unexpected result: {result}"


@pytest.mark.asyncio
async def test_run_agent_move_succeeds() -> None:
    """'move to kitchen' goal should return status='success' within a few turns."""
    robot = MockRobot()
    result = await _run_agent("move to kitchen", robot, max_turns=5)
    assert result.get("status") == "success", f"unexpected result: {result}"


@pytest.mark.asyncio
async def test_run_agent_unknown_goal_uses_max_turns() -> None:
    """A completely unknown goal has no matching skill and exhausts turns."""
    robot = MockRobot()
    # Use a goal with no keyword that matches any skill in _make_demo_skills
    # (avoids substrings like "go" hidden inside longer words)
    result = await _run_agent("xyzzy frobulate thunk", robot, max_turns=3)
    assert result.get("status") == "max_turns_exceeded", f"unexpected result: {result}"

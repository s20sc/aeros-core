"""End-to-end integration tests for the AEROS system.

These tests exercise complete vertical slices of the stack without ROS 2,
using MockRobot and in-memory components only.
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import pytest

from aeros.core.agent import AsyncAgent
from aeros.core.planner import ReactivePlanner
from aeros.ecm.loader import ECMLoader
from aeros.ecm.registry import ECMRegistry
from aeros.ecm.sandbox import ECMSandbox, PermissionSet, SandboxConfig, SkillResult
from aeros.interfaces import (
    ECMBase,
    GraspResult,
    MoveResult,
    Position,
    ReleaseResult,
)
from aeros.runtime.robot import MockRobot, MockRobotConfig
from aeros.runtime.world_state import WorldStateStore

# ---------------------------------------------------------------------------
# Helpers and fixtures
# ---------------------------------------------------------------------------

ECM_LIBRARY_PATH = Path(__file__).parent.parent.parent / "ecm_library"


# ---------------------------------------------------------------------------
# Module-level skill functions (must be picklable for subprocess sandbox)
# ---------------------------------------------------------------------------


def _blocking_skill_for_timeout() -> dict[str, Any]:
    """A skill that sleeps indefinitely — used to exercise sandbox timeout."""
    import time  # noqa: PLC0415

    time.sleep(120)
    return {"done": True}


class GoalAchievingAgent(AsyncAgent):
    """Agent subclass that marks the goal achieved after a configurable number of turns."""

    def __init__(self, *args: Any, goal_turn: int = 1, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._goal_turn = goal_turn
        self._turn_count = 0

    def _goal_achieved(self, goal: str, observation: dict[str, Any]) -> bool:
        """Return True once _goal_turn turns have completed."""
        self._turn_count += 1
        return self._turn_count >= self._goal_turn


class DummyECM(ECMBase):
    """Minimal ECM implementation that records lifecycle transitions."""

    def __init__(self, ecm_id: str) -> None:
        self.ecm_id = ecm_id
        self.state: str = "new"

    def install(self) -> None:
        self.state = "installed"

    def activate(self) -> None:
        self.state = "active"

    def deactivate(self) -> None:
        self.state = "inactive"

    def uninstall(self) -> None:
        self.state = "uninstalled"


# ---------------------------------------------------------------------------
# Scenario 1: Mock mode full cycle
# ---------------------------------------------------------------------------


@pytest.mark.integration
@pytest.mark.asyncio
async def test_mock_mode_full_cycle() -> None:
    """Start AEROS with mock backend, execute a goal, verify completion.

    Constructs a minimal stack (MockRobot + WorldStateStore + ReactivePlanner)
    and runs the agent loop to completion. The GoalAchievingAgent subclass
    signals success after the first planning turn so the test finishes quickly.
    """
    robot = MockRobot()
    world_state = WorldStateStore()

    def move_skill(observation: dict[str, Any], context: dict[str, Any]) -> list[dict[str, Any]]:
        return [{"type": "move", "target": {"x": 1.0, "y": 0.0, "z": 0.5}}]

    planner = ReactivePlanner(skill_library={"move": move_skill})

    agent = GoalAchievingAgent(
        planner=planner,
        robot=robot,
        world_state=world_state,
        max_turns=5,
        action_timeout_sec=5.0,
        goal_turn=1,
    )

    result = await agent.run("move to target")

    assert result["status"] == "success", f"Expected success, got {result}"
    assert result["turns"] >= 1


# ---------------------------------------------------------------------------
# Scenario 2: ECM full lifecycle
# ---------------------------------------------------------------------------


@pytest.mark.integration
def test_ecm_full_lifecycle() -> None:
    """install -> activate -> execute -> deactivate -> uninstall via ECMRegistry.

    Exercises the complete ECM state machine and verifies the DummyECM
    transitions through each state in order.
    """
    registry = ECMRegistry()
    ecm = DummyECM("ecm-lifecycle-test")

    # install: register + call install()
    ecm.install()
    registry.register("ecm-lifecycle-test", ecm)
    assert ecm.state == "installed"
    assert registry.get("ecm-lifecycle-test") is ecm

    # activate
    registry.activate("ecm-lifecycle-test")
    assert ecm.state == "active"
    assert "ecm-lifecycle-test" in registry.list_active()

    # deactivate
    registry.deactivate("ecm-lifecycle-test")
    assert ecm.state == "inactive"
    assert "ecm-lifecycle-test" not in registry.list_active()

    # uninstall
    ecm.uninstall()
    assert ecm.state == "uninstalled"


# ---------------------------------------------------------------------------
# Scenario 3: ECM loader with real ecm_library
# ---------------------------------------------------------------------------


@pytest.mark.integration
def test_ecm_loader_real_library() -> None:
    """Load all ECMs from ecm_library/ and verify their structure.

    Each ECM must expose metadata (name, version, description) and a skills
    dictionary. The library contains 4 ECMs: pick_place, clean_table, dumpling,
    and unsafe.
    """
    loader = ECMLoader(ECM_LIBRARY_PATH)
    available = loader.list_ecms()
    assert len(available) >= 4, f"Expected at least 4 ECMs, found: {available}"

    for ecm_name in available:
        loaded = loader.load(ecm_name)

        # Top-level keys present
        assert "name" in loaded, f"{ecm_name}: missing 'name'"
        assert "metadata" in loaded, f"{ecm_name}: missing 'metadata'"
        assert "skills" in loaded, f"{ecm_name}: missing 'skills'"

        # Metadata has required fields
        meta = loaded["metadata"]
        assert "name" in meta, f"{ecm_name}: metadata missing 'name'"
        assert "version" in meta, f"{ecm_name}: metadata missing 'version'"
        assert "description" in meta, f"{ecm_name}: metadata missing 'description'"

        # Skills dict is present (may be empty for some ECMs)
        assert isinstance(loaded["skills"], dict), f"{ecm_name}: skills must be a dict"


# ---------------------------------------------------------------------------
# Scenario 4: Sandbox timeout does not crash agent
# ---------------------------------------------------------------------------


@pytest.mark.integration
@pytest.mark.asyncio
async def test_sandbox_timeout_does_not_crash_agent() -> None:
    """An ECM skill that times out returns SkillResult(success=False) and the agent continues.

    Uses sandbox_enabled=True so the real subprocess path is exercised. A skill
    that sleeps indefinitely is killed after the timeout window. The main process
    must remain alive and receive a failure result containing the word 'timeout'.
    """
    config = SandboxConfig(sandbox_enabled=True, max_cpu_time_sec=5.0)
    sandbox = ECMSandbox(config=config, ecm_id="timeout-test")

    permissions = PermissionSet(risk_level_max=3)

    result: SkillResult = await sandbox.execute_skill(
        skill_fn=_blocking_skill_for_timeout,
        args={},
        permissions=permissions,
        timeout=2.0,  # force timeout quickly
    )

    assert result.success is False, "Timed-out skill must report failure"
    assert result.error is not None
    assert "timeout" in result.error.lower(), (
        f"Error message should mention timeout, got: {result.error!r}"
    )

    # Verify the main process is still functional by creating a new sandbox
    control_sandbox = ECMSandbox(config=SandboxConfig(sandbox_enabled=False), ecm_id="control")
    control_result = await control_sandbox.execute_skill(
        skill_fn=lambda: {"ok": True},
        args={},
        permissions=permissions,
    )
    assert control_result.success is True


# ---------------------------------------------------------------------------
# Scenario 5: Concurrent ECM operations — no race conditions
# ---------------------------------------------------------------------------


@pytest.mark.integration
@pytest.mark.asyncio
async def test_concurrent_ecm_operations() -> None:
    """Multiple ECM operations run concurrently without race conditions.

    Registers and activates several ECMs concurrently using asyncio.gather.
    Deactivates them concurrently afterwards. Asserts that the registry reflects
    all expected active/inactive states with no corruption.
    """
    registry = ECMRegistry()
    ecm_ids = [f"concurrent-ecm-{i}" for i in range(5)]
    ecms = {ecm_id: DummyECM(ecm_id) for ecm_id in ecm_ids}

    # Pre-register all ECMs synchronously (registry is not async)
    for ecm_id, ecm in ecms.items():
        ecm.install()
        registry.register(ecm_id, ecm)

    async def activate_one(ecm_id: str) -> None:
        """Activate a single ECM, yielding control between operations."""
        await asyncio.sleep(0)
        registry.activate(ecm_id)
        await asyncio.sleep(0)

    # Activate all concurrently
    await asyncio.gather(*[activate_one(ecm_id) for ecm_id in ecm_ids])

    active = set(registry.list_active())
    assert active == set(ecm_ids), f"Expected all ECMs active, got: {active}"

    async def deactivate_one(ecm_id: str) -> None:
        """Deactivate a single ECM with interleaved yields."""
        await asyncio.sleep(0)
        registry.deactivate(ecm_id)
        await asyncio.sleep(0)

    # Deactivate all concurrently
    await asyncio.gather(*[deactivate_one(ecm_id) for ecm_id in ecm_ids])

    assert registry.list_active() == [], f"Expected no active ECMs, got: {registry.list_active()}"

    # Verify internal DummyECM states
    for ecm_id, ecm in ecms.items():
        assert ecm.state == "inactive", f"{ecm_id} should be inactive, got {ecm.state}"


# ---------------------------------------------------------------------------
# Scenario 6: Agent + Robot data type validation
# ---------------------------------------------------------------------------


@pytest.mark.integration
@pytest.mark.asyncio
async def test_agent_robot_data_types() -> None:
    """Agent correctly uses Position, MoveResult, GraspResult, ReleaseResult through the loop.

    Directly exercises MockRobot methods and validates that each returns the
    correct frozen dataclass with the expected field values.
    """
    robot = MockRobot(config=MockRobotConfig(success_rate=1.0))

    # move_to -> MoveResult
    target = Position(x=1.0, y=2.0, z=0.5)
    move_result = await robot.move_to(target)

    assert isinstance(move_result, MoveResult)
    assert move_result.success is True
    assert move_result.actual_position == target

    # grasp -> GraspResult
    grasp_result = await robot.grasp("apple")

    assert isinstance(grasp_result, GraspResult)
    assert grasp_result.success is True
    assert grasp_result.object_id == "apple"
    assert grasp_result.force_applied > 0.0

    # release -> ReleaseResult
    release_result = await robot.release()

    assert isinstance(release_result, ReleaseResult)
    assert release_result.success is True

    # get_position -> Position
    current_pos = await robot.get_position()

    assert isinstance(current_pos, Position)
    # After successful move_to, position should match the target
    assert current_pos.x == pytest.approx(1.0)
    assert current_pos.y == pytest.approx(2.0)
    assert current_pos.z == pytest.approx(0.5)

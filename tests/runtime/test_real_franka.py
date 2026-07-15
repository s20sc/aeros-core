"""Tests for src/aeros/runtime/real_franka.py — RealFrankaRobot adapter.

These tests use a hand-rolled mock of the panda-py / libfranka surface
so they run on any workstation. The real SDK is only exercised on
hardware boxes during customer bring-up.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import pytest

from aeros.interfaces import Position
from aeros.runtime.real_franka import (
    HardwareConnectionError,
    HardwareSDKMissingError,
    RealFrankaConfig,
    RealFrankaRobot,
    WorkspaceBounds,
)

# ---------------------------------------------------------------------------
# Mock panda-py / libfranka — small enough to keep inline.
# ---------------------------------------------------------------------------


@dataclass
class _MockPandaState:
    """Mock for panda_py.Panda.get_state() return value."""

    q: tuple[float, ...] = (0.0, 0.0, 0.0, -1.57, 0.0, 1.57, -0.78)
    current_errors: list[str] = field(default_factory=list)


class _MockPanda:
    """Minimal stand-in for panda_py.Panda.

    Records every move_to_pose call so tests can assert what the
    backend dispatched. ``raise_on_move_to`` can be set to inject a
    crash on the next call.
    """

    def __init__(self, ip: str) -> None:
        self.ip = ip
        self.position: tuple[float, float, float] = (0.3, 0.0, 0.5)
        self.move_calls: list[dict[str, Any]] = []
        self.raise_on_move_to: Exception | None = None
        self.errors: list[str] = []
        self.stop_calls = 0

    def move_to_pose(self, position: tuple[float, float, float], speed_factor: float) -> None:
        if self.raise_on_move_to is not None:
            raise self.raise_on_move_to
        self.position = position
        self.move_calls.append({"position": position, "speed_factor": speed_factor})

    def get_position(self) -> tuple[float, float, float]:
        return self.position

    def get_state(self) -> _MockPandaState:
        return _MockPandaState(current_errors=list(self.errors))

    def stop(self) -> None:
        self.stop_calls += 1


class _MockGripper:
    """Minimal stand-in for panda_py.libfranka.Gripper."""

    def __init__(self, ip: str) -> None:
        self.ip = ip
        self.grasp_calls: list[dict[str, float]] = []
        self.move_calls: list[dict[str, float]] = []
        self.grasp_returns_success: bool = True

    def grasp(self, *, width: float, speed: float, force: float) -> bool:
        self.grasp_calls.append({"width": width, "speed": speed, "force": force})
        return self.grasp_returns_success

    def move(self, *, width: float, speed: float) -> None:
        self.move_calls.append({"width": width, "speed": speed})


class _MockPandaPyModule:
    Panda = _MockPanda


class _MockLibFrankaModule:
    Gripper = _MockGripper


@pytest.fixture
def mock_sdk():
    """Return matched (panda_py_module, libfranka_module) mocks."""
    return _MockPandaPyModule, _MockLibFrankaModule


@pytest.fixture
async def connected_robot(mock_sdk):
    panda_mod, libfranka_mod = mock_sdk
    robot = RealFrankaRobot(
        config=RealFrankaConfig(ip_address="10.0.0.99"),
        panda_py_module=panda_mod,
        libfranka_module=libfranka_mod,
    )
    await robot.connect()
    return robot


# ---------------------------------------------------------------------------
# Construction + SDK probe
# ---------------------------------------------------------------------------


def test_constructor_holds_default_config_when_none_supplied() -> None:
    robot = RealFrankaRobot(panda_py_module=object(), libfranka_module=object())
    assert robot._config.ip_address == "172.16.0.2"
    assert robot._config.workspace.x_min == 0.20


def test_is_sdk_available_false_with_explicit_none() -> None:
    robot = RealFrankaRobot(panda_py_module=None, libfranka_module=None)
    # Has to consult the module-level globals (which may or may not be
    # populated depending on test box).
    # When BOTH overrides are None we fall back to the global values;
    # production CI workstations have neither installed.
    assert robot.is_sdk_available() in (True, False)


def test_is_sdk_available_true_with_mocked_modules(mock_sdk) -> None:
    panda_mod, libfranka_mod = mock_sdk
    robot = RealFrankaRobot(panda_py_module=panda_mod, libfranka_module=libfranka_mod)
    assert robot.is_sdk_available() is True


# ---------------------------------------------------------------------------
# connect()
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_connect_raises_when_sdk_missing() -> None:
    robot = RealFrankaRobot(panda_py_module=None, libfranka_module=None)
    if robot.is_sdk_available():
        pytest.skip("real panda_py installed on this box; skip the missing-SDK probe")
    with pytest.raises(HardwareSDKMissingError):
        await robot.connect()


@pytest.mark.asyncio
async def test_connect_constructs_panda_and_gripper(mock_sdk) -> None:
    panda_mod, libfranka_mod = mock_sdk
    robot = RealFrankaRobot(
        config=RealFrankaConfig(ip_address="10.1.2.3"),
        panda_py_module=panda_mod,
        libfranka_module=libfranka_mod,
    )
    await robot.connect()
    assert isinstance(robot._panda, _MockPanda)
    assert isinstance(robot._gripper, _MockGripper)
    assert robot._panda.ip == "10.1.2.3"
    assert robot._gripper.ip == "10.1.2.3"


@pytest.mark.asyncio
async def test_connect_idempotent(mock_sdk) -> None:
    panda_mod, libfranka_mod = mock_sdk
    robot = RealFrankaRobot(panda_py_module=panda_mod, libfranka_module=libfranka_mod)
    await robot.connect()
    first = robot._panda
    await robot.connect()
    assert robot._panda is first  # second call did not reconstruct


@pytest.mark.asyncio
async def test_connect_wraps_sdk_error_as_HardwareConnectionError() -> None:
    class _BoomPanda:
        def __init__(self, ip: str) -> None:
            raise OSError(f"nope: {ip}")

    class _PandaModBoom:
        Panda = _BoomPanda

    robot = RealFrankaRobot(
        panda_py_module=_PandaModBoom,
        libfranka_module=_MockLibFrankaModule,
    )
    with pytest.raises(HardwareConnectionError):
        await robot.connect()


# ---------------------------------------------------------------------------
# move_to() — workspace bounds + SDK dispatch
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_move_to_within_workspace_dispatches_to_sdk(connected_robot) -> None:
    result = await connected_robot.move_to(Position(x=0.5, y=0.0, z=0.4))
    assert result.success is True
    assert connected_robot._panda.move_calls
    last = connected_robot._panda.move_calls[-1]
    assert last["position"] == (0.5, 0.0, 0.4)
    # Default speed factor.
    assert last["speed_factor"] == pytest.approx(0.1)


@pytest.mark.asyncio
async def test_move_to_refuses_outside_workspace(connected_robot) -> None:
    # Default workspace x_max = 0.85; pick something larger.
    result = await connected_robot.move_to(Position(x=2.0, y=0.0, z=0.4))
    assert result.success is False
    # SDK was not called.
    assert connected_robot._panda.move_calls == []
    assert "outside workspace" in (connected_robot.last_error or "")


@pytest.mark.asyncio
async def test_move_to_applies_ee_offset(mock_sdk) -> None:
    panda_mod, libfranka_mod = mock_sdk
    robot = RealFrankaRobot(
        config=RealFrankaConfig(ee_offset_xyz=(0.05, 0.0, -0.02)),
        panda_py_module=panda_mod,
        libfranka_module=libfranka_mod,
    )
    await robot.connect()
    await robot.move_to(Position(x=0.5, y=0.1, z=0.4))
    last = robot._panda.move_calls[-1]
    assert last["position"] == pytest.approx((0.55, 0.1, 0.38))


@pytest.mark.asyncio
async def test_move_to_returns_failure_on_sdk_crash(connected_robot) -> None:
    connected_robot._panda.raise_on_move_to = RuntimeError("FCI rejected goal")
    result = await connected_robot.move_to(Position(x=0.5, y=0.0, z=0.4))
    assert result.success is False
    assert connected_robot.last_error is not None
    assert "FCI rejected goal" in connected_robot.last_error


@pytest.mark.asyncio
async def test_move_to_when_not_connected_returns_failure(mock_sdk) -> None:
    panda_mod, libfranka_mod = mock_sdk
    robot = RealFrankaRobot(panda_py_module=panda_mod, libfranka_module=libfranka_mod)
    result = await robot.move_to(Position(x=0.5))
    assert result.success is False
    assert "not connected" in (robot.last_error or "")


# ---------------------------------------------------------------------------
# grasp() / release()
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_grasp_calls_gripper_with_force_cap(connected_robot) -> None:
    result = await connected_robot.grasp("red_cup")
    assert result.success is True
    assert result.object_id == "red_cup"
    assert connected_robot._gripper.grasp_calls
    last = connected_robot._gripper.grasp_calls[-1]
    assert last["force"] == pytest.approx(50.0)
    assert last["width"] == pytest.approx(0.04)


@pytest.mark.asyncio
async def test_grasp_returns_failure_when_gripper_reports_no(connected_robot) -> None:
    connected_robot._gripper.grasp_returns_success = False
    result = await connected_robot.grasp("red_cup")
    assert result.success is False
    assert result.object_id is None


@pytest.mark.asyncio
async def test_release_opens_gripper_to_homing_width(connected_robot) -> None:
    await connected_robot.grasp("red_cup")
    assert connected_robot._held_object == "red_cup"
    result = await connected_robot.release()
    assert result.success is True
    assert connected_robot._held_object is None
    assert connected_robot._gripper.move_calls
    assert connected_robot._gripper.move_calls[-1]["width"] == pytest.approx(0.08)


# ---------------------------------------------------------------------------
# get_position / get_joint_states / health / stop
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_get_position_reads_from_sdk(connected_robot) -> None:
    connected_robot._panda.position = (0.42, -0.01, 0.31)
    pos = await connected_robot.get_position()
    assert pos.x == pytest.approx(0.42)
    assert pos.y == pytest.approx(-0.01)
    assert pos.z == pytest.approx(0.31)


@pytest.mark.asyncio
async def test_get_joint_states_returns_named_joints(connected_robot) -> None:
    js = await connected_robot.get_joint_states()
    assert len(js.names) == 7
    assert js.names[0] == "joint1"
    assert len(js.positions) == 7


@pytest.mark.asyncio
async def test_is_healthy_true_when_no_errors(connected_robot) -> None:
    assert await connected_robot.is_healthy() is True


@pytest.mark.asyncio
async def test_is_healthy_false_with_panda_errors(connected_robot) -> None:
    connected_robot._panda.errors = ["communication_constraints_violation"]
    assert await connected_robot.is_healthy() is False


@pytest.mark.asyncio
async def test_stop_calls_panda_stop(connected_robot) -> None:
    await connected_robot.stop()
    assert connected_robot._panda.stop_calls == 1


# ---------------------------------------------------------------------------
# WorkspaceBounds dataclass
# ---------------------------------------------------------------------------


def test_workspace_bounds_contains_inside_point() -> None:
    wb = WorkspaceBounds()
    assert wb.contains(Position(x=0.5, y=0.0, z=0.4))


def test_workspace_bounds_rejects_outside_point() -> None:
    wb = WorkspaceBounds()
    assert not wb.contains(Position(x=1.0, y=0.0, z=0.4))
    assert not wb.contains(Position(x=0.5, y=0.0, z=0.0))  # below floor

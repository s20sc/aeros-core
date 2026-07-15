"""Tests for MockRobot."""

import pytest

from aeros.interfaces import Position
from aeros.runtime.robot import MockRobot, MockRobotConfig


@pytest.mark.asyncio
async def test_mock_robot_initial_position():
    robot = MockRobot()
    pos = await robot.get_position()
    assert pos == Position()


@pytest.mark.asyncio
async def test_mock_robot_move_to():
    robot = MockRobot()
    target = Position(x=1.0, y=2.0, z=3.0)
    result = await robot.move_to(target)
    assert result.success is True
    assert result.actual_position == target


@pytest.mark.asyncio
async def test_mock_robot_grasp_and_release():
    robot = MockRobot()
    grasp = await robot.grasp("cup")
    assert grasp.success is True
    assert grasp.object_id == "cup"
    release = await robot.release()
    assert release.success is True


@pytest.mark.asyncio
async def test_mock_robot_is_healthy():
    robot = MockRobot()
    assert await robot.is_healthy() is True


@pytest.mark.asyncio
async def test_mock_robot_configurable_failure():
    robot = MockRobot(config=MockRobotConfig(success_rate=0.0, random_seed=42))
    result = await robot.move_to(Position(x=1.0))
    assert result.success is False

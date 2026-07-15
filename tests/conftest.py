"""Pytest configuration and fixtures."""

import pytest

from aeros.runtime.robot import MockRobot, MockRobotConfig
from aeros.runtime.world_state import WorldStateStore


@pytest.fixture
def mock_robot() -> MockRobot:
    return MockRobot()


@pytest.fixture
def world_state() -> WorldStateStore:
    return WorldStateStore()


@pytest.fixture
def failing_robot() -> MockRobot:
    """A MockRobot that always fails."""
    return MockRobot(config=MockRobotConfig(success_rate=0.0))

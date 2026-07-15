"""Tests for the RealRobot hardware backend.

Markers
-------
real_hardware : Tests that require a live ROS 2 environment.
                Skipped automatically when ROS 2 is not installed.
(no marker)   : Pure-Python tests that run in CI without ROS 2.
"""

from __future__ import annotations

import importlib

import pytest

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _ros2_available() -> bool:
    """Return True when rclpy can be imported (ROS 2 is installed)."""
    return importlib.util.find_spec("rclpy") is not None


# ---------------------------------------------------------------------------
# Import and config tests — always run (no ROS 2 needed)
# ---------------------------------------------------------------------------


def test_real_robot_imports():
    """RealRobot and RealRobotConfig can be imported without ROS 2 installed."""
    from aeros.runtime.real_robot import RealRobot, RealRobotConfig  # noqa: F401

    assert RealRobot is not None
    assert RealRobotConfig is not None


def test_real_robot_config_defaults():
    """RealRobotConfig carries conservative safety defaults."""
    from aeros.runtime.real_robot import RealRobotConfig

    config = RealRobotConfig()
    assert config.max_speed_fraction <= 0.5, "default speed fraction must be conservative"
    assert config.enable_estop is True, "e-stop must be enabled by default"
    assert config.joint_velocity_limit > 0, "joint velocity limit must be positive"
    assert config.gripper_force_limit > 0, "gripper force limit must be positive"
    assert config.nav2_timeout > 0, "nav2 timeout must be positive"
    assert config.grasp_timeout > 0, "grasp timeout must be positive"


def test_real_robot_config_is_frozen():
    """RealRobotConfig is a frozen dataclass (immutable)."""
    from aeros.runtime.real_robot import RealRobotConfig

    config = RealRobotConfig()
    with pytest.raises((AttributeError, TypeError)):
        config.max_speed_fraction = 0.9  # type: ignore[misc]


def test_real_robot_topics_defaults():
    """RealRobotTopics defaults match standard ROS 2 conventions."""
    from aeros.runtime.real_robot import RealRobotTopics

    topics = RealRobotTopics()
    assert topics.cmd_vel_topic == "/cmd_vel"
    assert topics.odom_topic == "/odom"
    assert topics.joint_states_topic == "/joint_states"
    assert topics.estop_topic == "/emergency_stop"


def test_real_robot_implements_robot_abc():
    """RealRobot is a concrete implementation of the Robot ABC."""
    from aeros.interfaces import Robot
    from aeros.runtime.real_robot import RealRobot

    assert issubclass(RealRobot, Robot)


def test_real_robot_no_ros2_raises():
    """RealRobot.start() raises a clear RuntimeError when ROS 2 is not available."""
    if _ros2_available():
        pytest.skip("ROS 2 is installed — cannot test the no-ROS 2 error path")

    from aeros.runtime.real_robot import RealRobot

    robot = RealRobot()
    with pytest.raises(RuntimeError, match="ROS 2 is not installed"):
        robot.start()


def test_real_robot_healthy_before_start():
    """RealRobot is not healthy before start() is called."""
    from aeros.runtime.real_robot import RealRobot

    robot = RealRobot()
    # _healthy is set to False in __init__; is_healthy() is async but we test the
    # internal flag directly since we cannot call start() without ROS 2.
    assert robot._healthy is False  # noqa: SLF001


def test_real_robot_custom_config():
    """RealRobot accepts and stores a custom RealRobotConfig."""
    from aeros.runtime.real_robot import RealRobot, RealRobotConfig

    config = RealRobotConfig(robot_type="test_bot", max_speed_fraction=0.1)
    robot = RealRobot(config)
    assert robot._config.robot_type == "test_bot"  # noqa: SLF001
    assert robot._config.max_speed_fraction == 0.1  # noqa: SLF001


def test_real_robot_node_none_before_start():
    """ROS 2 node handle is None before start() is called."""
    from aeros.runtime.real_robot import RealRobot

    robot = RealRobot()
    assert robot._node is None  # noqa: SLF001


# ---------------------------------------------------------------------------
# Live hardware tests — require ROS 2
# ---------------------------------------------------------------------------


@pytest.mark.real_hardware
@pytest.mark.skipif(not _ros2_available(), reason="ROS 2 not installed")
async def test_real_robot_start_stop():
    """RealRobot can start and shut down cleanly when ROS 2 is available."""
    from aeros.runtime.real_robot import RealRobot

    robot = RealRobot()
    try:
        robot.start()
        assert robot._node is not None  # noqa: SLF001
    finally:
        robot.shutdown()
        assert robot._node is None  # noqa: SLF001


@pytest.mark.real_hardware
@pytest.mark.skipif(not _ros2_available(), reason="ROS 2 not installed")
async def test_real_robot_get_position_returns_position():
    """get_position() returns a Position after startup."""
    from aeros.interfaces import Position
    from aeros.runtime.real_robot import RealRobot

    robot = RealRobot()
    try:
        robot.start()
        pos = await robot.get_position()
        assert isinstance(pos, Position)
    finally:
        robot.shutdown()


@pytest.mark.real_hardware
@pytest.mark.skipif(not _ros2_available(), reason="ROS 2 not installed")
async def test_real_robot_get_joint_states():
    """get_joint_states() returns a JointStates after startup."""
    from aeros.interfaces import JointStates
    from aeros.runtime.real_robot import RealRobot

    robot = RealRobot()
    try:
        robot.start()
        joints = await robot.get_joint_states()
        assert isinstance(joints, JointStates)
    finally:
        robot.shutdown()

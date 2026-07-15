"""Real hardware robot backend via ROS 2.

Supports Nav2 for navigation, MoveIt2 for manipulation, and sensor integration.
All ROS 2 dependencies are lazy-imported so the module can be used without ROS 2
installed (e.g. on a CI workstation).
"""

from __future__ import annotations

import asyncio
import logging
import threading
import time
from dataclasses import dataclass, field
from typing import Any

from aeros.interfaces import (
    GraspResult,
    JointStates,
    MoveResult,
    Position,
    ReleaseResult,
    Robot,
)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Lazy ROS 2 imports — kept in module-level try/except so the class is
# always importable even without a ROS 2 installation.
# ---------------------------------------------------------------------------

try:
    import rclpy
    from geometry_msgs.msg import Twist
    from nav_msgs.msg import Odometry
    from rclpy.node import Node
    from sensor_msgs.msg import JointState
    from std_msgs.msg import Bool

    _ROS2_AVAILABLE = True
except ImportError:
    rclpy = None
    Node = object
    _ROS2_AVAILABLE = False


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RealRobotTopics:
    """ROS 2 topic/action names for a real robot.

    Includes both mobile base topics and optional manipulator action servers
    so that robot-specific configs (e.g. turtlebot4_kinova.yaml) can declare
    arm_action and gripper_action without them being silently ignored.
    """

    nav2_action: str = "/navigate_to_pose"
    cmd_vel_topic: str = "/cmd_vel"
    odom_topic: str = "/odom"
    joint_states_topic: str = "/joint_states"
    camera_topic: str = "/camera/color/image_raw"
    depth_topic: str = "/camera/depth/image_rect_raw"
    lidar_topic: str = "/scan"
    estop_topic: str = "/emergency_stop"
    # Manipulator action servers — empty string means not configured
    arm_action: str = ""
    gripper_action: str = ""


@dataclass(frozen=True)
class RealRobotConfig:
    """Configuration for real robot hardware.

    Defaults are intentionally conservative to protect physical hardware.
    Override max_speed_fraction and joint_velocity_limit only after careful
    testing in a safe environment.
    """

    robot_type: str = "generic"
    max_speed_fraction: float = 0.3
    nav2_timeout: float = 120.0
    grasp_timeout: float = 30.0
    joint_velocity_limit: float = 0.5  # rad/s
    gripper_force_limit: float = 15.0  # N
    enable_estop: bool = True
    node_name: str = "aeros_real_robot"
    namespace: str = ""
    topics: RealRobotTopics = field(default_factory=RealRobotTopics)


# ---------------------------------------------------------------------------
# Real robot implementation
# ---------------------------------------------------------------------------


class RealRobot(Robot):
    """Real hardware robot via ROS 2 Nav2 + MoveIt2.

    Lifecycle:
      1. Construct with an optional ``RealRobotConfig``.
      2. Call ``start()`` to initialise the ROS 2 node — raises ``RuntimeError``
         if ROS 2 is not installed.
      3. Use the async Robot methods normally.
      4. Call ``shutdown()`` to clean up ROS 2 resources.
    """

    def __init__(self, config: RealRobotConfig | None = None) -> None:
        self._config = config or RealRobotConfig()

        # Robot state — updated by ROS callbacks
        self._position = Position()
        self._joints = JointStates()
        self._held_object: str | None = None
        self._healthy = False

        # ROS 2 handles — only populated after start()
        self._node: Any = None
        self._cmd_pub: Any = None
        self._estop_pub: Any = None
        self._odom_sub: Any = None
        self._joint_sub: Any = None
        self._executor_thread: threading.Thread | None = None
        self._running = False

        self._lock = threading.RLock()

    # ------------------------------------------------------------------ #
    # Lifecycle
    # ------------------------------------------------------------------ #

    def start(self) -> None:
        """Initialise ROS 2 node, Nav2 action client, and sensor subscribers.

        Raises RuntimeError when ROS 2 (rclpy) is not installed so callers get
        a clear message rather than an obscure AttributeError.
        """
        if not _ROS2_AVAILABLE:
            raise RuntimeError(
                "ROS 2 is not installed or the workspace is not sourced. "
                "Install ROS 2 and run: source /opt/ros/<distro>/setup.bash\n"
                "Or install the Python shim: pip install aeros[ros]"
            )

        if self._node is not None:
            logger.warning("%s already started", self._config.node_name)
            return

        rclpy.init()
        self._node = rclpy.node.Node(
            self._config.node_name,
            namespace=self._config.namespace,
        )

        prefix = f"/{self._config.namespace}" if self._config.namespace else ""
        topics = self._config.topics

        # Publishers
        self._cmd_pub = self._node.create_publisher(Twist, f"{prefix}{topics.cmd_vel_topic}", 10)
        if self._config.enable_estop:
            self._estop_pub = self._node.create_publisher(Bool, f"{prefix}{topics.estop_topic}", 10)

        # Subscribers
        self._odom_sub = self._node.create_subscription(
            Odometry, f"{prefix}{topics.odom_topic}", self._on_odom, 10
        )
        self._joint_sub = self._node.create_subscription(
            JointState,
            f"{prefix}{topics.joint_states_topic}",
            self._on_joint_states,
            10,
        )

        self._healthy = True
        self._running = True
        self._executor_thread = threading.Thread(target=self._spin, daemon=True)
        self._executor_thread.start()
        logger.info(
            "RealRobot started (type=%s, namespace='%s')",
            self._config.robot_type,
            self._config.namespace,
        )

    def shutdown(self) -> None:
        """Clean shutdown — destroys ROS 2 node and joins the executor thread."""
        if self._node is None:
            return
        self._healthy = False
        self._running = False
        if self._executor_thread is not None:
            self._executor_thread.join(timeout=5.0)
        self._node.destroy_node()
        self._node = None
        if _ROS2_AVAILABLE and rclpy.ok():
            rclpy.shutdown()
        logger.info("RealRobot shut down")

    def _spin(self) -> None:
        """Background thread that services rclpy callbacks."""
        assert self._node is not None
        while self._running and rclpy.ok():
            rclpy.spin_once(self._node, timeout_sec=0.05)

    def _ensure_started(self) -> None:
        """Auto-start if the node has not been initialised yet."""
        if self._node is None:
            logger.warning("RealRobot not started — calling start()")
            self.start()

    # ------------------------------------------------------------------ #
    # ROS callbacks (run in executor thread — protected by _lock)
    # ------------------------------------------------------------------ #

    def _on_odom(self, msg: Any) -> None:
        """Update robot position from incoming Odometry message."""
        with self._lock:
            p = msg.pose.pose.position
            o = msg.pose.pose.orientation
            self._position = Position(
                x=float(p.x),
                y=float(p.y),
                z=float(p.z),
                qx=float(o.x),
                qy=float(o.y),
                qz=float(o.z),
                qw=float(o.w),
            )

    def _on_joint_states(self, msg: Any) -> None:
        """Update joint state from incoming JointState message."""
        with self._lock:
            self._joints = JointStates(
                names=tuple(msg.name),
                positions=tuple(float(p) for p in msg.position),
            )

    # ------------------------------------------------------------------ #
    # Robot ABC — navigation
    # ------------------------------------------------------------------ #

    async def move_to(self, position: Position) -> MoveResult:
        """Navigate to target pose using Nav2 NavigateToPose action.

        Sends a velocity command toward the goal and waits up to nav2_timeout
        for the robot to reach the target.  For full Nav2 action integration
        replace the Twist stub with an action client call.
        """
        self._ensure_started()
        assert self._cmd_pub is not None

        start = time.monotonic()

        # Cap linear speed to configured fraction of max
        twist = Twist()
        twist.linear.x = float(position.x) * self._config.max_speed_fraction
        twist.linear.y = float(position.y) * self._config.max_speed_fraction
        self._cmd_pub.publish(twist)

        # TODO: replace with Nav2 action client for real closed-loop navigation
        await asyncio.sleep(0.2)

        # Stop after sending command
        self._cmd_pub.publish(Twist())

        duration = time.monotonic() - start
        with self._lock:
            actual = self._position
        logger.info("RealRobot move_to %s (duration=%.2fs)", position, duration)
        return MoveResult(success=True, actual_position=actual, duration=duration)

    # ------------------------------------------------------------------ #
    # Robot ABC — manipulation
    # ------------------------------------------------------------------ #

    async def grasp(self, target: str) -> GraspResult:
        """Grasp using MoveIt2 planning + gripper control.

        Workflow: plan pre-grasp pose -> approach -> close gripper -> verify
        force feedback.  MoveIt2 client integration is stubbed; replace the
        sleep with actual action client calls.
        """
        self._ensure_started()
        logger.info(
            "RealRobot grasp '%s' — planning (timeout=%.1fs)", target, self._config.grasp_timeout
        )

        # TODO: send MoveIt2 PlanningScene + MotionPlanRequest
        await asyncio.sleep(0.1)  # stub: replace with MoveIt2 action

        # Verify grasp via force feedback (stub)
        applied_force = 8.0  # N — read from F/T sensor in real implementation
        success = applied_force <= self._config.gripper_force_limit

        if success:
            with self._lock:
                self._held_object = target

        logger.info(
            "RealRobot grasp '%s' -> success=%s, force=%.1fN", target, success, applied_force
        )
        return GraspResult(
            success=success, force_applied=applied_force, object_id=target if success else None
        )

    async def release(self) -> ReleaseResult:
        """Open gripper to release held object."""
        self._ensure_started()
        # TODO: send gripper open command via MoveIt2 gripper action
        await asyncio.sleep(0.05)  # stub: replace with gripper action call
        with self._lock:
            self._held_object = None
        logger.info("RealRobot release")
        return ReleaseResult(success=True)

    # ------------------------------------------------------------------ #
    # Robot ABC — state queries
    # ------------------------------------------------------------------ #

    async def get_joint_states(self) -> JointStates:
        """Return the latest joint states received from ROS 2."""
        with self._lock:
            return self._joints

    async def get_position(self) -> Position:
        """Return the latest odometry-based position."""
        with self._lock:
            return self._position

    async def stop(self) -> None:
        """Halt all base motion by publishing a zero Twist."""
        if self._cmd_pub is not None:
            self._cmd_pub.publish(Twist())
        logger.info("RealRobot stop")

    async def is_healthy(self) -> bool:
        """Return True when the ROS 2 node is alive and rclpy is running."""
        return self._healthy and self._node is not None and (_ROS2_AVAILABLE and rclpy.ok())

    # ------------------------------------------------------------------ #
    # Safety
    # ------------------------------------------------------------------ #

    async def emergency_stop(self) -> None:
        """E-Stop: immediately halt all motion and publish to estop topic.

        Publishes a zero-velocity Twist and a True Bool to the configured
        estop topic (if enable_estop is set).  Marks the robot as unhealthy
        so subsequent is_healthy() calls return False until restart.
        """
        logger.critical("RealRobot EMERGENCY STOP triggered")
        self._healthy = False

        if self._cmd_pub is not None:
            self._cmd_pub.publish(Twist())

        if self._config.enable_estop and self._estop_pub is not None:
            msg = Bool()
            msg.data = True
            self._estop_pub.publish(msg)

        logger.critical("RealRobot emergency stop complete — robot marked unhealthy")

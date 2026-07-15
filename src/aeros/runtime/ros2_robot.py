"""ROS 2 robot adapter — implements Robot ABC via rclpy.

Publishes geometry_msgs/Twist to /cmd_vel and subscribes to /odom
(nav_msgs/Odometry).  Robot state is updated on each odom callback,
keeping all public methods thread-safe via a reentrant lock.

Both the simulation (Gazebo) and a physical robot expose the same
topics, so swapping between them is a pure configuration change.
"""

from __future__ import annotations

import asyncio
import logging
import threading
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

# Lazy import so the module can still be imported on a workstation
# that has no ROS 2 install (e.g. CI without ROS).
try:
    import rclpy
    from geometry_msgs.msg import Twist
    from nav_msgs.msg import Odometry
    from rclpy.node import Node
except ImportError:  # pragma: no cover
    rclpy = None  # ROS 2 not available in this environment
    Node = object  # ROS 2 not available in this environment


class ROS2Robot(Robot):
    """Robot ABC adapter for ROS 2-driven robots (real or Gazebo).

    Parameters
    ----------
    namespace:
        ROS namespace for this robot (default "").  Sets the prefix for
        topic names: /<namespace>/cmd_vel, /<namespace>/odom.
    node_name:
        rclpy node name (default "aeros_ros2_robot").
    """

    def __init__(
        self,
        namespace: str = "",
        node_name: str = "aeros_ros2_robot",
    ) -> None:
        if rclpy is None:
            raise RuntimeError(
                "ROS 2 is not installed or ament_python is not sourced. Cannot use ROS2Robot."
            )

        self._namespace = namespace
        self._node_name = node_name

        # Internal state (updated from odom)
        self._position = Position()
        self._joints = JointStates()
        self._held_object: str | None = None

        self._lock = threading.RLock()
        self._node: Node | None = None
        self._cmd_pub: Any = None
        self._odom_sub: Any = None
        self._executor_thread: threading.Thread | None = None
        self._running = False

    # ------------------------------------------------------------------ #
    # Lifecycle
    # ------------------------------------------------------------------ #

    def start(self) -> None:
        """Spin up rclpy, create node + publishers/subscribers."""
        if self._node is not None:
            logger.warning("%s already started", self._node_name)
            return

        rclpy.init()
        self._node = rclpy.node.Node(self._node_name, namespace=self._namespace)

        prefix = f"/{self._namespace}" if self._namespace else ""

        self._cmd_pub = self._node.create_publisher(Twist, f"{prefix}/cmd_vel", qos_profile=10)
        self._odom_sub = self._node.create_subscription(
            Odometry, f"{prefix}/odom", self._on_odom, qos_profile=10
        )

        self._running = True
        self._executor_thread = threading.Thread(target=self._spin, daemon=True)
        self._executor_thread.start()
        logger.info("ROS2Robot started (namespace='%s')", self._namespace)

    def _spin(self) -> None:
        assert self._node is not None
        while self._running and rclpy.ok():
            rclpy.spin_once(self._node, timeout_sec=0.05)

    def shutdown(self) -> None:
        """Shut down rclpy.  After this the instance is unusable."""
        if self._node is None:
            return
        self._running = False
        if self._executor_thread is not None:
            self._executor_thread.join(timeout=5.0)
        self._node.destroy_node()
        self._node = None
        if rclpy.ok():
            rclpy.shutdown()
        logger.info("ROS2Robot shut down")

    def _ensure_started(self) -> None:
        if self._node is None:
            logger.warning("ROS2Robot not started — auto-starting")
            self.start()

    # ------------------------------------------------------------------ #
    # ROS callbacks
    # ------------------------------------------------------------------ #

    def _on_odom(self, msg: Odometry) -> None:  # Odometry from ROS 2 (not available in CI)
        """Update internal state from an incoming Odometry message."""
        with self._lock:
            p = msg.pose.pose.position
            o = msg.pose.pose.orientation
            self._position = Position(
                x=p.x,
                y=p.y,
                z=p.z,
                qx=o.x,
                qy=o.y,
                qz=o.z,
                qw=o.w,
            )

    # ------------------------------------------------------------------ #
    # Robot ABC implementation
    # ------------------------------------------------------------------ #

    async def move_to(self, position: Position) -> MoveResult:
        self._ensure_started()
        assert self._cmd_pub is not None

        twist = Twist()
        twist.linear.x = position.x
        twist.linear.y = position.y
        twist.linear.z = position.z
        self._cmd_pub.publish(twist)

        # TODO: integrate Nav2 for real navigation; for now just publish Twist
        await asyncio.sleep(0.1)
        with self._lock:
            return MoveResult(success=True, actual_position=self._position)

    async def grasp(self, target: str) -> GraspResult:
        # TODO: integrate MoveIt 2 for real grasp planning
        self._held_object = target
        logger.info("ROS2Robot grasp '%s' (stub)", target)
        return GraspResult(success=True, force_applied=0.0, object_id=target)

    async def release(self) -> ReleaseResult:
        self._held_object = None
        logger.info("ROS2Robot release (stub)")
        return ReleaseResult(success=True)

    async def get_joint_states(self) -> JointStates:
        with self._lock:
            return self._joints

    async def get_position(self) -> Position:
        with self._lock:
            return self._position

    async def stop(self) -> None:
        self._ensure_started()
        assert self._cmd_pub is not None
        self._cmd_pub.publish(Twist())
        logger.info("ROS2Robot stop")

    async def is_healthy(self) -> bool:
        return self._node is not None and rclpy.ok()

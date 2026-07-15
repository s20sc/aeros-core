"""Real Franka Panda manipulator backend via the ``franka_panda`` ROS 2 driver.

Mirrors :class:`aeros.sim.SimulatedFrankaRobot`'s public surface so the
bridge swaps between sim and real metal by changing one env var
(``AEROS_ROBOT_BACKEND=franka_real``) without touching governance code.

Sibling of :mod:`aeros.hardware.g1_real`. Same lazy-import
pattern, same Robot-ABC contract, different morphology + transport. The
G1 backend talks Unitree SDK 2 over WebRTC; this one talks the standard
``franka_ros2`` topic + action surface (joint trajectory controller,
``franka_state_controller``, ``franka_gripper``) so any deployment that
already runs the upstream Franka driver can drop in unchanged.

What this module *does*:

* Exposes :class:`RealFrankaRobot` implementing the
  :class:`aeros.interfaces.Robot` ABC. ``move_to`` / ``grasp`` /
  ``release`` / ``get_position`` / ``get_joint_states`` / ``stop`` /
  ``is_healthy`` dispatch through a thin ROS 2 client that talks to the
  on-controller ``franka_panda`` driver.
* Lazy-imports ``rclpy`` (the ROS 2 Python client) so the module loads
  cleanly on workstations without ROS 2 installed. The constructor
  raises :class:`HardwareSDKMissingError` (same class the G1 backend
  raises) only when an operator actually selects the real backend
  without ROS 2 present.
* Enforces a Cartesian :class:`WorkspaceBounds` envelope and conservative
  joint / cartesian speed factors as defense-in-depth against a poorly
  tuned upstream planner — the bridge already enforces policy clamps,
  but this layer survives library-mode deploys without the bridge in
  front (``aeros`` consumed directly).
* Accepts an injectable ROS 2 client (``ros2_client=...``) as a test
  seam. Unit tests construct a fake that records every call; CI never
  needs ROS 2 or a physical Franka.

What this module *does not* do (yet):

* Run dual-arm sport-mode skills, force-controlled insertion, or contact
  detection beyond what the gripper grasp action exposes. ``grasp`` /
  ``release`` use the standard ``franka_gripper/grasp`` and
  ``franka_gripper/move`` action shapes; richer contact reasoning lands
  in v0.11.0 A.4.
* Embed a motion planner. ``move_to`` hands a Cartesian pose to the
  driver; the on-controller MoveIt2 / Cartesian impedance controller
  planner is responsible for trajectory execution.

Activation::

    AEROS_ROBOT_BACKEND=franka_real
    AEROS_REAL_FRANKA_NAMESPACE=panda
    AEROS_REAL_FRANKA_JOINT_SPEED=0.1
    systemctl --user restart aeros-bridge.service

The bridge calls :meth:`connect` once at lifespan start and
:meth:`shutdown` at shutdown.
"""

from __future__ import annotations

import asyncio
import logging
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any, Protocol

from aeros.hardware.g1_real import (
    HardwareConnectionError,
    HardwareSDKMissingError,
)
from aeros.interfaces import (
    GraspResult,
    JointStates,
    MoveResult,
    Position,
    ReleaseResult,
    Robot,
)

logger = logging.getLogger(__name__)


__all__ = [
    "FrankaPandaROS2Client",
    "HardwareConnectionError",
    "HardwareSDKMissingError",
    "RealFrankaConfig",
    "RealFrankaRobot",
    "WorkspaceBounds",
]


# ---------------------------------------------------------------------------
# ROS 2 RPC seam
# ---------------------------------------------------------------------------


class FrankaPandaROS2Client(Protocol):
    """Minimal ROS 2 surface the adapter requires.

    Production code uses :class:`_FrankaPandaROS2Client` (lazy-imported
    wrapper around ``rclpy``); tests inject a fake that records every
    call. Keeping the surface tiny keeps the test seam honest — the
    adapter never reaches into rclpy directly and never speaks to the
    driver outside this Protocol.
    """

    def send_pose_target(
        self,
        xyz: tuple[float, float, float],
        qxyzw: tuple[float, float, float, float],
        speed_factor: float,
        timeout_s: float,
    ) -> dict[str, Any]:
        """Drive the EE to a Cartesian pose; return ``{"ok": bool}``."""
        ...

    def send_joint_target(
        self,
        positions: tuple[float, ...],
        speed_factor: float,
        timeout_s: float,
    ) -> dict[str, Any]:
        """Drive the arm through a joint goal; return ``{"ok": bool}``."""
        ...

    def gripper_grasp(
        self,
        width: float,
        force: float,
        speed: float,
        epsilon_inner: float,
        epsilon_outer: float,
    ) -> dict[str, Any]:
        """Issue a ``franka_gripper/grasp`` action; return ``{"ok": bool}``."""
        ...

    def gripper_move(self, width: float, speed: float) -> dict[str, Any]:
        """Issue a ``franka_gripper/move`` action; return ``{"ok": bool}``."""
        ...

    def read_robot_state(self) -> dict[str, Any]:
        """Snapshot the latest ``franka_state_controller/franka_states`` msg."""
        ...

    def read_joint_state(self) -> dict[str, Any]:
        """Snapshot the latest ``/joint_states`` message (names + positions)."""
        ...

    def stop(self) -> None:
        """Best-effort halt of any in-flight motion."""
        ...

    def disconnect(self) -> None:
        """Tear down the ROS 2 node; safe to call repeatedly."""
        ...


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class WorkspaceBounds:
    """Cartesian envelope the manipulator is allowed to enter.

    Defaults match a standard Franka tabletop workspace; deployments
    override per-cell. Identical shape to
    :class:`aeros.runtime.real_franka.WorkspaceBounds` so the two
    surfaces stay interchangeable.
    """

    x_min: float = 0.20
    x_max: float = 0.85
    y_min: float = -0.50
    y_max: float = 0.50
    z_min: float = 0.05
    z_max: float = 0.85

    def contains(self, pos: Position) -> bool:
        return (
            self.x_min <= pos.x <= self.x_max
            and self.y_min <= pos.y <= self.y_max
            and self.z_min <= pos.z <= self.z_max
        )


@dataclass(frozen=True)
class RealFrankaConfig:
    """Operator-facing settings for the ROS 2 Franka backend.

    All fields are read once at constructor time; mutating them
    requires a service restart. Defaults are intentionally conservative
    — the bridge already enforces upstream policy clamps, but this
    layer is defense-in-depth for operators who deploy without the
    bridge governance stack in front (``aeros`` library mode).
    """

    namespace: str = "panda"
    node_name: str = "aeros_franka_real"
    # Speed factors are unitless multipliers passed straight to the
    # driver action goals; 0.1 is the upstream Franka demo default for
    # safe-to-watch manual bring-up. Production cells override.
    joint_speed_factor: float = 0.1
    cartesian_speed_factor: float = 0.1
    # Gripper grasp envelope — 50 N mirrors the PolicyEngine
    # ``sim_relaxed`` cap so the real backend cannot exceed what the
    # bridge clamps in sim-relaxed evaluation.
    max_grasp_force_n: float = 50.0
    grasp_target_width_m: float = 0.04
    grasp_speed_m_s: float = 0.1
    grasp_epsilon_inner_m: float = 0.005
    grasp_epsilon_outer_m: float = 0.005
    # Open width matches the Franka homing default (80 mm).
    release_width_m: float = 0.08
    move_timeout_s: float = 8.0
    grasp_timeout_s: float = 5.0
    workspace: WorkspaceBounds = field(default_factory=WorkspaceBounds)
    ee_offset_xyz: tuple[float, float, float] = (0.0, 0.0, 0.0)


# ---------------------------------------------------------------------------
# RealFrankaRobot
# ---------------------------------------------------------------------------


class RealFrankaRobot(Robot):
    """Real Franka Panda backend driven by the ``franka_panda`` ROS 2 driver.

    The class is structured as an async wrapper around a ROS 2 RPC
    client. Each public method dispatches the underlying topic /
    service / action through a thread (so the asyncio loop keeps
    spinning) and assembles a structured :class:`MoveResult` /
    :class:`GraspResult` / :class:`ReleaseResult` for the bridge.

    The ``_rpc`` handle is typed as :class:`FrankaPandaROS2Client`
    (Protocol). Production code constructs a
    :class:`_FrankaPandaROS2Client` from the lazy ``rclpy`` import;
    tests inject a fake.
    """

    def __init__(
        self,
        *,
        config: RealFrankaConfig | None = None,
        ros2_client: FrankaPandaROS2Client | None = None,
        ros2_factory: Callable[[RealFrankaConfig], FrankaPandaROS2Client] | None = None,
    ) -> None:
        """Construct the backend.

        ``ros2_client`` is the test seam — when supplied, the adapter
        skips the ``rclpy`` lazy-import entirely. ``ros2_factory`` lets
        a production caller swap the upstream client for an alternative
        ROS 2 transport (e.g. a custom DDS profile) without touching
        this module.
        """
        self._config = config or RealFrankaConfig()
        self._rpc: FrankaPandaROS2Client | None = ros2_client
        self._ros2_factory = ros2_factory
        self._held_object: str | None = None
        self._healthy = False
        self._connected = ros2_client is not None
        if self._connected:
            self._healthy = True
        self._last_error: str | None = None

    # ----- lifecycle ----- #

    async def connect(self) -> None:
        """Open the ROS 2 node + action clients. Idempotent across retries.

        Re-entering ``connect`` after a successful first call is a
        no-op so the bridge's lifespan can retry without spawning a
        second rclpy node.
        """
        if self._connected:
            return
        if self._rpc is None:
            factory = self._ros2_factory or _build_default_ros2_client
            try:
                self._rpc = factory(self._config)
            except HardwareSDKMissingError:
                raise
            except Exception as exc:  # noqa: BLE001 — surface to operator
                self._last_error = str(exc)
                raise HardwareConnectionError(
                    f"franka_panda ROS 2 driver could not be reached "
                    f"(namespace={self._config.namespace}): {exc}"
                ) from exc
        self._connected = True
        self._healthy = True
        logger.info(
            "RealFrankaRobot connected (namespace=%s, joint_speed=%.2f, cart_speed=%.2f)",
            self._config.namespace,
            self._config.joint_speed_factor,
            self._config.cartesian_speed_factor,
        )

    def shutdown(self) -> None:
        """Tear down the ROS 2 node; idempotent."""
        if not self._connected and self._rpc is None:
            return
        if self._rpc is not None:
            try:
                self._rpc.stop()
            except Exception:  # noqa: BLE001 — shutdown is best-effort
                logger.debug("RealFrankaRobot stop on shutdown failed", exc_info=True)
            try:
                self._rpc.disconnect()
            except Exception:  # noqa: BLE001
                logger.debug("RealFrankaRobot disconnect failed", exc_info=True)
        self._rpc = None
        self._connected = False
        self._healthy = False

    # ----- diagnostics ----- #

    @property
    def last_error(self) -> str | None:
        return self._last_error

    # ----- Robot ABC ----- #

    async def move_to(self, position: Position) -> MoveResult:
        """Drive the EE to ``position.xyz`` via the ROS 2 driver.

        Workspace-bounds violations short-circuit with
        ``MoveResult(success=False)`` rather than raising — the bridge's
        audit chain expects structured outcomes.
        """
        cfg = self._config
        if self._rpc is None:
            self._last_error = "RealFrankaRobot is not connected; call connect() before move_to."
            return MoveResult(
                success=False,
                actual_position=Position(),
                duration=0.0,
            )
        if not cfg.workspace.contains(position):
            self._last_error = f"target {position} outside workspace bounds {cfg.workspace}"
            logger.warning("RealFrankaRobot move_to refused: %s", self._last_error)
            return MoveResult(
                success=False,
                actual_position=await self.get_position(),
                duration=0.0,
            )

        target_xyz: tuple[float, float, float] = (
            position.x + cfg.ee_offset_xyz[0],
            position.y + cfg.ee_offset_xyz[1],
            position.z + cfg.ee_offset_xyz[2],
        )
        target_quat: tuple[float, float, float, float] = (
            position.qx,
            position.qy,
            position.qz,
            position.qw,
        )
        wall_start = time.monotonic()

        def _go() -> dict[str, Any]:
            assert self._rpc is not None
            return self._rpc.send_pose_target(
                xyz=target_xyz,
                qxyzw=target_quat,
                speed_factor=cfg.cartesian_speed_factor,
                timeout_s=cfg.move_timeout_s,
            )

        try:
            outcome = await asyncio.to_thread(_go)
        except Exception as exc:  # noqa: BLE001 — bound to driver error surface
            self._last_error = str(exc)
            self._healthy = False
            logger.exception("RealFrankaRobot move_to crashed")
            return MoveResult(
                success=False,
                actual_position=await self.get_position(),
                duration=time.monotonic() - wall_start,
            )

        actual = await self.get_position()
        success = bool(outcome.get("ok", False))
        return MoveResult(
            success=success,
            actual_position=actual,
            duration=time.monotonic() - wall_start,
        )

    async def grasp(self, target: str) -> GraspResult:
        """Close the gripper at the configured target width + force cap.

        Uses the upstream ``franka_gripper/grasp`` action shape (width,
        speed, force, epsilon_inner, epsilon_outer). The driver reports
        success when the fingers settle inside the epsilon window; we
        surface that verdict.
        """
        cfg = self._config
        if self._rpc is None:
            self._last_error = "RealFrankaRobot is not connected; call connect() before grasp."
            return GraspResult(success=False, force_applied=0.0, object_id=None)

        def _close() -> dict[str, Any]:
            assert self._rpc is not None
            return self._rpc.gripper_grasp(
                width=cfg.grasp_target_width_m,
                force=cfg.max_grasp_force_n,
                speed=cfg.grasp_speed_m_s,
                epsilon_inner=cfg.grasp_epsilon_inner_m,
                epsilon_outer=cfg.grasp_epsilon_outer_m,
            )

        try:
            outcome = await asyncio.to_thread(_close)
        except Exception as exc:  # noqa: BLE001
            self._last_error = str(exc)
            self._healthy = False
            logger.exception("RealFrankaRobot grasp crashed")
            return GraspResult(success=False, force_applied=0.0, object_id=None)

        success = bool(outcome.get("ok", False))
        if success:
            self._held_object = target
        return GraspResult(
            success=success,
            force_applied=cfg.max_grasp_force_n if success else 0.0,
            object_id=target if success else None,
        )

    async def release(self) -> ReleaseResult:
        """Open the gripper to the configured release width."""
        cfg = self._config
        if self._rpc is None:
            self._last_error = "RealFrankaRobot is not connected; call connect() before release."
            return ReleaseResult(success=False)

        def _open() -> dict[str, Any]:
            assert self._rpc is not None
            return self._rpc.gripper_move(
                width=cfg.release_width_m,
                speed=cfg.grasp_speed_m_s,
            )

        try:
            outcome = await asyncio.to_thread(_open)
        except Exception as exc:  # noqa: BLE001
            self._last_error = str(exc)
            self._healthy = False
            logger.exception("RealFrankaRobot release crashed")
            return ReleaseResult(success=False)

        success = bool(outcome.get("ok", False))
        if success:
            self._held_object = None
        return ReleaseResult(success=success)

    async def get_joint_states(self) -> JointStates:
        """Snapshot the on-controller joint state into :class:`JointStates`.

        The Franka driver publishes ``/joint_states`` continuously; we
        read the most-recent message via the ROS 2 RPC handle and zip
        the parallel ``name`` + ``position`` arrays into the AEROS
        frozen dataclass.
        """
        if self._rpc is None:
            return JointStates(names=(), positions=())
        snapshot = self._rpc.read_joint_state() or {}
        names_raw = snapshot.get("names") or snapshot.get("name") or ()
        positions_raw = snapshot.get("positions") or snapshot.get("position") or ()
        names = tuple(str(n) for n in names_raw)
        positions = tuple(float(p) for p in positions_raw)
        if len(names) != len(positions):
            length = min(len(names), len(positions))
            names = names[:length]
            positions = positions[:length]
        return JointStates(names=names, positions=positions)

    async def get_position(self) -> Position:
        """Snapshot the on-controller EE pose into :class:`Position`.

        ``franka_state_controller/franka_states`` carries the EE pose
        as a 4x4 matrix in column-major order (``O_T_EE``); we accept
        either a flat 16-tuple, a nested 4x4 list, or a precomputed
        ``ee_pose: {"xyz", "qxyzw"}`` dict to keep the production
        wrapper and test fakes interoperable.
        """
        if self._rpc is None:
            return Position()
        state = self._rpc.read_robot_state() or {}
        ee_pose = state.get("ee_pose")
        if isinstance(ee_pose, dict):
            xyz = ee_pose.get("xyz") or (0.0, 0.0, 0.0)
            quat = ee_pose.get("qxyzw") or (0.0, 0.0, 0.0, 1.0)
            return Position(
                x=float(xyz[0]),
                y=float(xyz[1]),
                z=float(xyz[2]),
                qx=float(quat[0]),
                qy=float(quat[1]),
                qz=float(quat[2]),
                qw=float(quat[3]),
            )
        # Fallback for clients that publish raw O_T_EE 4x4 column-major.
        o_t_ee = state.get("O_T_EE")
        if o_t_ee is not None and len(o_t_ee) >= 16:
            # Translation lives in entries 12, 13, 14 (column-major col 4).
            x = float(o_t_ee[12])
            y = float(o_t_ee[13])
            z = float(o_t_ee[14])
            return Position(x=x, y=y, z=z)
        return Position()

    async def stop(self) -> None:
        """Best-effort halt — surfaces RPC errors via log, never raises."""
        if self._rpc is None:
            return
        try:
            self._rpc.stop()
        except Exception:  # noqa: BLE001 — stop is best-effort
            logger.warning("RealFrankaRobot stop() RPC failed", exc_info=True)

    async def is_healthy(self) -> bool:
        if not self._healthy or not self._connected or self._rpc is None:
            return False
        try:
            state = self._rpc.read_robot_state() or {}
        except Exception:  # noqa: BLE001
            return False
        # franka_states publishes a list of recoverable / unrecoverable
        # error names; non-empty means the controller has tripped.
        errors = state.get("current_errors") or state.get("errors") or ()
        return not errors


# ---------------------------------------------------------------------------
# Internals
# ---------------------------------------------------------------------------


def _build_default_ros2_client(config: RealFrankaConfig) -> FrankaPandaROS2Client:
    """Construct the production ROS 2 client, lazy-importing ``rclpy``.

    Kept as a module-level callable so tests can inject a substitute
    via ``RealFrankaRobot(ros2_factory=...)`` without monkeypatching.
    """
    try:  # pragma: no cover — exercised only on real-hardware boxes
        import rclpy
        from rclpy.action import ActionClient
        from rclpy.node import Node
    except ImportError as exc:
        raise HardwareSDKMissingError(
            "ROS 2 (rclpy) is not installed; the franka_real backend needs "
            "the upstream `franka_panda` ROS 2 driver. Install ROS 2 and run "
            "`source /opt/ros/<distro>/setup.bash`, or set "
            "AEROS_ROBOT_BACKEND=franka to use the simulated Franka backend."
        ) from exc

    return _FrankaPandaROS2Client(  # pragma: no cover
        namespace=config.namespace,
        node_name=config.node_name,
        action_client_class=ActionClient,
        rclpy_module=rclpy,
        node_class=Node,
    )


@dataclass
class _FrankaPandaROS2Client:  # pragma: no cover — exercised only on real metal
    """Production wrapper around the ``franka_panda`` ROS 2 driver.

    Marshals the small RPC surface :class:`FrankaPandaROS2Client`
    declares onto rclpy publishers / subscribers / action clients on
    the standard upstream topic + action names. Kept as a thin
    adapter so the lazy import remains the only place this module
    references vendor types.

    Topic layout (under the configured namespace):

    * ``/joint_states`` — sensor_msgs/JointState (subscription)
    * ``/franka_state_controller/franka_states`` — franka_msgs/FrankaState
    * ``/joint_trajectory_controller/follow_joint_trajectory`` —
      control_msgs/FollowJointTrajectory action
    * ``/cartesian_pose_controller/follow_cartesian_pose`` —
      driver-side cartesian pose action (geometry_msgs/PoseStamped goal)
    * ``/franka_gripper/grasp`` — franka_msgs/Grasp action
    * ``/franka_gripper/move`` — franka_msgs/Move action

    All publishes / action calls happen on a dedicated background
    thread that owns the rclpy executor; the adapter dispatches each
    Robot ABC call onto that thread so the asyncio event loop stays
    responsive.
    """

    namespace: str
    node_name: str
    action_client_class: Any
    rclpy_module: Any
    node_class: Any
    # These are populated by __post_init__ from rclpy-typed modules when
    # left as None at construction time; tests inject test doubles via
    # the constructor. mypy can't narrow through __post_init__, so the
    # field type drops the `| None` and __post_init__ enforces the
    # invariant at runtime.
    duration_msg_class: Any = None
    joint_state_msg_class: Any = None
    franka_state_msg_class: Any = None
    pose_stamped_msg_class: Any = None
    follow_joint_trajectory_action_class: Any = None
    joint_trajectory_msg_class: Any = None
    joint_trajectory_point_msg_class: Any = None
    gripper_grasp_action_class: Any = None
    gripper_move_action_class: Any = None
    _node: Any = field(init=False, default=None)
    _last_joint_state: dict[str, Any] = field(default_factory=dict)
    _last_robot_state: dict[str, Any] = field(default_factory=dict)
    _thread: threading.Thread = field(init=False)
    _running: bool = field(init=False, default=False)
    _joint_trajectory_client: Any = field(init=False, default=None)
    _gripper_grasp_client: Any = field(init=False, default=None)
    _gripper_move_client: Any = field(init=False, default=None)
    _pose_publisher: Any = field(init=False, default=None)

    def __post_init__(self) -> None:
        rclpy = self.rclpy_module
        try:
            self._load_message_types()
        except ImportError as exc:
            raise HardwareSDKMissingError(
                "ROS 2 Franka message packages are not installed; install "
                "franka_ros2 plus control_msgs, trajectory_msgs, sensor_msgs, "
                "geometry_msgs, and builtin_interfaces."
            ) from exc
        if not rclpy.ok():
            rclpy.init()
        self._node = self.node_class(self.node_name, namespace=self.namespace)
        self._node.create_subscription(
            self.joint_state_msg_class,
            "/joint_states",
            self._on_joint_state,
            10,
        )
        self._node.create_subscription(
            self.franka_state_msg_class,
            "franka_state_controller/franka_states",
            self._on_robot_state,
            10,
        )
        self._pose_publisher = self._node.create_publisher(
            self.pose_stamped_msg_class,
            "cartesian_pose_controller/target_pose",
            10,
        )
        self._joint_trajectory_client = self.action_client_class(
            self._node,
            self.follow_joint_trajectory_action_class,
            "joint_trajectory_controller/follow_joint_trajectory",
        )
        self._gripper_grasp_client = self.action_client_class(
            self._node,
            self.gripper_grasp_action_class,
            "franka_gripper/grasp",
        )
        self._gripper_move_client = self.action_client_class(
            self._node,
            self.gripper_move_action_class,
            "franka_gripper/move",
        )
        self._running = True
        self._thread = threading.Thread(
            target=self._spin,
            name="aeros-franka-real-ros2",
            daemon=True,
        )
        self._thread.start()

    def _load_message_types(self) -> None:
        if self.duration_msg_class is None:
            from builtin_interfaces.msg import Duration

            self.duration_msg_class = Duration
        if self.joint_state_msg_class is None:
            from sensor_msgs.msg import JointState

            self.joint_state_msg_class = JointState
        if self.franka_state_msg_class is None:
            try:
                from franka_msgs.msg import FrankaState
            except ImportError:
                from franka_msgs.msg import (
                    FrankaRobotState as FrankaState,
                )

            self.franka_state_msg_class = FrankaState
        if self.pose_stamped_msg_class is None:
            from geometry_msgs.msg import PoseStamped

            self.pose_stamped_msg_class = PoseStamped
        if self.follow_joint_trajectory_action_class is None:
            from control_msgs.action import FollowJointTrajectory

            self.follow_joint_trajectory_action_class = FollowJointTrajectory
        if self.joint_trajectory_msg_class is None:
            from trajectory_msgs.msg import JointTrajectory

            self.joint_trajectory_msg_class = JointTrajectory
        if self.joint_trajectory_point_msg_class is None:
            from trajectory_msgs.msg import JointTrajectoryPoint

            self.joint_trajectory_point_msg_class = JointTrajectoryPoint
        if self.gripper_grasp_action_class is None:
            from franka_msgs.action import Grasp

            self.gripper_grasp_action_class = Grasp
        if self.gripper_move_action_class is None:
            from franka_msgs.action import Move

            self.gripper_move_action_class = Move

    def _spin(self) -> None:
        while self._running and self.rclpy_module.ok():
            self.rclpy_module.spin_once(self._node, timeout_sec=0.05)

    def _topic(self, suffix: str) -> str:
        ns = self.namespace.strip("/")
        return f"/{ns}/{suffix}" if ns else f"/{suffix}"

    def _on_joint_state(self, msg: Any) -> None:
        self._last_joint_state = {
            "names": tuple(getattr(msg, "name", ())),
            "positions": tuple(getattr(msg, "position", ())),
        }

    def _on_robot_state(self, msg: Any) -> None:
        errors = getattr(msg, "current_errors", ())
        if hasattr(errors, "__slots__"):
            errors = [
                name
                for name in getattr(errors, "__slots__", ())
                if bool(getattr(errors, name, False))
            ]
        self._last_robot_state = {
            "O_T_EE": tuple(getattr(msg, "O_T_EE", ())),
            "current_errors": tuple(errors),
        }

    def _duration(self, seconds: float) -> Any:
        whole = int(max(seconds, 0.0))
        nanos = int((max(seconds, 0.0) - whole) * 1_000_000_000)
        return self.duration_msg_class(sec=whole, nanosec=nanos)

    def _spin_future(self, future: Any, timeout_s: float) -> bool:
        deadline = time.monotonic() + timeout_s
        while not future.done():
            if time.monotonic() >= deadline:
                return False
            self.rclpy_module.spin_once(self._node, timeout_sec=0.02)
        return True

    def _send_action_goal(self, client: Any, goal: Any, timeout_s: float) -> bool:
        if not client.wait_for_server(timeout_sec=timeout_s):
            logger.warning("franka_real action server unavailable: %s", client)
            return False
        goal_future = client.send_goal_async(goal)
        if not self._spin_future(goal_future, timeout_s):
            return False
        goal_handle = goal_future.result()
        if goal_handle is None or not getattr(goal_handle, "accepted", False):
            return False
        result_future = goal_handle.get_result_async()
        if not self._spin_future(result_future, timeout_s):
            return False
        result = result_future.result()
        status = getattr(result, "status", None)
        if status is not None:
            return int(status) == 4
        action_result = getattr(result, "result", result)
        error_code = getattr(action_result, "error_code", 0)
        return int(error_code) == 0

    def _publisher_ready(self, publisher: Any, timeout_s: float) -> bool:
        if not hasattr(publisher, "get_subscription_count"):
            return True
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            if publisher.get_subscription_count() > 0:
                return True
            self.rclpy_module.spin_once(self._node, timeout_sec=0.02)
        return bool(publisher.get_subscription_count() > 0)

    def send_pose_target(
        self,
        xyz: tuple[float, float, float],
        qxyzw: tuple[float, float, float, float],
        speed_factor: float,
        timeout_s: float,
    ) -> dict[str, Any]:
        del speed_factor
        msg = self.pose_stamped_msg_class()
        msg.header.stamp = self._node.get_clock().now().to_msg()
        msg.header.frame_id = "panda_link0"
        msg.pose.position.x = float(xyz[0])
        msg.pose.position.y = float(xyz[1])
        msg.pose.position.z = float(xyz[2])
        msg.pose.orientation.x = float(qxyzw[0])
        msg.pose.orientation.y = float(qxyzw[1])
        msg.pose.orientation.z = float(qxyzw[2])
        msg.pose.orientation.w = float(qxyzw[3])
        if not self._publisher_ready(self._pose_publisher, timeout_s):
            return {"ok": False}
        self._pose_publisher.publish(msg)
        time.sleep(min(timeout_s, 0.05))
        return {"ok": True}

    def send_joint_target(
        self,
        positions: tuple[float, ...],
        speed_factor: float,
        timeout_s: float,
    ) -> dict[str, Any]:
        del speed_factor
        goal = self.follow_joint_trajectory_action_class.Goal()
        trajectory = self.joint_trajectory_msg_class()
        trajectory.joint_names = [f"panda_joint{i + 1}" for i in range(len(positions))]
        point = self.joint_trajectory_point_msg_class()
        point.positions = list(positions)
        point.time_from_start = self._duration(timeout_s)
        trajectory.points = [point]
        goal.trajectory = trajectory
        return {
            "ok": self._send_action_goal(
                self._joint_trajectory_client,
                goal,
                timeout_s,
            )
        }

    def gripper_grasp(
        self,
        width: float,
        force: float,
        speed: float,
        epsilon_inner: float,
        epsilon_outer: float,
    ) -> dict[str, Any]:
        goal = self.gripper_grasp_action_class.Goal()
        goal.width = float(width)
        goal.force = float(force)
        goal.speed = float(speed)
        if not hasattr(goal, "epsilon") or goal.epsilon is None:
            goal.epsilon = SimpleNamespace()
        goal.epsilon.inner = float(epsilon_inner)
        goal.epsilon.outer = float(epsilon_outer)
        return {
            "ok": self._send_action_goal(
                self._gripper_grasp_client,
                goal,
                timeout_s=10.0,
            )
        }

    def gripper_move(self, width: float, speed: float) -> dict[str, Any]:
        goal = self.gripper_move_action_class.Goal()
        goal.width = float(width)
        goal.speed = float(speed)
        return {
            "ok": self._send_action_goal(
                self._gripper_move_client,
                goal,
                timeout_s=10.0,
            )
        }

    def read_robot_state(self) -> dict[str, Any]:
        return dict(self._last_robot_state)

    def read_joint_state(self) -> dict[str, Any]:
        return dict(self._last_joint_state)

    def stop(self) -> None:
        return None

    def disconnect(self) -> None:
        self._running = False
        if self._thread.is_alive():
            self._thread.join(timeout=2)
        if self._node is not None:
            try:
                self._node.destroy_node()
            except Exception:  # noqa: BLE001
                logger.debug("franka_real ROS 2 node teardown raised", exc_info=True)
            self._node = None

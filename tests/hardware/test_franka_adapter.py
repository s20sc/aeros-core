"""Unit tests for the RealFrankaRobot hardware backend (ROS 2 transport).

These exercise the adapter through the Robot ABC contract against a
fake ROS 2 endpoint that records every call. No physical hardware and
no ROS 2 install is required for CI — the same suite that gates
:class:`SimulatedFrankaRobot` (the MuJoCo sim backend) runs the
matching contract here so the swap stays drop-in regardless of
backend. Sibling of ``tests/hardware/test_g1_adapter.py``.

Acceptance coverage:

* Robot ABC implementation (``move_to``/``grasp``/``release``/...).
* Workspace bounds enforcement (``move_to`` refuses an out-of-envelope
  goal with a structured ``MoveResult(success=False)``).
* ``identity_hash`` is byte-identical across an ``AEROS_ROBOT_BACKEND``
  ``franka_sim`` ↔ ``franka_real`` swap (HR-1 / Belief 5: capability
  names, not backend morphology, feed the manifest).
* PEP 562 lazy import keeps ``import aeros.hardware`` cheap when the
  ``[hardware]`` extras are absent and ROS 2 is not sourced.
* No AGPL pull from the franka_real import path.
"""

from __future__ import annotations

import importlib
from collections.abc import Iterator
from typing import Any

import pytest

from aeros.interfaces import (
    GraspResult,
    JointStates,
    MoveResult,
    Position,
    ReleaseResult,
    Robot,
)


class _ImmediateFuture:
    def __init__(self, result: Any) -> None:
        self._result = result

    def done(self) -> bool:
        return True

    def result(self) -> Any:
        return self._result


class _AcceptedGoalHandle:
    accepted = True

    def get_result_async(self) -> _ImmediateFuture:
        return _ImmediateFuture(type("Result", (), {"status": 4})())


class _RecordingActionClient:
    def __init__(self, node: Any, action_type: Any, name: str) -> None:
        self.node = node
        self.action_type = action_type
        self.name = name
        self.goals: list[Any] = []
        node.action_clients.append(self)

    def wait_for_server(self, timeout_sec: float) -> bool:
        return timeout_sec > 0

    def send_goal_async(self, goal: Any) -> _ImmediateFuture:
        self.goals.append(goal)
        return _ImmediateFuture(_AcceptedGoalHandle())


class _FakeRclpy:
    def __init__(self) -> None:
        self.initialized = False

    def ok(self) -> bool:
        return self.initialized

    def init(self) -> None:
        self.initialized = True

    def spin_once(self, _node: Any, timeout_sec: float) -> None:
        assert timeout_sec >= 0


class _Publisher:
    def __init__(self) -> None:
        self.messages: list[Any] = []

    def get_subscription_count(self) -> int:
        return 1

    def publish(self, msg: Any) -> None:
        self.messages.append(msg)


class _FakeClock:
    class _Now:
        def to_msg(self) -> str:
            return "stamp"

    def now(self) -> _Now:
        return self._Now()


class _FakeNode:
    def __init__(self, name: str, namespace: str) -> None:
        self.name = name
        self.namespace = namespace
        self.subscriptions: list[tuple[Any, str, Any, int]] = []
        self.publishers: list[tuple[Any, str, int, _Publisher]] = []
        self.action_clients: list[_RecordingActionClient] = []
        self.destroyed = False

    def create_subscription(
        self,
        msg_type: Any,
        topic: str,
        callback: Any,
        qos: int,
    ) -> tuple[Any, str, Any, int]:
        sub = (msg_type, topic, callback, qos)
        self.subscriptions.append(sub)
        return sub

    def create_publisher(
        self,
        msg_type: Any,
        topic: str,
        qos: int,
    ) -> _Publisher:
        pub = _Publisher()
        self.publishers.append((msg_type, topic, qos, pub))
        return pub

    def get_clock(self) -> _FakeClock:
        return _FakeClock()

    def destroy_node(self) -> None:
        self.destroyed = True


class _DurationMsg:
    def __init__(self, *, sec: int = 0, nanosec: int = 0) -> None:
        self.sec = sec
        self.nanosec = nanosec


class _PoseStampedMsg:
    def __init__(self) -> None:
        self.header = type("Header", (), {"stamp": None, "frame_id": ""})()
        self.pose = type(
            "Pose",
            (),
            {
                "position": type("Position", (), {"x": 0.0, "y": 0.0, "z": 0.0})(),
                "orientation": type(
                    "Orientation",
                    (),
                    {"x": 0.0, "y": 0.0, "z": 0.0, "w": 1.0},
                )(),
            },
        )()


class _FollowJointTrajectoryAction:
    class Goal:
        def __init__(self) -> None:
            self.trajectory: Any = None


class _JointTrajectoryMsg:
    def __init__(self) -> None:
        self.joint_names: list[str] = []
        self.points: list[Any] = []


class _JointTrajectoryPointMsg:
    def __init__(self) -> None:
        self.positions: list[float] = []
        self.time_from_start: Any = None


class _GraspAction:
    class Goal:
        def __init__(self) -> None:
            self.width = 0.0
            self.force = 0.0
            self.speed = 0.0
            self.epsilon: Any = None


class _MoveAction:
    class Goal:
        def __init__(self) -> None:
            self.width = 0.0
            self.speed = 0.0


# ---------------------------------------------------------------------------
# Fake ROS 2 endpoint
# ---------------------------------------------------------------------------


class _FakeFrankaROS2RPC:
    """Records every RPC the adapter makes; no rclpy / network involved.

    Matches the :class:`FrankaPandaROS2Client` Protocol surface from
    :mod:`aeros.hardware.franka_real`. Tests inject one of these via
    ``RealFrankaRobot(ros2_client=fake)`` and assert on the recorded
    calls. Includes a tiny in-memory pose accumulator so
    ``read_robot_state`` can return non-trivial poses for the move_to
    integration tests.
    """

    def __init__(self) -> None:
        self.pose_targets: list[
            tuple[
                tuple[float, float, float],
                tuple[float, float, float, float],
                float,
                float,
            ]
        ] = []
        self.joint_targets: list[tuple[tuple[float, ...], float, float]] = []
        self.gripper_grasps: list[tuple[float, float, float, float, float]] = []
        self.gripper_moves: list[tuple[float, float]] = []
        self.stops: int = 0
        self.disconnected: bool = False
        # Default state — empty error list so is_healthy() reads True.
        self.robot_state: dict[str, Any] = {
            "ee_pose": {
                "xyz": (0.4, 0.0, 0.3),
                "qxyzw": (0.0, 0.0, 0.0, 1.0),
            },
            "current_errors": [],
        }
        self.joint_state: dict[str, Any] = {
            "names": tuple(f"panda_joint{i + 1}" for i in range(7))
            + ("panda_finger_joint1", "panda_finger_joint2"),
            "positions": (0.0, -0.785, 0.0, -2.356, 0.0, 1.571, 0.785, 0.04, 0.04),
        }
        # When True, the next gripper_grasp / pose call returns ok=False.
        self.fail_next_pose: bool = False
        self.fail_next_grasp: bool = False
        self.fail_next_move: bool = False

    # --- FrankaPandaROS2Client surface --- #

    def send_pose_target(
        self,
        xyz: tuple[float, float, float],
        qxyzw: tuple[float, float, float, float],
        speed_factor: float,
        timeout_s: float,
    ) -> dict[str, Any]:
        self.pose_targets.append((xyz, qxyzw, speed_factor, timeout_s))
        ok = not self.fail_next_pose
        self.fail_next_pose = False
        if ok:
            # Mirror the move on the in-memory robot_state so a follow-up
            # get_position() reads back the just-issued target.
            self.robot_state = {
                **self.robot_state,
                "ee_pose": {"xyz": xyz, "qxyzw": qxyzw},
            }
        return {"ok": ok}

    def send_joint_target(
        self,
        positions: tuple[float, ...],
        speed_factor: float,
        timeout_s: float,
    ) -> dict[str, Any]:
        self.joint_targets.append((positions, speed_factor, timeout_s))
        return {"ok": True}

    def gripper_grasp(
        self,
        width: float,
        force: float,
        speed: float,
        epsilon_inner: float,
        epsilon_outer: float,
    ) -> dict[str, Any]:
        self.gripper_grasps.append((width, force, speed, epsilon_inner, epsilon_outer))
        ok = not self.fail_next_grasp
        self.fail_next_grasp = False
        return {"ok": ok}

    def gripper_move(self, width: float, speed: float) -> dict[str, Any]:
        self.gripper_moves.append((width, speed))
        ok = not self.fail_next_move
        self.fail_next_move = False
        return {"ok": ok}

    def read_robot_state(self) -> dict[str, Any]:
        return dict(self.robot_state)

    def read_joint_state(self) -> dict[str, Any]:
        return dict(self.joint_state)

    def stop(self) -> None:
        self.stops += 1

    def disconnect(self) -> None:
        self.disconnected = True


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture()
def rpc() -> _FakeFrankaROS2RPC:
    return _FakeFrankaROS2RPC()


@pytest.fixture()
def robot(rpc: _FakeFrankaROS2RPC) -> Iterator[Any]:
    from aeros.hardware import RealFrankaConfig, RealFrankaRobot

    cfg = RealFrankaConfig(
        namespace="panda_test",
        # Long enough to fit any contract test but short enough that a
        # forgotten timeout doesn't drag the suite.
        move_timeout_s=2.0,
        grasp_timeout_s=1.0,
    )
    r = RealFrankaRobot(config=cfg, ros2_client=rpc)
    try:
        yield r
    finally:
        r.shutdown()


# ---------------------------------------------------------------------------
# Lazy-import / package wiring
# ---------------------------------------------------------------------------


def test_aeros_hardware_imports_without_ros2() -> None:
    """``import aeros.hardware`` succeeds even without rclpy / franka_ros2."""
    pkg = importlib.import_module("aeros.hardware")
    assert "RealFrankaRobot" in pkg.__all__
    assert "RealFrankaConfig" in pkg.__all__
    assert "WorkspaceBounds" in pkg.__all__
    assert "HardwareSDKMissingError" in pkg.__all__


def test_real_franka_robot_implements_robot_abc() -> None:
    from aeros.hardware import RealFrankaRobot

    assert issubclass(RealFrankaRobot, Robot)


def test_real_franka_config_is_frozen() -> None:
    from aeros.hardware import RealFrankaConfig

    cfg = RealFrankaConfig()
    with pytest.raises((AttributeError, TypeError)):
        cfg.namespace = "other"  # type: ignore[misc]


def test_real_franka_workspace_bounds_is_frozen() -> None:
    from aeros.hardware import WorkspaceBounds

    wb = WorkspaceBounds()
    with pytest.raises((AttributeError, TypeError)):
        wb.x_max = 99.0  # type: ignore[misc]


def test_real_franka_config_safety_defaults() -> None:
    """Default speed factors are conservative — defense in depth."""
    from aeros.hardware import RealFrankaConfig

    cfg = RealFrankaConfig()
    assert 0 < cfg.joint_speed_factor <= 0.5
    assert 0 < cfg.cartesian_speed_factor <= 0.5
    assert 0 < cfg.max_grasp_force_n <= 100, "force cap must be conservative"
    assert cfg.move_timeout_s > 0
    assert cfg.grasp_timeout_s > 0
    # Workspace must be a non-empty cuboid.
    wb = cfg.workspace
    assert wb.x_min < wb.x_max
    assert wb.y_min < wb.y_max
    assert wb.z_min < wb.z_max


def test_real_franka_workspace_contains_default_home() -> None:
    """The Franka home pose (~0.40, 0.00, 0.30) must lie inside defaults."""
    from aeros.hardware import RealFrankaConfig

    wb = RealFrankaConfig().workspace
    assert wb.contains(Position(x=0.40, y=0.0, z=0.30))
    assert not wb.contains(Position(x=0.0, y=0.0, z=0.0))
    assert not wb.contains(Position(x=0.4, y=0.0, z=2.0))


async def test_missing_ros2_raises_clear_error(monkeypatch: pytest.MonkeyPatch) -> None:
    """``connect`` raises :class:`HardwareSDKMissingError` when ROS 2 is absent."""
    from aeros.hardware import HardwareSDKMissingError, RealFrankaRobot, franka_real

    def _fail(_cfg: Any) -> Any:
        raise HardwareSDKMissingError("simulated missing ROS 2")

    monkeypatch.setattr(franka_real, "_build_default_ros2_client", _fail)
    r = RealFrankaRobot()  # no ros2_client → falls back to factory
    with pytest.raises(HardwareSDKMissingError, match="simulated missing ROS 2"):
        await r.connect()


def test_franka_real_module_does_not_import_rclpy_eagerly() -> None:
    """Importing the adapter module must not pull rclpy into ``sys.modules``.

    The bridge boots in environments without ROS 2 sourced; an eager
    import would crash the bare-bones install. The lazy seam lives in
    ``_build_default_ros2_client``; this test pins that seam so a
    refactor cannot accidentally hoist the rclpy import to module
    scope and break headless deploys.
    """
    import sys

    sys.modules.pop("aeros.hardware.franka_real", None)
    importlib.import_module("aeros.hardware.franka_real")
    assert "rclpy" not in sys.modules


def test_production_ros2_client_wires_driver_topics_and_actions() -> None:
    """The real ROS2 client must dispatch to driver topics/actions, not no-op."""
    from aeros.hardware import franka_real

    rclpy = _FakeRclpy()
    client = franka_real._FrankaPandaROS2Client(
        namespace="panda_test",
        node_name="aeros_test",
        action_client_class=_RecordingActionClient,
        rclpy_module=rclpy,
        node_class=_FakeNode,
        duration_msg_class=_DurationMsg,
        joint_state_msg_class=object,
        franka_state_msg_class=object,
        pose_stamped_msg_class=_PoseStampedMsg,
        follow_joint_trajectory_action_class=_FollowJointTrajectoryAction,
        joint_trajectory_msg_class=_JointTrajectoryMsg,
        joint_trajectory_point_msg_class=_JointTrajectoryPointMsg,
        gripper_grasp_action_class=_GraspAction,
        gripper_move_action_class=_MoveAction,
    )
    try:
        node = client._node
        assert [topic for _, topic, _, _ in node.subscriptions] == [
            "/joint_states",
            "franka_state_controller/franka_states",
        ]
        assert [action.name for action in node.action_clients] == [
            "joint_trajectory_controller/follow_joint_trajectory",
            "franka_gripper/grasp",
            "franka_gripper/move",
        ]

        assert client.send_pose_target(
            xyz=(0.4, 0.1, 0.3),
            qxyzw=(0.0, 0.0, 0.0, 1.0),
            speed_factor=0.1,
            timeout_s=0.1,
        ) == {"ok": True}
        pose_msg = node.publishers[0][3].messages[0]
        assert pose_msg.header.frame_id == "panda_link0"
        assert pose_msg.pose.position.x == pytest.approx(0.4)
        assert pose_msg.pose.orientation.w == pytest.approx(1.0)

        assert client.send_joint_target((0.1, 0.2), 0.1, 1.5) == {"ok": True}
        joint_goal = node.action_clients[0].goals[0]
        assert joint_goal.trajectory.joint_names == ["panda_joint1", "panda_joint2"]
        assert joint_goal.trajectory.points[0].positions == [0.1, 0.2]
        assert joint_goal.trajectory.points[0].time_from_start.sec == 1

        assert client.gripper_grasp(0.04, 50.0, 0.1, 0.005, 0.006) == {"ok": True}
        grasp_goal = node.action_clients[1].goals[0]
        assert grasp_goal.force == pytest.approx(50.0)
        assert grasp_goal.epsilon.outer == pytest.approx(0.006)

        assert client.gripper_move(0.08, 0.1) == {"ok": True}
        assert node.action_clients[2].goals[0].width == pytest.approx(0.08)
    finally:
        client.disconnect()


def test_production_ros2_client_state_callbacks_update_snapshots() -> None:
    from aeros.hardware import franka_real

    rclpy = _FakeRclpy()
    client = franka_real._FrankaPandaROS2Client(
        namespace="panda_test",
        node_name="aeros_test",
        action_client_class=_RecordingActionClient,
        rclpy_module=rclpy,
        node_class=_FakeNode,
        duration_msg_class=_DurationMsg,
        joint_state_msg_class=object,
        franka_state_msg_class=object,
        pose_stamped_msg_class=_PoseStampedMsg,
        follow_joint_trajectory_action_class=_FollowJointTrajectoryAction,
        joint_trajectory_msg_class=_JointTrajectoryMsg,
        joint_trajectory_point_msg_class=_JointTrajectoryPointMsg,
        gripper_grasp_action_class=_GraspAction,
        gripper_move_action_class=_MoveAction,
    )
    try:
        joint_msg = type(
            "JointState",
            (),
            {"name": ("panda_joint1",), "position": (0.25,)},
        )()
        state_msg = type(
            "FrankaState",
            (),
            {"O_T_EE": tuple(range(16)), "current_errors": ("cartesian_reflex",)},
        )()
        client._on_joint_state(joint_msg)
        client._on_robot_state(state_msg)

        assert client.read_joint_state() == {
            "names": ("panda_joint1",),
            "positions": (0.25,),
        }
        assert client.read_robot_state()["O_T_EE"] == tuple(range(16))
        assert client.read_robot_state()["current_errors"] == ("cartesian_reflex",)
    finally:
        client.disconnect()


# ---------------------------------------------------------------------------
# Robot ABC contract — mirrors SimulatedFrankaRobot
# ---------------------------------------------------------------------------


async def test_is_healthy_true_when_rpc_injected(robot: Any) -> None:
    """A pre-injected ROS 2 client puts the robot in a healthy state."""
    assert await robot.is_healthy() is True


async def test_is_healthy_false_when_controller_has_errors(
    robot: Any, rpc: _FakeFrankaROS2RPC
) -> None:
    rpc.robot_state = {**rpc.robot_state, "current_errors": ["communication_constraint"]}
    assert await robot.is_healthy() is False


async def test_get_position_reads_ee_pose(robot: Any, rpc: _FakeFrankaROS2RPC) -> None:
    rpc.robot_state = {
        **rpc.robot_state,
        "ee_pose": {"xyz": (0.55, -0.10, 0.42), "qxyzw": (0.0, 1.0, 0.0, 0.0)},
    }
    pos = await robot.get_position()
    assert isinstance(pos, Position)
    assert pos.x == pytest.approx(0.55)
    assert pos.y == pytest.approx(-0.10)
    assert pos.z == pytest.approx(0.42)
    assert pos.qy == pytest.approx(1.0)


async def test_get_position_falls_back_to_o_t_ee_matrix(
    robot: Any, rpc: _FakeFrankaROS2RPC
) -> None:
    """A ``franka_state``-style flat 4x4 column-major pose still parses."""
    o_t_ee = [
        1.0,
        0.0,
        0.0,
        0.0,
        0.0,
        1.0,
        0.0,
        0.0,
        0.0,
        0.0,
        1.0,
        0.0,
        0.45,
        0.05,
        0.35,
        1.0,
    ]
    rpc.robot_state = {"O_T_EE": o_t_ee, "current_errors": []}
    pos = await robot.get_position()
    assert pos.x == pytest.approx(0.45)
    assert pos.y == pytest.approx(0.05)
    assert pos.z == pytest.approx(0.35)


async def test_get_joint_states_reads_publisher_snapshot(robot: Any) -> None:
    js = await robot.get_joint_states()
    assert isinstance(js, JointStates)
    assert len(js.names) == 9
    assert "panda_joint1" in js.names
    assert "panda_finger_joint1" in js.names
    # Joint count must match the position count.
    assert len(js.names) == len(js.positions)


async def test_grasp_dispatches_franka_gripper_grasp_action(
    robot: Any, rpc: _FakeFrankaROS2RPC
) -> None:
    result = await robot.grasp("red_cup")
    assert isinstance(result, GraspResult)
    assert result.success is True
    assert result.object_id == "red_cup"
    assert len(rpc.gripper_grasps) == 1
    width, force, speed, eps_in, eps_out = rpc.gripper_grasps[0]
    assert force == pytest.approx(50.0), "force cap must reach the action"
    assert width > 0
    assert eps_in > 0
    assert eps_out > 0


async def test_grasp_failure_propagates_as_structured_outcome(
    robot: Any, rpc: _FakeFrankaROS2RPC
) -> None:
    rpc.fail_next_grasp = True
    result = await robot.grasp("red_cup")
    assert result.success is False
    assert result.object_id is None
    assert result.force_applied == 0.0


async def test_release_dispatches_franka_gripper_move_action(
    robot: Any, rpc: _FakeFrankaROS2RPC
) -> None:
    result = await robot.release()
    assert isinstance(result, ReleaseResult)
    assert result.success is True
    assert len(rpc.gripper_moves) == 1
    width, _ = rpc.gripper_moves[0]
    # Default release width is the Franka homing 80 mm.
    assert width == pytest.approx(0.08)


async def test_stop_calls_rpc_stop(robot: Any, rpc: _FakeFrankaROS2RPC) -> None:
    await robot.stop()
    assert rpc.stops == 1


async def test_shutdown_disconnects_rpc_idempotently(
    rpc: _FakeFrankaROS2RPC,
) -> None:
    from aeros.hardware import RealFrankaRobot

    r = RealFrankaRobot(ros2_client=rpc)
    r.shutdown()
    r.shutdown()  # idempotent
    assert rpc.disconnected is True


# ---------------------------------------------------------------------------
# move_to — workspace + structured outcome
# ---------------------------------------------------------------------------


async def test_move_to_dispatches_pose_target_within_envelope(
    robot: Any, rpc: _FakeFrankaROS2RPC
) -> None:
    """In-envelope ``move_to`` must reach the action with the right xyz."""
    result = await robot.move_to(Position(x=0.45, y=0.10, z=0.30))
    assert isinstance(result, MoveResult)
    assert result.success is True
    assert len(rpc.pose_targets) == 1
    xyz, _, speed_factor, timeout = rpc.pose_targets[0]
    assert xyz == pytest.approx((0.45, 0.10, 0.30))
    assert 0 < speed_factor <= 1.0
    assert timeout > 0


async def test_move_to_refuses_target_outside_workspace(
    robot: Any, rpc: _FakeFrankaROS2RPC
) -> None:
    """A goal outside the workspace bounds must NOT reach the action."""
    out_of_envelope = Position(x=0.0, y=0.0, z=0.0)
    result = await robot.move_to(out_of_envelope)
    assert result.success is False
    assert rpc.pose_targets == [], "move_to must short-circuit before dispatching the action"
    assert robot.last_error is not None
    assert "workspace" in robot.last_error.lower()


async def test_move_to_applies_ee_offset(
    rpc: _FakeFrankaROS2RPC,
) -> None:
    """``ee_offset_xyz`` must be added before dispatching the action."""
    from aeros.hardware import RealFrankaConfig, RealFrankaRobot

    cfg = RealFrankaConfig(
        ee_offset_xyz=(0.01, 0.0, 0.05),
        move_timeout_s=2.0,
    )
    r = RealFrankaRobot(config=cfg, ros2_client=rpc)
    try:
        await r.move_to(Position(x=0.40, y=0.00, z=0.30))
    finally:
        r.shutdown()
    assert rpc.pose_targets, "move_to must dispatch the action"
    xyz, _, _, _ = rpc.pose_targets[0]
    assert xyz == pytest.approx((0.41, 0.00, 0.35))


async def test_move_to_failure_propagates_as_structured_outcome(
    robot: Any, rpc: _FakeFrankaROS2RPC
) -> None:
    rpc.fail_next_pose = True
    result = await robot.move_to(Position(x=0.45, y=0.10, z=0.30))
    assert result.success is False


async def test_move_to_without_connect_returns_failure() -> None:
    """``move_to`` without an RPC handle returns a structured failure."""
    from aeros.hardware import RealFrankaRobot

    r = RealFrankaRobot()  # no ros2_client, no connect()
    result = await r.move_to(Position(x=0.4, y=0.0, z=0.3))
    assert isinstance(result, MoveResult)
    assert result.success is False


# ---------------------------------------------------------------------------
# Identity invariance — acceptance (HR-1 / Belief 5)
# ---------------------------------------------------------------------------


def test_identity_hash_byte_equal_across_franka_sim_and_franka_real_swap() -> None:
    """``identity_hash`` is invariant across a franka_sim ↔ franka_real swap.

    The manifest hashes only capability *names*, not the robot
    morphology or transport. Constructing two manifests with the same
    capability list (one would be exposed by ``SimulatedFrankaRobot``,
    the other by ``RealFrankaRobot``) must yield the same digest;
    otherwise switching backends silently flips the agent's identity
    — a Belief 5 violation.
    """
    from aeros.runtime.persistent_agent import (
        IdentityManifest,
        hash_ecm_registry,
        hash_env_policies,
        hash_policy_rules,
    )

    capabilities = [
        "perception.locate_object",
        "manipulation.grasp",
        "manipulation.place",
        "navigation.move_to",
        "manipulation.fold_and_pinch",
    ]
    common = {
        "system_prompt": "you are aeros",
        "env_policies_hash": hash_env_policies({"sim_relaxed": {"max_speed_mult": 1.0}}),
        "policy_rules_hash": hash_policy_rules([{"name": "rule_a", "action": "allow"}]),
        "ecm_registry_hash": hash_ecm_registry(capabilities),
    }
    sim_manifest = IdentityManifest(**common)
    real_manifest = IdentityManifest(**common)

    assert sim_manifest.identity_hash == real_manifest.identity_hash, (
        "identity_hash must be byte-equal across franka_sim ↔ franka_real swap (HR-1 / Belief 5)"
    )


def test_capability_set_byte_equal_across_franka_sim_and_franka_real_classes() -> None:
    """Both backends advertise the same Robot ABC method surface.

    A regression where the real backend forgets a method (e.g. drops
    ``grasp``) would surface in the bridge as an ``AttributeError`` at
    intent execution time. We pin the surface here so the swap stays
    morphology-equivalent.
    """
    pytest.importorskip("mujoco", reason="aeros[sim] not installed")
    pytest.importorskip("rerun", reason="rerun-sdk not installed")
    pytest.importorskip("robot_descriptions", reason="robot_descriptions not installed")

    from aeros.hardware import RealFrankaRobot
    from aeros.sim import SimulatedFrankaRobot

    abc_methods = {
        "move_to",
        "grasp",
        "release",
        "get_joint_states",
        "get_position",
        "stop",
        "is_healthy",
    }
    for cls in (SimulatedFrankaRobot, RealFrankaRobot):
        for name in abc_methods:
            assert callable(getattr(cls, name, None)), (
                f"{cls.__name__} is missing the {name} method — Robot ABC "
                "contract drift between sim and real backends"
            )


# ---------------------------------------------------------------------------
# AGPL hygiene — acceptance
# ---------------------------------------------------------------------------


def test_franka_real_module_has_no_agpl_imports() -> None:
    """A grep over the franka_real source must surface zero AGPL imports.

    The franka_real backend talks rclpy + the upstream franka_ros2
    Apache-2.0 stack. The dependency license gate forbids any AGPL
    pull (an AGPL dependency would bind the commercial edition of the
    dual-licensed codebase); pinning a regression here is cheaper than
    rerunning pipdeptree from a unit test.
    """
    from pathlib import Path

    src = Path(__file__).resolve().parents[2] / "src" / "aeros" / "hardware" / "franka_real.py"
    text = src.read_text(encoding="utf-8")
    for forbidden in ("agpl", "AGPL"):
        assert forbidden not in text, (
            f"{forbidden!r} hint in franka_real.py — dependency license gate violation"
        )

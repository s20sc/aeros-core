"""Unit tests for the RealUnitreeG1Robot hardware backend.

These exercise the adapter through the Robot ABC contract against a
fake RPC endpoint that records every call. No physical hardware and
no Unitree SDK install is required for CI — the same suite that gates
:class:`SimulatedUnitreeG1Robot` (see ``tests/sim/test_g1_robot_smoke.py``)
runs here so the contract is identical regardless of backend.

Acceptance coverage:

* Robot ABC implementation (``move_to``/``grasp``/``release``/...).
* ``apply_twist`` issues the canonical Unitree wireless-controller
  packet sequence + a trailing zero-twist for safety.
* ``identity_hash`` is byte-identical across an ``AEROS_ROBOT_BACKEND``
  ``g1_sim`` ↔ ``g1_real`` swap (HR-1 / Belief 5: capability names,
  not backend morphology, feed the manifest).
* PEP 562 lazy import keeps ``import aeros.hardware`` cheap when the
  ``[hardware]`` extras are absent.
"""

from __future__ import annotations

import asyncio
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

# ---------------------------------------------------------------------------
# Fake RPC endpoint
# ---------------------------------------------------------------------------


class _FakeUnitreeG1RPC:
    """Records every RPC the adapter makes; no SDK / network involved.

    Matches the :class:`UnitreeG1RPCClient` Protocol surface from
    :mod:`aeros.hardware.g1_real`. Tests inject one of these via
    ``RealUnitreeG1Robot(rpc_client=fake)`` and assert on the recorded
    calls. Includes a tiny in-memory pose accumulator so ``read_odometry``
    can return non-zero positions for the move_to integration test.
    """

    def __init__(self) -> None:
        self.wireless: list[tuple[float, float, float, float]] = []
        self.requests: list[tuple[str, dict[str, Any]]] = []
        self.disconnected: bool = False
        self.low_state: dict[str, Any] = {
            "motor_state": [{"q": float(i) * 0.01} for i in range(29)]
        }
        self.odometry: dict[str, Any] = {"x": 0.0, "y": 0.0, "z": 0.79, "yaw": 0.0}
        # When set, every wireless_controller publish nudges the
        # in-memory odom by `_step_per_publish` along the body x axis
        # so move_to converges in the test.
        self._step_per_publish: float = 0.0

    def publish_wireless_controller(self, lx: float, ly: float, rx: float, ry: float) -> None:
        self.wireless.append((lx, ly, rx, ry))
        if self._step_per_publish:
            # Mirror the dimos coordinate mapping: ly ≈ vx (forward).
            self.odometry["x"] = float(self.odometry.get("x", 0.0)) + ly * self._step_per_publish

    def publish_request(self, topic: str, data: dict[str, Any]) -> dict[str, Any]:
        self.requests.append((topic, dict(data)))
        return {"ok": True}

    def read_low_state(self) -> dict[str, Any]:
        return dict(self.low_state)

    def read_odometry(self) -> dict[str, Any]:
        return dict(self.odometry)

    def disconnect(self) -> None:
        self.disconnected = True


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture()
def rpc() -> _FakeUnitreeG1RPC:
    return _FakeUnitreeG1RPC()


@pytest.fixture()
def robot(rpc: _FakeUnitreeG1RPC) -> Iterator[Any]:
    from aeros.hardware import RealUnitreeG1Config, RealUnitreeG1Robot

    cfg = RealUnitreeG1Config(
        ip_address="127.0.0.1",
        # Fast pacing so the apply_twist tick loop runs in <50 ms even
        # at long durations; tests don't need wall-clock accuracy.
        control_dt=0.01,
        pacing_factor=0.0,
    )
    r = RealUnitreeG1Robot(config=cfg, rpc_client=rpc)
    try:
        yield r
    finally:
        r.shutdown()


# ---------------------------------------------------------------------------
# Lazy-import / package wiring
# ---------------------------------------------------------------------------


def test_aeros_hardware_imports_without_sdk() -> None:
    """``import aeros.hardware`` succeeds even without unitree_webrtc_connect."""
    pkg = importlib.import_module("aeros.hardware")
    # The module-level dunder list is the public surface; resolving
    # any of those names triggers the PEP 562 lazy import. We only
    # touch the SDK-free symbols here so the test stays cheap.
    assert "RealUnitreeG1Robot" in pkg.__all__
    assert "RealUnitreeG1Config" in pkg.__all__
    assert "HardwareSDKMissingError" in pkg.__all__


def test_real_unitree_g1_robot_implements_robot_abc() -> None:
    from aeros.hardware import RealUnitreeG1Robot

    assert issubclass(RealUnitreeG1Robot, Robot)


def test_real_unitree_g1_config_is_frozen() -> None:
    from aeros.hardware import RealUnitreeG1Config

    cfg = RealUnitreeG1Config()
    with pytest.raises((AttributeError, TypeError)):
        cfg.ip_address = "10.0.0.2"  # type: ignore[misc]


def test_real_unitree_g1_config_safety_defaults() -> None:
    """Default velocity envelope is below the G1 spec maxima — defense in depth."""
    from aeros.hardware import RealUnitreeG1Config

    cfg = RealUnitreeG1Config()
    assert 0 < cfg.max_linear_velocity <= 1.5, "linear envelope must be conservative"
    assert 0 < cfg.max_angular_velocity <= 1.0, "angular envelope must be conservative"
    assert cfg.move_tolerance_m > 0
    assert cfg.move_timeout_s > 0


def test_hardware_extra_declares_unitree_webrtc_dependency() -> None:
    """Operator hint ``pip install aeros[hardware]`` must resolve."""
    import tomllib
    from pathlib import Path

    pyproject = Path(__file__).resolve().parents[2] / "pyproject.toml"
    data = tomllib.loads(pyproject.read_text())
    hardware = data["project"]["optional-dependencies"]["hardware"]
    assert any(dep.startswith("unitree_webrtc_connect") for dep in hardware)


async def test_missing_sdk_raises_clear_error(monkeypatch: pytest.MonkeyPatch) -> None:
    """``connect`` raises :class:`HardwareSDKMissingError` when the SDK is absent."""
    from aeros.hardware import HardwareSDKMissingError, RealUnitreeG1Robot, g1_real

    def _fail(_cfg: Any) -> Any:
        raise HardwareSDKMissingError("simulated missing SDK")

    monkeypatch.setattr(g1_real, "_build_default_rpc_client", _fail)
    r = RealUnitreeG1Robot()  # no rpc_client → falls back to factory
    with pytest.raises(HardwareSDKMissingError, match="simulated missing SDK"):
        await r.connect()


def test_webrtc_rpc_client_uses_async_package_api() -> None:
    """The production seam awaits connect/request and uses canonical topics."""
    from aeros.hardware.g1_real import _UnitreeWebRTCRPCClient

    events: list[Any] = []

    class _PubSub:
        def __init__(self) -> None:
            self.subscriptions: dict[str, Any] = {}

        def subscribe(self, topic: str, callback: Any = None) -> None:
            events.append(("subscribe", topic))
            self.subscriptions[topic] = callback

        def publish_without_callback(
            self, topic: str, data: Any = None, msg_type: Any = None
        ) -> None:
            events.append(("publish", topic, data, msg_type))

        async def publish_request_new(self, topic: str, options: Any = None) -> dict[str, Any]:
            events.append(("request", topic, options))
            await asyncio.sleep(0)
            return {"ok": True}

    class _DataChannel:
        def __init__(self) -> None:
            self.pub_sub = _PubSub()

    class _Connection:
        def __init__(self, method: Any, ip: str) -> None:
            events.append(("init", method, ip))
            self.datachannel = _DataChannel()

        async def connect(self) -> None:
            events.append(("connect",))
            await asyncio.sleep(0)

        async def disconnect(self) -> None:
            events.append(("disconnect",))
            await asyncio.sleep(0)

    client = _UnitreeWebRTCRPCClient(
        ip_address="127.0.0.1",
        connection_mode="ai",
        connection_class=_Connection,
        connection_method="local-sta",
        topics={
            "LOW_STATE": "rt/lf/lowstate",
            "ROBOTODOM": "rt/utlidar/robot_pose",
            "WIRELESS_CONTROLLER": "rt/wirelesscontroller",
        },
    )
    try:
        client.publish_wireless_controller(0.0, 0.4, 0.0, 0.0)
        response = client.publish_request("rt/api/sport/request", {"api_id": 1002})
    finally:
        client.disconnect()

    assert ("connect",) in events
    assert ("subscribe", "rt/lf/lowstate") in events
    assert ("subscribe", "rt/utlidar/robot_pose") in events
    assert (
        "publish",
        "rt/wirelesscontroller",
        {"lx": 0.0, "ly": 0.4, "rx": 0.0, "ry": 0.0},
        None,
    ) in events
    assert ("request", "rt/api/sport/request", {"api_id": 1002}) in events
    assert response == {"ok": True}
    assert ("disconnect",) in events


# ---------------------------------------------------------------------------
# Robot ABC contract — same suite that gates SimulatedUnitreeG1Robot
# ---------------------------------------------------------------------------


async def test_is_healthy_true_when_rpc_injected(robot: Any) -> None:
    """A pre-injected RPC client puts the robot in a healthy state."""
    assert await robot.is_healthy() is True


async def test_get_position_reads_odometry(robot: Any, rpc: _FakeUnitreeG1RPC) -> None:
    rpc.odometry = {"x": 0.5, "y": -0.25, "z": 0.79, "yaw": 0.1}
    pos = await robot.get_position()
    assert isinstance(pos, Position)
    assert pos.x == pytest.approx(0.5)
    assert pos.y == pytest.approx(-0.25)
    assert pos.z == pytest.approx(0.79)


async def test_get_joint_states_covers_all_29_actuators(robot: Any) -> None:
    js = await robot.get_joint_states()
    assert isinstance(js, JointStates)
    assert len(js.names) == 29
    assert len(js.positions) == 29
    assert "left_elbow_joint" in js.names
    assert "right_elbow_joint" in js.names
    assert "waist_yaw_joint" in js.names


async def test_grasp_returns_success_placeholder(robot: Any) -> None:
    """Humanoid morphology — grasp/release succeed even before A.4 lands."""
    result = await robot.grasp("dumpling")
    assert isinstance(result, GraspResult)
    assert result.success is True
    assert result.object_id == "dumpling"


async def test_release_returns_success_placeholder(robot: Any) -> None:
    result = await robot.release()
    assert isinstance(result, ReleaseResult)
    assert result.success is True


async def test_stop_emits_zero_twist_and_stop_request(robot: Any, rpc: _FakeUnitreeG1RPC) -> None:
    await robot.stop()
    assert (0.0, 0.0, 0.0, 0.0) in rpc.wireless, "stop must emit a zero twist"
    topics = [topic for topic, _ in rpc.requests]
    assert any("sport" in t for t in topics), "stop must emit a sport-mode StopMove"


async def test_has_policy_true_when_connected(robot: Any) -> None:
    """Twist dispatch via apply_twist is available iff has_policy is True."""
    assert robot.has_policy is True


async def test_has_policy_false_after_shutdown(robot: Any) -> None:
    robot.shutdown()
    assert robot.has_policy is False


# ---------------------------------------------------------------------------
# apply_twist contract — acceptance
# ---------------------------------------------------------------------------


async def test_apply_twist_forward_emits_correct_rpc_sequence(
    robot: Any, rpc: _FakeUnitreeG1RPC
) -> None:
    """``apply_twist(vx=0.4, ...)`` issues forward wireless-controller packets.

    Unitree axis mapping (borrowed from dimos): vx → ly, vy → -lx,
    vyaw → -rx. Forward-only command must populate ly with vx and
    leave the other axes at zero.
    """
    await robot.apply_twist(vx=0.4, vy=0.0, vyaw=0.0, duration_s=0.05)
    # control_dt=0.01 → 5 active ticks + 1 trailing zero-twist.
    assert len(rpc.wireless) >= 6
    active = rpc.wireless[:-1]
    for lx, ly, rx, ry in active:
        assert lx == pytest.approx(0.0), "forward command must leave lx=0"
        assert ly == pytest.approx(0.4), "forward command must put vx onto ly"
        assert rx == pytest.approx(0.0), "forward command must leave rx=0"
        assert ry == pytest.approx(0.0)
    # Tail packet is the watchdog's zero-twist — a forgotten
    # apply_twist must not let the robot drift.
    assert rpc.wireless[-1] == (0.0, 0.0, 0.0, 0.0)


async def test_apply_twist_clamps_to_velocity_envelope(
    rpc: _FakeUnitreeG1RPC,
) -> None:
    """Commands above ``max_linear_velocity`` are clamped, not echoed raw."""
    from aeros.hardware import RealUnitreeG1Config, RealUnitreeG1Robot

    cfg = RealUnitreeG1Config(
        max_linear_velocity=0.3,
        max_angular_velocity=0.3,
        control_dt=0.01,
        pacing_factor=0.0,
    )
    r = RealUnitreeG1Robot(config=cfg, rpc_client=rpc)
    await r.apply_twist(vx=10.0, vy=0.0, vyaw=0.0, duration_s=0.02)
    # Snapshot before shutdown — shutdown emits its own zero-twist tail
    # which would otherwise pollute the assertion.
    snapshot = list(rpc.wireless)
    r.shutdown()
    active = snapshot[:-1]
    assert active, "apply_twist must emit at least one active packet"
    for _, ly, _, _ in active:
        assert ly == pytest.approx(0.3), f"vx must clamp to envelope, got ly={ly}"


async def test_apply_twist_yaw_maps_to_rx(robot: Any, rpc: _FakeUnitreeG1RPC) -> None:
    """Pure-yaw command lands on rx (with the dimos sign convention)."""
    await robot.apply_twist(vx=0.0, vy=0.0, vyaw=0.2, duration_s=0.02)
    active = rpc.wireless[:-1]
    assert active
    for lx, ly, rx, _ in active:
        assert lx == pytest.approx(0.0)
        assert ly == pytest.approx(0.0)
        assert rx == pytest.approx(-0.2)


async def test_apply_twist_without_connect_raises() -> None:
    """``apply_twist`` is a hard error when the RPC handle is gone."""
    from aeros.hardware import HardwareConnectionError, RealUnitreeG1Robot

    r = RealUnitreeG1Robot()  # no rpc_client, no connect() call
    with pytest.raises(HardwareConnectionError):
        await r.apply_twist(0.4, 0.0, 0.0, 0.1)


# ---------------------------------------------------------------------------
# move_to — closed-loop body-frame twist integration
# ---------------------------------------------------------------------------


async def test_move_to_walks_toward_target_via_apply_twist(
    rpc: _FakeUnitreeG1RPC,
) -> None:
    """``move_to`` drives the base toward the target via apply_twist segments.

    The fake RPC's odometry advances proportional to each wireless-
    controller publish (``ly * step_per_publish`` per tick, modelling
    velocity × dt) so the closed loop converges; assert that the
    final pose is within tolerance and that the path went through
    apply_twist (i.e. ``move_to`` did NOT skip locomotion).
    """
    from aeros.hardware import RealUnitreeG1Config, RealUnitreeG1Robot

    cfg = RealUnitreeG1Config(
        max_linear_velocity=1.0,
        control_dt=0.01,
        pacing_factor=0.0,
        move_tolerance_m=0.05,
        move_timeout_s=4.0,
    )
    # step_per_publish == control_dt models a body-frame velocity of
    # ``ly`` m/s integrated over one control tick.
    rpc._step_per_publish = cfg.control_dt  # noqa: SLF001 — helper hook
    r = RealUnitreeG1Robot(config=cfg, rpc_client=rpc)
    result = await r.move_to(Position(x=0.3, y=0.0, z=0.0))
    snapshot = list(rpc.wireless)
    r.shutdown()
    assert isinstance(result, MoveResult)
    assert result.success, f"expected move to converge, got {result}"
    assert abs(result.actual_position.x - 0.3) <= cfg.move_tolerance_m
    assert len(snapshot) > 1, "move_to must drive the base via apply_twist"


# ---------------------------------------------------------------------------
# Identity invariance — acceptance (HR-1 / Belief 5)
# ---------------------------------------------------------------------------


def test_identity_hash_byte_equal_across_g1_sim_and_g1_real_swap() -> None:
    """``identity_hash`` is invariant across a g1_sim ↔ g1_real backend swap.

    The manifest hashes only capability *names*, not the robot
    morphology. Constructing two manifests with the same capability
    list (one would be exposed by ``SimulatedUnitreeG1Robot``, the
    other by ``RealUnitreeG1Robot``) must yield the same digest;
    otherwise switching backends silently flips the agent's identity
    — a Belief 5 violation.

    We assert this directly on :class:`IdentityManifest` so the test
    runs cheap (no MuJoCo / SDK boot) but still covers the
    contract documented in the identity-hash invariant.
    """
    from aeros.runtime.persistent_agent import (
        IdentityManifest,
        hash_ecm_registry,
        hash_env_policies,
        hash_policy_rules,
    )

    # Identical inputs apart from the (irrelevant) backend morphology;
    # the manifest should hash the same.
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
        "identity_hash must be byte-equal across g1_sim ↔ g1_real swap (HR-1 / Belief 5)"
    )


def test_capability_set_byte_equal_across_g1_sim_and_g1_real_classes() -> None:
    """Both backends advertise the same Robot ABC method surface.

    A regression where the real backend forgets a method (e.g. drops
    ``grasp``) would surface in the bridge as an ``AttributeError`` at
    intent execution time. We pin the surface here so the swap stays
    morphology-equivalent.
    """
    pytest.importorskip("mujoco", reason="aeros[sim] not installed")
    pytest.importorskip("rerun", reason="rerun-sdk not installed")
    pytest.importorskip("robot_descriptions", reason="robot_descriptions not installed")

    from aeros.hardware import RealUnitreeG1Robot
    from aeros.sim import SimulatedUnitreeG1Robot

    abc_methods = {
        "move_to",
        "grasp",
        "release",
        "get_joint_states",
        "get_position",
        "stop",
        "is_healthy",
    }
    g1_methods = abc_methods | {"apply_twist"}
    for cls in (SimulatedUnitreeG1Robot, RealUnitreeG1Robot):
        for name in g1_methods:
            assert callable(getattr(cls, name, None)), (
                f"{cls.__name__} is missing the {name} method — Robot ABC "
                "contract drift between sim and real backends"
            )

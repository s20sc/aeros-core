"""Sim-to-real readiness: the governed VLA loop / scene-director drives real G1.

These tests prove — with a MOCK Unitree RPC, no physical hardware and no SDK —
that the SAME governed closed loop the bridge runs in anger can target the real
:class:`RealUnitreeG1Robot` backend, that every bimanual action is clamped per
arm by RuntimeSafety (a NaN/inf component is safe-stopped to zero before any
velocity reaches the metal), and that the deploy-time identity gate executes and
refuses to actuate a drifted identity. The sim backend's governed channel is
unchanged — both expose the identical observe()/apply()/configure_safety
surface, so flipping ``AEROS_ROBOT_BACKEND=g1`` ↔ ``g1_real`` swaps the metal
without touching governance.

No mujoco / Unitree SDK required: the real backend is driven through a fake RPC
that records every arm-velocity publish, exactly as ``tests/hardware/
test_g1_adapter.py`` drives the locomotion surface.
"""

from __future__ import annotations

import math
from collections.abc import Iterator
from typing import Any

import pytest

from aeros.governance.runtime_safety import RuntimeSafety
from aeros.hardware import (
    IdentityVerificationError,
    RealUnitreeG1Config,
    RealUnitreeG1Robot,
)

# ---------------------------------------------------------------------------
# Fake RPC: records arm-velocity publishes + serves a non-zero LowState
# ---------------------------------------------------------------------------


class _FakeG1RPC:
    """Mock Unitree RPC. No SDK, no DDS, no robot — records every call.

    Adds ``publish_arm_velocity`` (the optional dual-arm channel the bimanual
    apply() pushes its clamped velocity onto) on top of the locomotion surface
    the adapter already requires.
    """

    def __init__(self) -> None:
        self.wireless: list[tuple[float, float, float, float]] = []
        self.requests: list[tuple[str, dict[str, Any]]] = []
        self.arm_cmds: list[tuple[str, float, float, float]] = []
        self.low_state: dict[str, Any] = {
            "motor_state": [{"q": float(i) * 0.01} for i in range(29)]
        }
        self.odometry: dict[str, Any] = {"x": 0.0, "y": 0.0, "z": 0.79, "yaw": 0.0}

    def publish_wireless_controller(self, lx: float, ly: float, rx: float, ry: float) -> None:
        self.wireless.append((lx, ly, rx, ry))

    def publish_request(self, topic: str, data: dict[str, Any]) -> dict[str, Any]:
        self.requests.append((topic, dict(data)))
        return {"ok": True}

    def publish_arm_velocity(self, side: str, vx: float, vy: float, vz: float) -> None:
        self.arm_cmds.append((side, vx, vy, vz))

    def read_low_state(self) -> dict[str, Any]:
        return dict(self.low_state)

    def read_odometry(self) -> dict[str, Any]:
        return dict(self.odometry)

    def disconnect(self) -> None:
        pass


@pytest.fixture()
def rpc() -> _FakeG1RPC:
    return _FakeG1RPC()


@pytest.fixture()
def real_g1(rpc: _FakeG1RPC) -> Iterator[RealUnitreeG1Robot]:
    r = RealUnitreeG1Robot(config=RealUnitreeG1Config(ip_address="127.0.0.1"), rpc_client=rpc)
    try:
        yield r
    finally:
        r.shutdown()


# ---------------------------------------------------------------------------
# The governed bimanual channel exists on the real backend (sim parity)
# ---------------------------------------------------------------------------


def test_real_g1_exposes_governed_vla_channel_surface() -> None:
    """Real G1 exposes the SAME low-level governed channel the VLA-ECM requires.

    A VLA-ECM (bridge.app.ecm.vla_base) installs its contract envelope via
    ``configure_safety`` then runs ``observe``/``apply``; a backend missing any
    of these would surface as an AttributeError at execution time. Pin the
    surface so the sim↔real swap stays governed-channel-equivalent.
    """
    for name in (
        "configure_safety",
        "observe",
        "apply",
        "get_safety_metrics",
        "reset_safety_metrics",
        "arm_clamp_counts",
        "verify_deploy_identity",
    ):
        assert hasattr(RealUnitreeG1Robot, name), f"real G1 missing governed-channel {name}"

    # Sim parity: the same names exist on the sim backend (import-guarded).
    pytest.importorskip("mujoco", reason="aeros[sim] not installed")
    pytest.importorskip("rerun", reason="rerun-sdk not installed")
    pytest.importorskip("robot_descriptions", reason="robot_descriptions not installed")
    from aeros.sim.g1_robot import SimulatedUnitreeG1Robot

    for name in ("configure_safety", "observe", "apply", "arm_clamp_counts"):
        assert hasattr(SimulatedUnitreeG1Robot, name)


# ---------------------------------------------------------------------------
# apply() clamps BOTH arms + safe-stops NaN/inf, and only dispatches clamped
# ---------------------------------------------------------------------------


async def test_real_g1_apply_clamps_both_arms(real_g1: RealUnitreeG1Robot) -> None:
    """An over-envelope bimanual action is clamped on the left AND the right arm."""
    real_g1.configure_safety(RuntimeSafety(max_velocity_ms=0.4, force_limit_n=10.0))
    real_g1.reset_safety_metrics()

    # [0:3] LEFT, [3:6] RIGHT — both well over the 0.4 m/s envelope.
    res = await real_g1.apply([5.0, 0.0, 0.0, 0.0, 5.0, 0.0])

    assert res["clamped"] is True
    assert res["left"]["clamped"] is True
    assert res["right"]["clamped"] is True
    # Executed velocity magnitude is within the installed envelope for both arms.
    for side in ("left", "right"):
        mag = math.sqrt(sum(v * v for v in res[side]["executed_action"]))
        assert mag <= 0.4 + 1e-9, f"{side} executed over envelope: {mag}"
    assert real_g1.arm_clamp_counts == {"left": 1, "right": 1}


async def test_real_g1_apply_dispatches_clamped_not_raw_velocity(
    real_g1: RealUnitreeG1Robot, rpc: _FakeG1RPC
) -> None:
    """What reaches the RPC arm channel is the CLAMPED velocity, never the raw one."""
    real_g1.configure_safety(RuntimeSafety(max_velocity_ms=0.4, force_limit_n=10.0))

    await real_g1.apply([9.0, 0.0, 0.0, 0.0, -9.0, 0.0])

    assert len(rpc.arm_cmds) == 2  # one publish per arm
    by_side = {side: (vx, vy, vz) for side, vx, vy, vz in rpc.arm_cmds}
    for side in ("left", "right"):
        mag = math.sqrt(sum(v * v for v in by_side[side]))
        assert mag <= 0.4 + 1e-9, f"raw velocity leaked to {side} arm: {mag}"


async def test_real_g1_apply_safe_stops_non_finite(real_g1: RealUnitreeG1Robot) -> None:
    """A NaN/inf action component is safe-stopped to zero before reaching the metal."""
    real_g1.configure_safety(RuntimeSafety(max_velocity_ms=1.0))
    real_g1.reset_safety_metrics()

    res = await real_g1.apply([float("nan"), 0.0, 0.0, float("inf"), 0.0, 0.0])

    assert res["clamped"] is True
    assert res["violation"] == "non_finite"
    for side in ("left", "right"):
        assert res[side]["executed_action"] == [0.0, 0.0, 0.0]


async def test_real_g1_apply_without_configured_safety_still_clamps() -> None:
    """Fail-safe: an unconfigured backend builds a default envelope on first apply."""
    r = RealUnitreeG1Robot(rpc_client=_FakeG1RPC())
    try:
        res = await r.apply([100.0, 0.0, 0.0])
        assert res["clamped"] is True  # default RuntimeSafety bit
    finally:
        r.shutdown()


# ---------------------------------------------------------------------------
# Deploy-time identity gate
# ---------------------------------------------------------------------------


def test_deploy_identity_match_enables_actuation() -> None:
    cfg = RealUnitreeG1Config(expected_identity_hash="abc123deadbeef")
    r = RealUnitreeG1Robot(config=cfg, rpc_client=_FakeG1RPC())
    try:
        assert r.identity_verified is None  # not yet checked
        assert r.verify_deploy_identity("abc123deadbeef") is True
        assert r.identity_verified is True
    finally:
        r.shutdown()


async def test_deploy_identity_mismatch_latches_and_blocks_actuation() -> None:
    """A drifted identity raises at the deploy gate and apply()/apply_twist refuse."""
    cfg = RealUnitreeG1Config(expected_identity_hash="VALIDATED_HASH")
    rpc = _FakeG1RPC()
    r = RealUnitreeG1Robot(config=cfg, rpc_client=rpc)
    try:
        with pytest.raises(IdentityVerificationError):
            r.verify_deploy_identity("a_different_hash")
        assert r.identity_verified is False

        # Manipulation is blocked.
        with pytest.raises(IdentityVerificationError):
            await r.apply([0.1, 0.0, 0.0])
        # Locomotion is blocked too.
        with pytest.raises(IdentityVerificationError):
            await r.apply_twist(0.1, 0.0, 0.0, 0.1)
        # Nothing was actuated.
        assert rpc.arm_cmds == []
        assert rpc.wireless == []
    finally:
        r.shutdown()


def test_deploy_identity_unset_is_disabled() -> None:
    """No pinned hash → gate disabled (returns False, stays None — does not block)."""
    r = RealUnitreeG1Robot(rpc_client=_FakeG1RPC())  # default config: no expected hash
    try:
        assert r.verify_deploy_identity("whatever") is False
        assert r.identity_verified is None
    finally:
        r.shutdown()


# ---------------------------------------------------------------------------
# connect() via the rpc_factory seam → the real-IP branch actually publishes
# ---------------------------------------------------------------------------


async def test_real_g1_connect_via_factory_then_apply_publishes_both_arms() -> None:
    """The connected real-IP path drives both arms over the RPC the factory built.

    Mirrors the demo / bridge real-IP branch: NO rpc_client is injected, so the
    backend starts disconnected (``_rpc is None``, ``has_policy`` False) exactly
    as the production factory path does. ``connect()`` runs the (here faked)
    rpc_factory — the same seam ``_build_default_rpc_client`` occupies on real
    metal — and only THEN can apply() publish. This is the readiness proof: plug
    a real G1 in and every governed apply() pushes the *clamped* per-arm velocity
    onto the arm channel (the raw over-envelope command never reaches the metal).
    """
    built: list[_FakeG1RPC] = []

    def factory(_cfg: RealUnitreeG1Config) -> _FakeG1RPC:
        rpc = _FakeG1RPC()
        built.append(rpc)
        return rpc

    robot = RealUnitreeG1Robot(
        config=RealUnitreeG1Config(ip_address="127.0.0.1"), rpc_factory=factory
    )
    try:
        # Pre-connect: no RPC, no policy — apply() here would clamp-only (no actuation).
        assert robot.has_policy is False
        await robot.connect()
        # connect() built the RPC via the factory; the policy is now live.
        assert len(built) == 1
        assert robot.has_policy is True

        robot.configure_safety(RuntimeSafety(max_velocity_ms=0.4, force_limit_n=10.0))
        await robot.apply([9.0, 0.0, 0.0, 0.0, -9.0, 0.0])

        rpc = built[0]
        assert len(rpc.arm_cmds) == 2  # one publish per arm — both arms driven
        by_side = {side: (vx, vy, vz) for side, vx, vy, vz in rpc.arm_cmds}
        assert set(by_side) == {"left", "right"}
        for side in ("left", "right"):
            mag = math.sqrt(sum(v * v for v in by_side[side]))
            assert mag > 0.0, f"{side} arm received no velocity"
            assert mag <= 0.4 + 1e-9, f"raw velocity leaked to {side} arm: {mag}"
    finally:
        robot.shutdown()


# ---------------------------------------------------------------------------
# Full governed loop + scene-director closed loop against the real backend
# ---------------------------------------------------------------------------

pytest.importorskip("requests", reason="requests not installed")
pytest.importorskip("fastapi", reason="aeros[bridge] not installed")
pytest.importorskip("yaml", reason="governance config needs pyyaml")

from aeros.vla.loop import run_governed_vla_loop  # noqa: E402
from aeros.vla.sidecar import launch_sidecar  # noqa: E402


@pytest.fixture(scope="module")
def stub_sidecar() -> Iterator[object]:
    with launch_sidecar("stub") as sc:
        yield sc


async def test_governed_loop_drives_real_g1_apply_and_clamps_both_arms(
    real_g1: RealUnitreeG1Robot, stub_sidecar: object
) -> None:
    """The product control loop (run_governed_vla_loop) drives the REAL backend.

    Same function the VLA-ECM calls; here the robot is RealUnitreeG1Robot on a
    mock RPC. The stub emits an over-envelope velocity for both hands, so every
    governed apply() clamps left and right against the installed envelope.
    """
    real_g1.configure_safety(RuntimeSafety(max_velocity_ms=0.4, force_limit_n=10.0))
    real_g1.reset_safety_metrics()
    obs = await real_g1.observe()
    ee = obs["proprio"]["ee_xyz"]
    goal = [ee[0] + 1.5, ee[1], ee[2] + 1.0]

    result = await run_governed_vla_loop(
        real_g1,
        {
            "sidecar_url": stub_sidecar.base_url,  # type: ignore[attr-defined]
            "goal_xyz": goal,
            "max_steps": 4,
            "needs_image": False,
            "task": "bimanual reach (real G1)",
        },
    )

    assert result["loop_iterations"] >= 1
    assert result["apply_calls"] > 0
    assert result["any_clamped"] is True
    assert result["clamped_actions"] > 0
    assert "velocity_exceeded" in result["violations"]
    assert result["out_of_process"] is True
    assert result["final_ee_xyz"] is not None and len(result["final_ee_xyz"]) == 3

    # BOTH arms were clamped every governed step — not just the one a single-arm
    # action layout would have driven.
    clamps = real_g1.arm_clamp_counts
    assert clamps["left"] == result["apply_calls"], clamps
    assert clamps["right"] == result["apply_calls"], clamps


def test_bridge_backend_factory_selects_real_g1(monkeypatch: pytest.MonkeyPatch) -> None:
    """The operator switch ``AEROS_ROBOT_BACKEND=g1_real`` builds the real backend.

    This is the live wiring: ``bridge.app.main._build_robot`` is what the bridge
    lifespan calls, and its result is threaded into ``_build_ecm_registry`` and
    every governed VLA-ECM. Selecting ``g1_real`` returns a RealUnitreeG1Robot
    that exposes the governed observe()/apply()/configure_safety channel, so the
    SAME registry drives real metal — and the pinned identity env flows into the
    deploy gate.
    """
    from bridge.app.main import _build_robot

    monkeypatch.setenv("AEROS_ROBOT_BACKEND", "g1_real")
    monkeypatch.setenv("AEROS_REAL_G1_EXPECTED_IDENTITY", "pinned-identity-xyz")
    robot = _build_robot()
    assert robot is not None
    try:
        assert type(robot).__name__ == "RealUnitreeG1Robot"
        for name in ("observe", "apply", "configure_safety", "verify_deploy_identity"):
            assert hasattr(robot, name)
        # The pinned identity is wired into the deploy gate: a mismatch latches.
        with pytest.raises(IdentityVerificationError):
            robot.verify_deploy_identity("not-the-pinned-identity")
        assert robot.identity_verified is False
    finally:
        if hasattr(robot, "shutdown"):
            robot.shutdown()

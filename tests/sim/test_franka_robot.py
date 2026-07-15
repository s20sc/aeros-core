"""Tests for SimulatedFrankaRobot — integration through the Robot ABC."""

from __future__ import annotations

import math

import pytest

mujoco = pytest.importorskip("mujoco", reason="aeros[sim] extra not installed")
pytest.importorskip("rerun", reason="rerun-sdk not installed")
pytest.importorskip("robot_descriptions", reason="robot_descriptions not installed")

from aeros.interfaces import Position  # noqa: E402
from aeros.sim import SimulatedFrankaRobot  # noqa: E402


@pytest.fixture()
def robot() -> SimulatedFrankaRobot:
    r = SimulatedFrankaRobot(viewer_mode="none")
    yield r
    r.shutdown()


@pytest.mark.asyncio
async def test_home_pose_ee_in_workspace(robot: SimulatedFrankaRobot) -> None:
    """The home keyframe should land the EE somewhere reasonable in front of the base."""
    pos = await robot.get_position()
    assert pos.x > 0.0, "Franka home pose places EE in front of the base"
    assert pos.z > 0.3, "EE should be well above the table"


@pytest.mark.asyncio
async def test_get_joint_states_returns_nine_dofs(robot: SimulatedFrankaRobot) -> None:
    """Franka Panda model has 7 arm joints + 2 finger slide joints = 9 DOFs."""
    js = await robot.get_joint_states()
    assert len(js.names) == 9
    assert len(js.positions) == 9
    assert "joint1" in js.names
    assert "finger_joint1" in js.names


@pytest.mark.asyncio
async def test_is_healthy_true_at_start(robot: SimulatedFrankaRobot) -> None:
    assert await robot.is_healthy() is True


@pytest.mark.asyncio
async def test_move_to_reachable_target_succeeds(robot: SimulatedFrankaRobot) -> None:
    """Move 8cm forward from the home EE pose; should land within 1cm tolerance."""
    home = await robot.get_position()
    target = Position(x=home.x + 0.08, y=home.y, z=home.z)
    result = await robot.move_to(target)

    assert result.success, f"expected success, got actual={result.actual_position}"
    err = math.sqrt(
        (result.actual_position.x - target.x) ** 2
        + (result.actual_position.y - target.y) ** 2
        + (result.actual_position.z - target.z) ** 2,
    )
    assert err < 0.01


@pytest.mark.asyncio
async def test_move_to_unreachable_returns_failure(robot: SimulatedFrankaRobot) -> None:
    """A target 5m away cannot be reached by a ~85cm-reach Franka arm."""
    target = Position(x=5.0, y=5.0, z=5.0)
    result = await robot.move_to(target)
    assert result.success is False


@pytest.mark.asyncio
async def test_grasp_and_release_round_trip(robot: SimulatedFrankaRobot) -> None:
    """Closing the gripper drops finger width; release reopens it."""
    g = await robot.grasp("dummy_object")
    assert g.success  # bare arm — gripper closes cleanly to 0

    rel = await robot.release()
    assert rel.success

    js = await robot.get_joint_states()
    # finger_joint1 + finger_joint2 should be near max-open after release.
    finger_widths = [
        js.positions[i] for i, n in enumerate(js.names) if n.startswith("finger_joint")
    ]
    assert sum(finger_widths) > 0.06, f"fingers should reopen, got {finger_widths}"


@pytest.mark.asyncio
async def test_stop_freezes_actuators_at_current_qpos(robot: SimulatedFrankaRobot) -> None:
    """After stop(), the arm command should equal the current arm qpos."""
    await robot.stop()
    state = robot._rt.read_state()  # noqa: SLF001 — internal state ok in unit tests
    arm_qpos = state.qpos[:7]
    arm_ctrl = state.ctrl[:7]
    for i in range(7):
        assert abs(arm_ctrl[i] - arm_qpos[i]) < 1e-6, f"joint {i}: ctrl != qpos after stop()"


# -------- RuntimeSafety integration -------- #


@pytest.mark.asyncio
async def test_robot_without_safety_reports_no_metrics() -> None:
    """`safety=None` (default) keeps get_safety_metrics() returning None."""
    r = SimulatedFrankaRobot(viewer_mode="none", safety=None)
    try:
        assert r.get_safety_metrics() is None
        # No safety layer -> reset_safety_metrics is a no-op.
        r.reset_safety_metrics()
    finally:
        r.shutdown()


@pytest.mark.asyncio
async def test_safety_layer_records_metrics_during_move() -> None:
    """With a permissive RuntimeSafety attached, settle probes log overhead."""
    from aeros.governance.runtime_safety import RuntimeSafety

    # Roomy workspace so the small move stays well inside; permissive force/vel.
    safety = RuntimeSafety(
        force_limit_n=1e9,
        max_velocity_ms=1e9,
        workspace_bounds={"x": (-2.0, 2.0), "y": (-2.0, 2.0), "z": (-1.0, 3.0)},
        bound_margin_m=0.0,
    )
    r = SimulatedFrankaRobot(viewer_mode="none", safety=safety)
    try:
        home = await r.get_position()
        # Move slightly upward to stay clear of any default workspace bound.
        target = Position(x=home.x, y=home.y, z=home.z + 0.05)
        await r.move_to(target)
        m = r.get_safety_metrics()
        assert m is not None
        assert m.total_actions > 0, "settle should have probed safety at least once"
        # Permissive safety -> nothing blocked.
        assert m.blocked_actions == 0, (
            f"unexpected blocks under permissive safety: violations={m.violations_by_type}"
        )
    finally:
        r.shutdown()


@pytest.mark.asyncio
async def test_safety_forbidden_zone_aborts_move() -> None:
    """A forbidden_zone covering the EE home position aborts the very first probe."""
    from aeros.governance.runtime_safety import ForbiddenZone, RuntimeSafety

    # Franka home EE sits near x=0.55, y=0.0; cover that with a zone.
    safety = RuntimeSafety(
        force_limit_n=1e9,
        max_velocity_ms=1e9,
        bound_margin_m=0.0,
        forbidden_zones=(ForbiddenZone(x=(0.40, 0.70), y=(-0.20, 0.20), label="hot_zone"),),
    )
    r = SimulatedFrankaRobot(viewer_mode="none", safety=safety)
    try:
        home = await r.get_position()
        target = Position(x=home.x + 0.05, y=home.y, z=home.z)
        result = await r.move_to(target)
        # Aborted by forbidden_zone — success must be False even though IK
        # converged and the target itself is reachable.
        assert result.success is False
        m = r.get_safety_metrics()
        assert m is not None
        assert m.blocked_actions >= 1
        assert m.violations_by_type.get("forbidden_zone", 0) >= 1
    finally:
        r.shutdown()

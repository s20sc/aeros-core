"""Smoke tests for SimulatedUnitreeG1Robot.

These exercise the G1 humanoid backend through the Robot ABC: MJCF
load via robot_descriptions, standing keyframe initialisation,
floating-base translation, and the placeholder grasp / release path
that distinguishes the humanoid morphology from Go2's
not-supported refusal. The tests run headless (`viewer_mode="none"`)
so they are safe under MUJOCO_GL=osmesa or any other offscreen GL
backend — no Renderer is created.
"""

from __future__ import annotations

from collections.abc import Iterator

import pytest

mujoco = pytest.importorskip("mujoco", reason="aeros[sim] extra not installed")
pytest.importorskip("rerun", reason="rerun-sdk not installed")
pytest.importorskip("robot_descriptions", reason="robot_descriptions not installed")

from aeros.interfaces import GraspResult, MoveResult, Position, ReleaseResult  # noqa: E402
from aeros.sim import SimulatedUnitreeG1Robot  # noqa: E402


@pytest.fixture()
def robot() -> Iterator[SimulatedUnitreeG1Robot]:
    r = SimulatedUnitreeG1Robot(viewer_mode="none")
    try:
        yield r
    finally:
        r.shutdown()


def test_mjcf_loads_with_expected_dimensions(robot: SimulatedUnitreeG1Robot) -> None:
    """G1 = floating base (7 qpos) + 29 actuated DoF; one 'stand' keyframe."""
    model = robot._rt.model  # noqa: SLF001 — internal access ok in unit tests
    assert model.nq == 36, f"expected nq=36 (7 free + 29 dof), got {model.nq}"
    assert model.nu == 29, f"expected 29 actuators, got {model.nu}"
    assert model.nkey >= 1, "G1 MJCF should expose the 'stand' keyframe"


@pytest.mark.asyncio
async def test_home_pose_pelvis_above_floor(robot: SimulatedUnitreeG1Robot) -> None:
    """The 'stand' keyframe places the pelvis around z=0.79m above the floor."""
    pos = await robot.get_position()
    assert pos.z > 0.5, f"pelvis should be standing well above floor, got z={pos.z}"
    assert abs(pos.x) < 0.05 and abs(pos.y) < 0.05, "home base xy is at origin"


@pytest.mark.asyncio
async def test_get_joint_states_covers_all_joints(robot: SimulatedUnitreeG1Robot) -> None:
    """One name per MuJoCo joint (1 free + 29 actuated = 30)."""
    js = await robot.get_joint_states()
    assert len(js.names) == len(js.positions)
    assert len(js.names) == 30
    assert "floating_base_joint" in js.names
    assert "left_elbow_joint" in js.names
    assert "right_elbow_joint" in js.names


@pytest.mark.asyncio
async def test_is_healthy_true_at_start(robot: SimulatedUnitreeG1Robot) -> None:
    assert await robot.is_healthy() is True


@pytest.mark.asyncio
async def test_move_to_translates_base_without_raising(
    robot: SimulatedUnitreeG1Robot,
) -> None:
    """move_to((0.5, 0, 0)) must not raise and should land the base near target xy."""
    result = await robot.move_to(Position(x=0.5, y=0.0, z=0.0))
    assert isinstance(result, MoveResult)
    assert result.success, f"expected base translation to succeed, got {result}"
    assert abs(result.actual_position.x - 0.5) < 0.05
    assert abs(result.actual_position.y - 0.0) < 0.05


@pytest.mark.asyncio
async def test_move_to_zero_distance_is_noop(robot: SimulatedUnitreeG1Robot) -> None:
    """Asking the robot to move to its current xy returns success immediately."""
    here = await robot.get_position()
    result = await robot.move_to(Position(x=here.x, y=here.y, z=here.z))
    assert result.success
    assert result.duration == 0.0


@pytest.mark.asyncio
async def test_grasp_returns_success_for_humanoid_morphology(
    robot: SimulatedUnitreeG1Robot,
) -> None:
    """Unlike Go2, the humanoid backend exposes grasp as a success path
    (placeholder until full dual-arm IK lands) — never an AttributeError.
    """
    g = await robot.grasp("ball")
    assert isinstance(g, GraspResult)
    assert g.success is True
    assert g.object_id == "ball"


@pytest.mark.asyncio
async def test_release_returns_success(robot: SimulatedUnitreeG1Robot) -> None:
    rel = await robot.release()
    assert isinstance(rel, ReleaseResult)
    assert rel.success is True


@pytest.mark.asyncio
async def test_stop_clamps_ctrl_to_actuated_qpos(
    robot: SimulatedUnitreeG1Robot,
) -> None:
    """After stop(), every actuator command equals the matching qpos slice."""
    await robot.stop()
    state = robot._rt.read_state()  # noqa: SLF001 — internal access ok in unit tests
    # qpos[7:7+29] are the actuated DoF; ctrl[:29] should match.
    arm_qpos = state.qpos[7 : 7 + 29]
    arm_ctrl = state.ctrl[:29]
    for i in range(29):
        assert abs(arm_ctrl[i] - arm_qpos[i]) < 1e-6, f"actuator {i}: ctrl != qpos after stop()"


def test_shutdown_is_idempotent(robot: SimulatedUnitreeG1Robot) -> None:
    """Calling shutdown twice should not raise."""
    robot.shutdown()
    robot.shutdown()

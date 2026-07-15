"""Tests for the damped-least-squares IK solver."""

from __future__ import annotations

import numpy as np
import pytest

mujoco = pytest.importorskip("mujoco", reason="aeros[sim] extra not installed")

from aeros.sim import (  # noqa: E402
    IKConvergenceError,
    MuJoCoRuntime,
    solve_position_ik,
)

# Two-link planar arm in the xz-plane: links along z, hinges around y.
# At qpos=[0,0] the EE body sits at z = -2 (each link 1m long, hanging down).
# With qpos=[pi/2, 0] the EE body sits at x = 2, z = 0 (lifted out horizontal).
# This gives the IK solver a deterministic, easily-verified workspace.
_TWO_LINK_XML = """
<mujoco model="two_link">
  <option timestep="0.002" gravity="0 0 0"/>
  <worldbody>
    <body name="link1" pos="0 0 0">
      <joint name="j1" type="hinge" axis="0 1 0"/>
      <inertial pos="0 0 -0.5" mass="1" diaginertia="0.1 0.1 0.001"/>
      <geom type="capsule" fromto="0 0 0  0 0 -1" size="0.05"/>
      <body name="link2" pos="0 0 -1">
        <joint name="j2" type="hinge" axis="0 1 0"/>
        <inertial pos="0 0 -0.5" mass="1" diaginertia="0.1 0.1 0.001"/>
        <geom type="capsule" fromto="0 0 0  0 0 -1" size="0.05"/>
        <body name="ee" pos="0 0 -1">
          <inertial pos="0 0 0" mass="0.01" diaginertia="0.001 0.001 0.001"/>
          <geom type="sphere" size="0.05" rgba="1 0 0 1"/>
        </body>
      </body>
    </body>
  </worldbody>
</mujoco>
"""


@pytest.fixture()
def rt() -> MuJoCoRuntime:
    return MuJoCoRuntime.from_xml_string(_TWO_LINK_XML)


def test_zero_pose_ee_hangs_at_z_minus_2(rt: MuJoCoRuntime) -> None:
    """Sanity check the model — EE rests at (0, 0, -2) when both joints are 0."""
    rt.reset()
    rt.set_qpos(np.zeros(2))
    ee = rt.body_xpos("ee")
    np.testing.assert_allclose(ee, [0.0, 0.0, -2.0], atol=1e-6)


def test_ik_reaches_horizontal_pose(rt: MuJoCoRuntime) -> None:
    """qpos=[pi/2, 0] should put EE at roughly (2, 0, 0). Solve from zero seed."""
    rt.reset()
    target = np.array([2.0, 0.0, 0.0])
    result = solve_position_ik(
        rt,
        ee_body="ee",
        arm_indices=[0, 1],
        target_xyz=target,
        seed=np.zeros(2),
    )
    assert result.final_error < 1e-3
    assert result.iterations < 200

    # Apply solved qpos and verify FK.
    rt.set_qpos(result.qpos)
    np.testing.assert_allclose(rt.body_xpos("ee"), target, atol=1e-3)


def test_ik_reaches_an_intermediate_target(rt: MuJoCoRuntime) -> None:
    """Pick a reachable target inside the workspace and check the solver finds it."""
    rt.reset()
    target = np.array([1.0, 0.0, -1.0])  # well inside 2m reach
    result = solve_position_ik(
        rt,
        ee_body="ee",
        arm_indices=[0, 1],
        target_xyz=target,
        seed=np.array([0.5, -0.5]),  # not too close to seed
    )
    assert result.final_error < 1e-3


def test_ik_preserves_unspecified_joints_in_result(rt: MuJoCoRuntime) -> None:
    """When arm_indices excludes a joint, the resulting qpos keeps that joint at seed.

    Restrict the solver to joint 0 only. With j2 frozen at -1.0, vary j1 to
    generate a known reachable point via forward kinematics, then seed the
    solver from a different j1 angle and verify it recovers the original
    while leaving j2 untouched.
    """
    rt.reset()
    # 1) generate a reachable target by setting a known qpos and reading FK.
    rt.set_qpos(np.array([0.5, -1.0]))
    target = rt.body_xpos("ee")

    # 2) seed from a different j1 angle (j2 still -1.0) and solve with j2 frozen.
    seed = np.array([0.0, -1.0])
    result = solve_position_ik(
        rt,
        ee_body="ee",
        arm_indices=[0],
        target_xyz=target,
        seed=seed,
    )
    assert result.qpos[1] == pytest.approx(seed[1])  # j2 unmoved
    assert result.qpos[0] == pytest.approx(0.5, abs=1e-3)  # j1 recovered


def test_ik_unreachable_target_raises_convergence_error(rt: MuJoCoRuntime) -> None:
    """A target 5m away on a 2m arm cannot converge within tol."""
    rt.reset()
    with pytest.raises(IKConvergenceError):
        solve_position_ik(
            rt,
            ee_body="ee",
            arm_indices=[0, 1],
            target_xyz=np.array([5.0, 0.0, 0.0]),
            seed=np.zeros(2),
            max_iter=50,
        )


def test_ik_unknown_body_raises_keyerror(rt: MuJoCoRuntime) -> None:
    rt.reset()
    with pytest.raises(KeyError):
        solve_position_ik(
            rt,
            ee_body="nonexistent",
            arm_indices=[0, 1],
            target_xyz=np.zeros(3),
            seed=np.zeros(2),
        )


def test_ik_seed_shape_validated(rt: MuJoCoRuntime) -> None:
    rt.reset()
    with pytest.raises(ValueError):
        solve_position_ik(
            rt,
            ee_body="ee",
            arm_indices=[0, 1],
            target_xyz=np.zeros(3),
            seed=np.zeros(7),  # wrong: rt.nq is 2
        )


def test_ik_empty_arm_indices_rejected(rt: MuJoCoRuntime) -> None:
    rt.reset()
    with pytest.raises(ValueError):
        solve_position_ik(
            rt,
            ee_body="ee",
            arm_indices=[],
            target_xyz=np.zeros(3),
            seed=np.zeros(2),
        )


def test_ik_does_not_mutate_runtime_state(rt: MuJoCoRuntime) -> None:
    """Solver must restore qpos on exit even on success."""
    rt.reset()
    seed = np.array([0.2, -0.3])
    rt.set_qpos(seed)
    state_before = rt.read_state()
    solve_position_ik(
        rt,
        ee_body="ee",
        arm_indices=[0, 1],
        target_xyz=np.array([1.0, 0.0, -1.0]),
        seed=seed,
    )
    state_after = rt.read_state()
    np.testing.assert_allclose(state_after.qpos, state_before.qpos, atol=1e-12)

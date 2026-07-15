"""Smoke tests for the same-process MuJoCo runtime wrapper.

Skip the whole module if mujoco is not installed (the runtime is gated behind
the optional [sim] extra). Tests use the small inline pendulum XML to keep
them fast and asset-free.
"""

from __future__ import annotations

import numpy as np
import pytest

mujoco = pytest.importorskip("mujoco", reason="aeros[sim] extra not installed")

from aeros.sim import MuJoCoLoadError, MuJoCoRuntime  # noqa: E402

# Tiny self-contained MJCF: a pendulum hanging from origin with one hinge joint
# and one position actuator. nq=1, nv=1, nu=1.
_PENDULUM_XML = """
<mujoco model="pendulum">
  <option timestep="0.005" gravity="0 0 -9.81"/>
  <worldbody>
    <body name="link" pos="0 0 0">
      <joint name="hinge" type="hinge" axis="0 1 0" damping="0.1"/>
      <inertial pos="0 0 -0.5" mass="1" diaginertia="0.1 0.1 0.001"/>
      <geom name="rod" type="capsule" fromto="0 0 0  0 0 -1" size="0.04"/>
      <site name="tip" pos="0 0 -1"/>
    </body>
  </worldbody>
  <actuator>
    <position name="hinge_act" joint="hinge" kp="50"/>
  </actuator>
</mujoco>
"""


@pytest.fixture()
def rt() -> MuJoCoRuntime:
    return MuJoCoRuntime.from_xml_string(_PENDULUM_XML)


def test_loads_inline_xml(rt: MuJoCoRuntime) -> None:
    assert rt.nq == 1
    assert rt.nv == 1
    assert rt.nu == 1
    assert rt.timestep == pytest.approx(0.005)


def test_invalid_xml_raises_load_error() -> None:
    with pytest.raises(MuJoCoLoadError):
        MuJoCoRuntime.from_xml_string("<not-mjcf>broken</not-mjcf>")


def test_missing_path_raises_load_error(tmp_path) -> None:
    with pytest.raises(MuJoCoLoadError):
        MuJoCoRuntime.from_path(tmp_path / "does_not_exist.xml")


def test_step_advances_time(rt: MuJoCoRuntime) -> None:
    state0 = rt.read_state()
    rt.step(n=10)
    state1 = rt.read_state()
    assert state1.time > state0.time
    assert state1.time == pytest.approx(state0.time + 10 * rt.timestep)


def test_step_for_duration(rt: MuJoCoRuntime) -> None:
    state0 = rt.read_state()
    rt.step_for(0.05)  # 50ms with timestep 5ms = 10 steps
    state1 = rt.read_state()
    assert state1.time == pytest.approx(state0.time + 0.05, rel=1e-2)


def test_set_qpos_and_forward(rt: MuJoCoRuntime) -> None:
    """Setting qpos and then reading it back must round-trip."""
    target = np.array([0.5])
    rt.set_qpos(target)
    state = rt.read_state()
    assert state.qpos[0] == pytest.approx(0.5)


def test_set_ctrl_with_wrong_shape_raises(rt: MuJoCoRuntime) -> None:
    with pytest.raises(ValueError):
        rt.set_ctrl(np.array([0.1, 0.2]))  # nu=1 expected


def test_set_qpos_with_wrong_shape_raises(rt: MuJoCoRuntime) -> None:
    with pytest.raises(ValueError):
        rt.set_qpos(np.array([0.1, 0.2]))  # nq=1 expected


def test_actuator_pushes_joint_toward_target(rt: MuJoCoRuntime) -> None:
    """Setting a positive position target produces a positive joint velocity.

    We don't assert convergence (gravity vs kp tuning is not the runtime's
    concern) — only that the actuator command is actually applied to the
    underlying physics, so qvel changes sign in the expected direction.
    """
    rt.reset()
    rt.set_ctrl(np.array([1.0]))  # positive setpoint
    rt.step(n=10)
    state = rt.read_state()
    assert state.qvel[0] > 0.0, (
        f"qvel[0] should be positive after positive ctrl, got {state.qvel[0]}"
    )


def test_site_xpos_reads_kinematics(rt: MuJoCoRuntime) -> None:
    """At qpos=0 the pendulum tip hangs at z=-1 (rod fromto 0 0 0  0 0 -1)."""
    rt.reset()
    rt.set_qpos(np.array([0.0]))
    tip = rt.site_xpos("tip")
    np.testing.assert_allclose(tip, [0.0, 0.0, -1.0], atol=1e-6)


def test_unknown_body_raises_keyerror(rt: MuJoCoRuntime) -> None:
    with pytest.raises(KeyError):
        rt.body_xpos("nonexistent")

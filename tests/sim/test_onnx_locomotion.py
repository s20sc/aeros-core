"""Acceptance: the G1 ONNX locomotion controller produces real motion.

Two layers:
* Pure ONNX I/O contract — verify the bundled
  `bridge/configs/g1_policy.onnx` loads, takes a 103-dim observation,
  emits a 29-dim action.
* End-to-end with a fresh MuJoCo sim against the menagerie
  `unitree_g1/scene_mjx.xml` — set a forward Twist for ~2 seconds of
  sim time, assert the pelvis x advanced by at least 0.1 m. Bipedal
  locomotion under a learned policy is noisy; the threshold is
  generous to tolerate gait phase + drift compensation transients.

These tests live under `tests/sim/` and require MuJoCo + onnxruntime;
they are excluded from the daemon-friendly pytest invocation in
the test-execution discipline because GLFW / OpenGL + the ONNX runtime can be flaky
under sandboxed environments. Run interactively or with
`MUJOCO_GL=egl` to verify.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

_REPO_ROOT = Path(__file__).resolve().parents[2]
_POLICY_PATH = _REPO_ROOT / "bridge" / "configs" / "g1_policy.onnx"


@pytest.fixture(scope="module")
def policy_path() -> Path:
    if not _POLICY_PATH.exists():
        pytest.skip(f"policy weights missing at {_POLICY_PATH}")
    return _POLICY_PATH


def test_onnx_io_contract(policy_path: Path) -> None:
    """The bundled policy expects (1, 103) and emits (1, 29)."""
    import onnxruntime as ort

    sess = ort.InferenceSession(str(policy_path), providers=["CPUExecutionProvider"])
    inputs = sess.get_inputs()
    outputs = sess.get_outputs()
    assert len(inputs) == 1
    assert inputs[0].name == "obs"
    assert inputs[0].shape == [1, 103]
    assert len(outputs) == 1
    assert outputs[0].name == "continuous_actions"
    assert outputs[0].shape == [1, 29]

    obs = np.zeros((1, 103), dtype=np.float32)
    action = sess.run(["continuous_actions"], {"obs": obs})[0]
    assert action.shape == (1, 29)
    assert action.dtype == np.float32


def test_twist_command_thread_safety_and_deadline() -> None:
    """TwistCommand returns zeros past the deadline; copy isolates writes."""
    from aeros.sim.onnx_locomotion import TwistCommand

    twist = TwistCommand()

    # Initial: zeros.
    assert np.allclose(twist.get_command(), 0.0)

    # Inside the window: returns set value.
    twist.set(0.5, 0.0, 0.0, duration_s=10.0)
    cmd = twist.get_command()
    assert np.allclose(cmd, [0.5, 0.0, 0.0])

    # The returned array is a copy — mutating it does not corrupt the
    # holder (the G1 obs builder mutates `command` in-place to apply
    # drift compensation, so the holder must not share storage).
    cmd[0] = 99.0
    assert np.allclose(twist.get_command()[0], 0.5)

    # Past the deadline: zeros.
    twist.set(0.5, 0.0, 0.0, duration_s=-1.0)
    assert np.allclose(twist.get_command(), 0.0)

    # Explicit clear short-circuits even an in-window command.
    twist.set(0.5, 0.0, 0.0, duration_s=10.0)
    twist.clear()
    assert np.allclose(twist.get_command(), 0.0)


def _menagerie_scene_xml() -> Path:
    """Locate scene_mjx.xml from robot_descriptions cache."""
    try:
        from robot_descriptions.g1_mj_description import MJCF_PATH
    except ImportError:
        pytest.skip("robot_descriptions[sim] not installed")
    # MJCF_PATH is g1.xml; scene_mjx.xml is its sibling.
    candidate = Path(MJCF_PATH).parent / "scene_mjx.xml"
    if not candidate.exists():
        pytest.skip(f"scene_mjx.xml missing at {candidate}")
    return candidate


def test_g1_walks_forward_under_policy(policy_path: Path) -> None:
    """Set Twist (vx=0.5, 0, 0); after 2s the pelvis x should advance ≥0.1m."""
    import mujoco

    from aeros.sim.onnx_locomotion import (
        G1_ACTION_SCALE,
        G1_CTRL_DT,
        G1_DRIFT_COMPENSATION,
        G1_N_SUBSTEPS,
        G1_SIM_DT,
        G1OnnxController,
        TwistCommand,
    )

    scene_xml = _menagerie_scene_xml()
    model = mujoco.MjModel.from_xml_path(str(scene_xml))
    model.opt.timestep = G1_SIM_DT
    data = mujoco.MjData(model)

    home_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_KEY, "home")
    if home_id < 0:
        pytest.skip("scene_mjx.xml has no 'home' keyframe (upstream regression?)")
    mujoco.mj_resetDataKeyframe(model, data, home_id)

    twist = TwistCommand()
    default_angles = np.array(model.key_qpos[home_id][7:])

    policy = G1OnnxController(
        policy_path=str(policy_path),
        default_angles=default_angles,
        ctrl_dt=G1_CTRL_DT,
        n_substeps=G1_N_SUBSTEPS,
        action_scale=G1_ACTION_SCALE,
        twist=twist,
        drift_compensation=G1_DRIFT_COMPENSATION,
    )

    # Hook the policy into MuJoCo's control callback.
    mujoco.set_mjcb_control(policy.get_control)
    try:
        twist.set(vx=0.5, vy=0.0, vyaw=0.0, duration_s=4.0)

        x_start = float(data.qpos[0])
        n_sim_ticks = int(2.0 / G1_SIM_DT)
        for _ in range(n_sim_ticks):
            mujoco.mj_step(model, data)
        x_end = float(data.qpos[0])
    finally:
        # Restore — set_mjcb_control is process-global state. Leaving
        # our callback wired in would corrupt every subsequent test
        # that constructs an unrelated MuJoCo runtime.
        mujoco.set_mjcb_control(None)

    advanced = x_end - x_start
    assert advanced >= 0.1, (
        f"G1 pelvis advanced only {advanced:.3f} m under Twist(vx=0.5) "
        f"over 2s — expected ≥0.1 m. Policy not driving the actuators?"
    )
    # The robot should not have face-planted: pelvis z above 0.4 m.
    assert float(data.qpos[2]) > 0.4, f"G1 pelvis z={data.qpos[2]:.3f} m after 2s — fell over."

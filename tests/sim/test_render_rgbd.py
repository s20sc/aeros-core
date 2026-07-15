"""SimulatedFrankaRobot.render_rgbd() — observer camera + offscreen render.

``render_rgbd`` opens a real OpenGL context via GLFW (the offscreen
MuJoCo renderer still needs the GL stack initialised). On hosts without
X11/Wayland — the headless test daemon, headless CI — that segfaults (rc=134)
mid-test and the nightly verifier marks the suite red. The module-level
gate below mirrors ``tests/runtime/test_franka_render_thread_safety.py``:
skip cleanly when no display is reachable, then probe
``glfw.init()`` to also catch the "display present but unreachable"
case.
"""

from __future__ import annotations

import os

import numpy as np
import pytest

#  / the test-execution discipline — auto-skip when no display is reachable.
# A missing $DISPLAY (and no Wayland socket) is the daemon/headless case
# that has historically segfaulted. When $DISPLAY is set we still probe
# glfw.init() to catch broken forwards (e.g. DISPLAY=":0" with no X
# server, ssh forward dropped) before MuJoCo touches the GL stack.
if not os.environ.get("DISPLAY") and not os.environ.get("WAYLAND_DISPLAY"):
    pytest.skip(
        "no X11/Wayland display — GLFW renderer would segfault; see the test-execution discipline / ",
        allow_module_level=True,
    )

_glfw = pytest.importorskip(
    "glfw",
    reason="glfw not installed — see the test-execution discipline / ",
)
try:
    _glfw_ok = bool(_glfw.init())
except Exception:  # noqa: BLE001 — glfw bindings raise opaque errors on broken displays
    _glfw_ok = False
if not _glfw_ok:
    pytest.skip(
        "glfw.init() failed — display present but GL unreachable; see the test-execution discipline / ",
        allow_module_level=True,
    )
_glfw.terminate()

pytest.importorskip("mujoco", reason="aeros[sim] extra not installed")
pytest.importorskip("rerun", reason="rerun-sdk not installed")
pytest.importorskip("robot_descriptions", reason="robot_descriptions not installed")

from aeros.sim.franka_robot import (  # noqa: E402
    _PERCEPTION_DEFAULT_HEIGHT,
    _PERCEPTION_DEFAULT_WIDTH,
    SimulatedFrankaRobot,
)


@pytest.fixture(scope="module")
def robot() -> SimulatedFrankaRobot:
    bot = SimulatedFrankaRobot(viewer_mode="none", application_id="test-render-rgbd")
    yield bot
    bot.shutdown()


def test_render_rgbd_returns_expected_shapes(robot: SimulatedFrankaRobot) -> None:
    out = robot.render_rgbd(width=320, height=240)

    assert set(out.keys()) == {"rgb", "depth", "camera_info"}
    assert out["rgb"].shape == (240, 320, 3)
    assert out["rgb"].dtype == np.uint8
    assert out["depth"].shape == (240, 320)
    assert out["depth"].dtype == np.float32

    ci = out["camera_info"]
    assert ci["width"] == 320
    assert ci["height"] == 240
    # 45° vertical FOV at 240 rows → fy = 120 / tan(22.5°) ≈ 289.7.
    assert ci["fy"] == pytest.approx(289.7, rel=0.01)
    assert ci["fx"] == ci["fy"]
    assert ci["cx"] == 160.0
    assert ci["cy"] == 120.0
    assert ci["frame"] == "world"


def test_render_rgbd_camera_pose_matches_scene(robot: SimulatedFrankaRobot) -> None:
    out = robot.render_rgbd(width=64, height=64)
    ci = out["camera_info"]

    # Camera positioned per workshop scene XML.
    assert ci["camera_pos"] == pytest.approx([0.5, -0.7, 0.8], abs=1e-6)

    # Rotation matrix is orthonormal with det=+1.
    R = ci["R_cw"]
    assert R.shape == (3, 3)
    assert np.linalg.det(R) == pytest.approx(1.0, abs=1e-6)
    assert np.allclose(R @ R.T, np.eye(3), atol=1e-6)

    # OpenCV optical convention: z column (forward) points from camera
    # toward the worktable (~+y, slightly -z). Worktable body is at
    # roughly (0.55, 0, 0.21) so view_dir ≈ (0.05, 0.7, -0.59) normed.
    forward = R[:, 2]
    expected = np.array([0.55 - 0.5, 0.0 - (-0.7), 0.21 - 0.8])
    expected /= np.linalg.norm(expected)
    # Tolerance is loose because MuJoCo aims at the body's CoM and the
    # worktable has internal offsets — we only assert the camera looks
    # roughly toward the table.
    assert forward @ expected > 0.95


def test_render_rgbd_depth_in_metric_meters(robot: SimulatedFrankaRobot) -> None:
    out = robot.render_rgbd(width=160, height=120)
    depth = out["depth"]

    # Camera is ~0.6m above-and-back of the worktable; finite values
    # should land inside [0.3, 5.0] m for the bare workshop scene.
    finite = depth[np.isfinite(depth)]
    assert finite.size > 0
    assert finite.min() > 0.3
    assert finite.max() < 5.0


def test_render_rgbd_2d_to_3d_unprojection_lands_in_world(
    robot: SimulatedFrankaRobot,
) -> None:
    """Picking the closest pixel and unprojecting produces a 3D point in
    front of the camera with a sensible world location (table area)."""
    out = robot.render_rgbd(width=160, height=120)
    depth = out["depth"]
    ci = out["camera_info"]

    v, u = np.unravel_index(int(np.argmin(depth)), depth.shape)
    d = float(depth[v, u])

    x_cam = (float(u) - ci["cx"]) * d / ci["fx"]
    y_cam = (float(v) - ci["cy"]) * d / ci["fy"]
    z_cam = d
    point_world = ci["R_cw"] @ np.array([x_cam, y_cam, z_cam]) + ci["camera_pos"]

    # Closest visible point should be in front of the camera (closer to
    # the world origin in y than the camera) and at table-ish height
    # (between floor and ~0.5m).
    assert point_world[1] > -0.7  # closer to lookat than camera
    assert -0.1 < point_world[2] < 0.6


def test_render_rgbd_renderer_reused_across_calls(
    robot: SimulatedFrankaRobot,
) -> None:
    """Two consecutive calls at the same dims reuse the cached renderer."""
    robot.render_rgbd(width=128, height=128)
    first_renderer = robot._renderer  # noqa: SLF001 — internal probe
    robot.render_rgbd(width=128, height=128)
    assert robot._renderer is first_renderer  # noqa: SLF001


def test_render_rgbd_renderer_replaced_on_dimension_change(
    robot: SimulatedFrankaRobot,
) -> None:
    robot.render_rgbd(width=128, height=128)
    first_renderer = robot._renderer  # noqa: SLF001
    robot.render_rgbd(width=160, height=160)
    assert robot._renderer is not first_renderer  # noqa: SLF001


def test_render_rgbd_default_dimensions() -> None:
    """The default width/height match the documented perception defaults."""
    bot = SimulatedFrankaRobot(viewer_mode="none", application_id="test-defaults")
    try:
        out = bot.render_rgbd()
        ci = out["camera_info"]
        assert ci["width"] == _PERCEPTION_DEFAULT_WIDTH
        assert ci["height"] == _PERCEPTION_DEFAULT_HEIGHT
    finally:
        bot.shutdown()

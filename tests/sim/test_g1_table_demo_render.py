"""G1 tabletop demo scene: loads with all objects, renders a decodable mp4.

The render path needs a working offscreen GL context (EGL/osmesa/glfw). On a
GL-less CI runner that is unavailable, so the whole module env-gates on
``offscreen_render_available()`` — a legitimate environment gate, not a masking
skip: on a host with GL the gate passes and the test really renders an mp4 of
the G1 performing a scripted bimanual motion and decodes it back.
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

pytest.importorskip("mujoco", reason="aeros[sim] extra not installed")
pytest.importorskip("robot_descriptions", reason="robot_descriptions not installed")

from aeros.sim.g1_scene import (  # noqa: E402
    load_g1_demo_scene,
    make_bimanual_demo_controller,
)
from aeros.sim.render import (  # noqa: E402
    init_offscreen_gl,
    offscreen_render_available,
    render_episode,
)

if not offscreen_render_available():
    pytest.skip(
        "no offscreen GL backend (EGL/osmesa/glfw) — render would fail",
        allow_module_level=True,
    )

_OBJECTS = ("bottle", "cup", "plate", "bowl")


def _decode_frame_count(path: Path, width: int, height: int) -> int:
    ffmpeg = shutil.which("ffmpeg")
    assert ffmpeg is not None, "ffmpeg required to decode the render output"
    proc = subprocess.run(
        [ffmpeg, "-loglevel", "error", "-i", str(path), "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
        capture_output=True,
        check=True,
    )
    return len(proc.stdout) // (width * height * 3)


def test_demo_scene_loads_fixed_base_with_all_objects() -> None:
    import mujoco

    runtime = load_g1_demo_scene()
    model = runtime.model

    # The pelvis freejoint was removed: the model is fixed-base, so the two
    # arms (and dexterous hands) account for all DoF — no 7-DoF free joint.
    free_joints = [j for j in range(model.njnt) if model.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE]
    assert not free_joints, "demo scene base should be fixed (no free joint)"
    # Both arm end-effector bodies are present.
    for body in ("left_wrist_yaw_link", "right_wrist_yaw_link"):
        assert mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, body) >= 0

    # All four objects are present as bodies and sit on the chest-high counter
    # top (raised into the arms' reachable envelope, z ~ 0.95).
    for name in _OBJECTS:
        bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)
        assert bid >= 0, f"object body {name!r} missing from scene"
        pos = model.body_pos[bid]
        assert 0.30 < pos[0] < 0.75, f"{name} x out of counter range: {pos}"
        assert 0.85 < pos[2] < 1.15, f"{name} z not on counter: {pos}"

    # The demo camera the harness films from must exist.
    assert mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "demo_cam") >= 0


def test_render_bimanual_episode_writes_decodable_mp4(tmp_path: Path) -> None:
    init_offscreen_gl()
    runtime = load_g1_demo_scene()

    out = tmp_path / "g1_table_demo.mp4"
    controller = make_bimanual_demo_controller(runtime.model, n_frames=60)
    result = render_episode(
        runtime,
        out,
        camera="demo_cam",
        controller=controller,
        n_frames=60,
        width=640,
        height=480,
        fps=30,
    )

    assert result.path == out
    assert out.is_file() and out.stat().st_size > 0
    assert result.n_frames == 60
    assert (result.width, result.height) == (640, 480)

    decoded = _decode_frame_count(out, 640, 480)
    assert decoded == 60, f"expected 60 decoded frames, got {decoded}"

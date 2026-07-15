"""Headless render harness smoke — scene loads, objects present, mp4 decodes.

The render path needs a working offscreen GL context (EGL/osmesa/glfw). On a
GL-less CI runner that is unavailable, so the whole module env-gates on
``offscreen_render_available()`` — a legitimate environment gate, not a
masking skip: on a host with GL (the rog dev box) the gate passes and the
test really renders an mp4 and decodes it back.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("mujoco", reason="aeros[sim] extra not installed")
pytest.importorskip("robot_descriptions", reason="robot_descriptions not installed")

from aeros.sim.render import (  # noqa: E402
    init_offscreen_gl,
    load_demo_scene,
    offscreen_render_available,
    render_episode,
    write_mp4,
)

if not offscreen_render_available():
    pytest.skip(
        "no offscreen GL backend (EGL/osmesa/glfw) — render would fail",
        allow_module_level=True,
    )

_OBJECTS = ("bottle", "cup", "plate", "bowl")


def _decode_frame_count(path: Path, width: int, height: int) -> int:
    """Decode the mp4 back to raw rgb24 via ffmpeg and count whole frames.

    Proves the file is a real, decodable video (not just bytes on disk).
    """
    import shutil

    ffmpeg = shutil.which("ffmpeg")
    assert ffmpeg is not None, "ffmpeg required to decode the render output"
    proc = subprocess.run(
        [ffmpeg, "-loglevel", "error", "-i", str(path), "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
        capture_output=True,
        check=True,
    )
    return len(proc.stdout) // (width * height * 3)


def test_demo_scene_loads_with_all_objects() -> None:
    import mujoco

    runtime = load_demo_scene()
    model = runtime.model

    # Panda came in via the include (9 DOF: 7 arm + 2 fingers).
    assert runtime.nq == 9
    assert runtime.nu == 8

    # All four tabletop objects are present as bodies and sit on the table
    # top (z ~0.23) at sensible reachable positions in front of the robot.
    for name in _OBJECTS:
        bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)
        assert bid >= 0, f"object body {name!r} missing from scene"
        pos = model.body_pos[bid]
        assert 0.35 < pos[0] < 0.75, f"{name} x out of table range: {pos}"
        assert 0.20 < pos[2] < 0.40, f"{name} z not on table: {pos}"

    # The demo camera the harness films from must exist.
    cam = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "demo_cam")
    assert cam >= 0


def test_render_episode_writes_decodable_mp4(tmp_path: Path) -> None:
    init_offscreen_gl()
    runtime = load_demo_scene()
    # Seed the panda home keyframe so the arm renders in a natural pose.
    runtime.set_qpos(np.array(runtime.model.key_qpos[0], copy=True))

    out = tmp_path / "smoke.mp4"
    result = render_episode(
        runtime,
        out,
        camera="demo_cam",
        n_frames=12,
        width=320,
        height=240,
        fps=15,
    )

    assert result.path == out
    assert out.is_file()
    assert out.stat().st_size > 0
    assert result.n_frames == 12

    decoded = _decode_frame_count(out, 320, 240)
    assert decoded == 12, f"expected 12 decoded frames, got {decoded}"


def test_write_mp4_rejects_empty() -> None:
    with pytest.raises(ValueError, match="no frames"):
        write_mp4([], "/tmp/never_written.mp4")


def test_load_demo_scene_resolves_relative_include(tmp_path: Path) -> None:
    """A custom --scene with a relative <include> compiles.

    The plain-scene path must load from the file so MuJoCo resolves relative
    includes against the scene's own directory. Loading via from_xml_string
    (no base dir) cannot find ``parts.xml`` and fails — this guards that
    regression for arbitrary ``--scene`` inputs that ship sibling assets.
    """
    import mujoco

    (tmp_path / "parts.xml").write_text(
        "<mujoco><worldbody>"
        '<geom name="inc_box" type="box" size="0.1 0.1 0.1"/>'
        "</worldbody></mujoco>",
        encoding="utf-8",
    )
    scene = tmp_path / "scene.xml"
    scene.write_text(
        '<mujoco model="rel_inc"><include file="parts.xml"/>'
        "<worldbody>"
        '<camera name="c" pos="0 -1 0" xyaxes="1 0 0 0 0 1"/>'
        "</worldbody></mujoco>",
        encoding="utf-8",
    )

    runtime = load_demo_scene(scene)
    bid = mujoco.mj_name2id(runtime.model, mujoco.mjtObj.mjOBJ_GEOM, "inc_box")
    assert bid >= 0, "relative <include> body missing — scene dir not resolved"


def test_render_episode_streams_mp4_and_gif(tmp_path: Path) -> None:
    """Streaming render produces a decodable mp4 + companion gif.

    Exercises the per-frame stream-into-ffmpeg path (no whole-episode frame
    buffer) for both sinks at once; the gif tee shares the same frames.
    """
    init_offscreen_gl()
    runtime = load_demo_scene()
    runtime.set_qpos(np.array(runtime.model.key_qpos[0], copy=True))

    out = tmp_path / "stream.mp4"
    result = render_episode(
        runtime,
        out,
        camera="demo_cam",
        n_frames=24,
        width=160,
        height=120,
        fps=12,
        also_gif=True,
    )

    assert result.n_frames == 24
    assert out.is_file() and out.stat().st_size > 0
    assert _decode_frame_count(out, 160, 120) == 24

    assert result.gif_path is not None
    assert result.gif_path.is_file() and result.gif_path.stat().st_size > 0


def test_render_episode_rejects_zero_frames() -> None:
    init_offscreen_gl()
    runtime = load_demo_scene()
    with pytest.raises(ValueError, match="n_frames"):
        render_episode(runtime, "/tmp/never_written_zero.mp4", n_frames=0)

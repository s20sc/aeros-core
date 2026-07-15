"""Headless MuJoCo offscreen render harness → mp4 (+ optional gif).

This is the Stage-1 visual foundation: given a scene + a scripted control
loop, step the simulation, grab each frame from a named camera via MuJoCo's
offscreen ``Renderer``, and encode the result to an mp4 an investor can watch.

GL backend: the renderer needs an OpenGL context. On a headless host (no
``$DISPLAY``) we select an offscreen backend — EGL first (the rog dev box has
a GPU), osmesa as the software fallback — by setting ``MUJOCO_GL`` before the
first ``Renderer`` is created. An explicit ``MUJOCO_GL`` in the environment is
always respected. ``offscreen_render_available()`` performs the probe and is
the gate the render tests use to ``skipif`` cleanly on a GL-less CI runner.

Encoding: frames are piped as raw rgb24 to ``ffmpeg`` (resolved from ``PATH``,
or from ``imageio-ffmpeg``'s bundled binary if installed). ffmpeg is LGPL/GPL,
not AGPL, so it is clean under the AEROS commercial-IP license model. No
heavyweight Python video dependency is required; mujoco + numpy + a system
ffmpeg are enough.
"""

from __future__ import annotations

import contextlib
import logging
import os
import shutil
import subprocess
import threading
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from aeros.sim.mujoco_runtime import MuJoCoRuntime

# On a display-less host mujoco's default glfw backend eagerly initialises
# X11 the instant mujoco is imported and *hard-aborts* the process (an
# uncatchable libc++ recursive-init) when there is no DISPLAY. Lock in an
# offscreen backend BEFORE mujoco can be imported from anywhere — so a
# downstream ``import aeros.sim.render`` followed by use (e.g. load_demo_scene)
# without first calling init_offscreen_gl() degrades to a clean probe instead
# of a core dump. A user-set MUJOCO_GL or a present display is always
# respected; the egl→osmesa fallback in init_offscreen_gl() still runs because
# we remember that *we* planted this default (see _GL_AUTODEFAULTED).
_GL_AUTODEFAULTED = False
if (
    not os.environ.get("MUJOCO_GL")
    and not os.environ.get("DISPLAY")
    and not os.environ.get("WAYLAND_DISPLAY")
):
    os.environ["MUJOCO_GL"] = "egl"
    _GL_AUTODEFAULTED = True

if TYPE_CHECKING:
    from numpy.typing import NDArray

logger = logging.getLogger(__name__)

# Default demo scene shipped alongside the workshop scene.
_DEMO_SCENE = (
    Path(__file__).resolve().parents[3] / "bridge" / "configs" / "scenes" / "franka_table_demo.xml"
)

_PANDA_PLACEHOLDER = "@@PANDA_XML@@"

# Default render dims (task floor is >=640x480).
DEFAULT_WIDTH = 640
DEFAULT_HEIGHT = 480
DEFAULT_FPS = 30
# Gifs play back slower; the optional companion gif uses this fps.
_GIF_FPS = 15

# A controller is called once per frame with (frame_index, runtime) and is
# expected to set actuator commands via runtime.set_ctrl(). Returning nothing.
Controller = Callable[[int, MuJoCoRuntime], None]


@dataclass(frozen=True)
class RenderResult:
    """Outcome of a render_episode() call."""

    path: Path
    n_frames: int
    width: int
    height: int
    fps: int
    gif_path: Path | None = None

    @property
    def duration_s(self) -> float:
        return self.n_frames / self.fps if self.fps else 0.0


# ----- GL backend selection ----- #


def _candidate_backends() -> list[str | None]:
    """Ordered offscreen GL backends to try.

    A user-set MUJOCO_GL wins outright. The offscreen default we may have
    planted at import (``_GL_AUTODEFAULTED``) does NOT count as explicit, so
    the egl→osmesa fallback still runs under it. Otherwise: with no display,
    prefer EGL (GPU box) then osmesa (software). With a display present, leave
    the choice to MuJoCo (glfw) by yielding ``None``.
    """
    explicit = os.environ.get("MUJOCO_GL")
    if explicit and not _GL_AUTODEFAULTED:
        return [explicit]
    headless = not os.environ.get("DISPLAY") and not os.environ.get("WAYLAND_DISPLAY")
    if headless:
        return ["egl", "osmesa"]
    return [None]


def _probe_backend(backend: str | None) -> bool:
    """Try to build + render a 1-frame offscreen context for *backend*."""
    import mujoco

    if backend is not None:
        os.environ["MUJOCO_GL"] = backend
    model = mujoco.MjModel.from_xml_string(
        '<mujoco><worldbody><geom type="box" size=".1 .1 .1"/>'
        '<camera name="c" pos="0 -1 0" xyaxes="1 0 0 0 0 1"/></worldbody></mujoco>'
    )
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    renderer = mujoco.Renderer(model, height=48, width=48)
    try:
        renderer.update_scene(data, camera="c")
        frame = renderer.render()
        return bool(frame.shape == (48, 48, 3))
    finally:
        renderer.close()


def init_offscreen_gl() -> str:
    """Select + lock a working offscreen GL backend for the process.

    Returns the chosen ``MUJOCO_GL`` value (e.g. ``"egl"``). Raises
    ``RuntimeError`` if no candidate backend can render — the caller (or the
    test gate) treats that as "no offscreen GL here".
    """
    errors: list[str] = []
    for backend in _candidate_backends():
        try:
            if _probe_backend(backend):
                chosen = os.environ.get("MUJOCO_GL", backend or "glfw")
                logger.info("offscreen GL backend: %s", chosen)
                return chosen
        except Exception as exc:  # noqa: BLE001 — GL errors are opaque, try the next backend
            errors.append(f"{backend or 'glfw'}: {exc}")
            # Clear a failed explicit-less attempt so the next candidate is clean.
            if backend is not None and os.environ.get("MUJOCO_GL") == backend:
                del os.environ["MUJOCO_GL"]
    # Every candidate failed. If we planted an offscreen default at import,
    # restore it so a later stray ``import mujoco`` on this headless host still
    # avoids the glfw X11 abort rather than dying after this point.
    if _GL_AUTODEFAULTED and not os.environ.get("MUJOCO_GL"):
        os.environ["MUJOCO_GL"] = "egl"
    raise RuntimeError(
        "no usable offscreen GL backend (tried "
        f"{[b or 'glfw' for b in _candidate_backends()]}): {'; '.join(errors)}"
    )


def offscreen_render_available() -> bool:
    """True if an offscreen MuJoCo render works here (for test skipif gates)."""
    try:
        init_offscreen_gl()
        return True
    except Exception:  # noqa: BLE001 — any failure means "not available"
        return False


# ----- scene loading ----- #


def load_demo_scene(
    scene_path: str | Path | None = None,
    *,
    panda_xml_path: str | None = None,
) -> MuJoCoRuntime:
    """Compile the table demo scene, substituting the panda asset path.

    Mirrors SimulatedFrankaRobot's workshop loader: ``@@PANDA_XML@@`` in the
    scene is replaced with the absolute path to panda.xml from the
    robot_descriptions cache, and the substituted scene is materialised next
    to panda.xml so MuJoCo's relative ``meshdir="assets"`` resolves. Reuses
    MuJoCoRuntime for the actual compile + step machinery.
    """
    scene = Path(scene_path) if scene_path is not None else _DEMO_SCENE
    if not scene.is_file():
        raise FileNotFoundError(f"demo scene not found: {scene}")

    if panda_xml_path is None:
        from robot_descriptions import panda_mj_description

        panda_xml_path = panda_mj_description.MJCF_PATH

    xml = scene.read_text(encoding="utf-8")
    if _PANDA_PLACEHOLDER in xml:
        panda_dir = Path(panda_xml_path).parent
        xml = xml.replace(_PANDA_PLACEHOLDER, panda_xml_path)
        materialised = panda_dir / ".aeros_table_demo_scene.xml"
        materialised.write_text(xml, encoding="utf-8")
        return MuJoCoRuntime.from_path(materialised)
    # Plain scene (no panda placeholder): compile straight from the file so
    # MuJoCo resolves the scene's own relative <include>/meshdir against the
    # scene's directory. from_xml_string() has no base dir, so a scene that
    # uses relative includes or meshes would fail to find them.
    return MuJoCoRuntime.from_path(scene)


# ----- encoding ----- #


def _find_ffmpeg() -> str | None:
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg

        return str(imageio_ffmpeg.get_ffmpeg_exe())
    except Exception:  # noqa: BLE001 — optional dependency
        return None


def _require_ffmpeg() -> str:
    ffmpeg = _find_ffmpeg()
    if ffmpeg is None:
        raise RuntimeError(
            "ffmpeg not found on PATH and imageio-ffmpeg not installed; "
            "install ffmpeg or `pip install imageio-ffmpeg`"
        )
    return ffmpeg


def _mp4_command(ffmpeg: str, w: int, h: int, fps: int, out: Path) -> list[str]:
    return [
        ffmpeg,
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{w}x{h}",
        "-r",
        str(fps),
        "-i",
        "-",
        "-an",
        # Pad to even dimensions so yuv420p/H.264 is happy with odd inputs.
        "-vf",
        "pad=ceil(iw/2)*2:ceil(ih/2)*2",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-loglevel",
        "error",
        str(out),
    ]


def _gif_command(ffmpeg: str, w: int, h: int, fps: int, out: Path) -> list[str]:
    return [
        ffmpeg,
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{w}x{h}",
        "-r",
        str(fps),
        "-i",
        "-",
        "-vf",
        "split[a][b];[a]palettegen[p];[b][p]paletteuse",
        "-loglevel",
        "error",
        str(out),
    ]


class _FfmpegSink:
    """A long-running ffmpeg process fed one raw rgb24 frame at a time.

    Frames are written to ffmpeg's stdin as they are produced, so a long
    episode never holds every frame (nor one giant concatenated buffer) in
    memory — peak memory is one frame, not the whole video. stderr is drained
    on a background thread so ffmpeg can never block on a full stderr pipe, and
    its tail is surfaced if ffmpeg exits non-zero (so a broken pipe doesn't
    silently produce a corrupt file). Use as a context manager: a clean exit
    flushes and validates the return code; an exception in the body reaps the
    process without masking the original error.
    """

    def __init__(self, cmd: list[str]) -> None:
        self._proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
        self._stderr: list[bytes] = []
        self._broken = False
        self._drain = threading.Thread(target=self._read_stderr, daemon=True)
        self._drain.start()

    def _read_stderr(self) -> None:
        stream = self._proc.stderr
        assert stream is not None
        for chunk in iter(lambda: stream.read(4096), b""):
            self._stderr.append(chunk)

    def write(self, frame: NDArray[np.uint8]) -> None:
        if self._broken:
            return
        stdin = self._proc.stdin
        assert stdin is not None
        try:
            stdin.write(np.ascontiguousarray(frame, dtype=np.uint8).tobytes())
        except BrokenPipeError:
            # ffmpeg exited early; stop feeding and let close() report stderr.
            self._broken = True

    def _stderr_tail(self) -> str:
        self._drain.join()
        return b"".join(self._stderr).decode("utf-8", "replace")[-500:]

    def close(self) -> None:
        if self._proc.stdin is not None:
            with contextlib.suppress(BrokenPipeError):
                self._proc.stdin.close()
        self._proc.wait()
        if self._proc.returncode != 0:
            raise RuntimeError(f"ffmpeg exited {self._proc.returncode}: {self._stderr_tail()}")

    def _abort(self) -> None:
        if self._proc.poll() is None:
            self._proc.terminate()
        with contextlib.suppress(Exception):
            self._proc.wait(timeout=5)

    def __enter__(self) -> _FfmpegSink:
        return self

    def __exit__(self, exc_type: object, *_: object) -> None:
        if exc_type is not None:
            self._abort()  # don't mask the in-flight error
            return
        self.close()
        return


def _encode_stream(
    frames: Iterable[NDArray[np.uint8]],
    cmd: list[str],
    out: Path,
) -> Path:
    out.parent.mkdir(parents=True, exist_ok=True)
    with _FfmpegSink(cmd) as sink:
        for frame in frames:
            sink.write(frame)
    return out


def write_mp4(
    frames: Sequence[NDArray[np.uint8]],
    path: str | Path,
    *,
    fps: int = DEFAULT_FPS,
) -> Path:
    """Encode RGB frames (each (H, W, 3) uint8) to an H.264 mp4.

    Frames are streamed into ffmpeg one at a time rather than concatenated, so
    encoding a long sequence does not balloon memory.
    """
    if not frames:
        raise ValueError("no frames to encode")
    ffmpeg = _require_ffmpeg()
    out = Path(path)
    h, w = frames[0].shape[:2]
    return _encode_stream(frames, _mp4_command(ffmpeg, w, h, fps, out), out)


def write_gif(
    frames: Sequence[NDArray[np.uint8]],
    path: str | Path,
    *,
    fps: int = 15,
) -> Path:
    """Encode RGB frames to a gif (lower fps; convenience for docs/chat)."""
    if not frames:
        raise ValueError("no frames to encode")
    ffmpeg = _require_ffmpeg()
    out = Path(path)
    h, w = frames[0].shape[:2]
    return _encode_stream(frames, _gif_command(ffmpeg, w, h, fps, out), out)


# ----- episode render ----- #


def render_episode(
    runtime: MuJoCoRuntime,
    out_path: str | Path,
    *,
    camera: str | int = -1,
    controller: Controller | None = None,
    n_frames: int = 120,
    steps_per_frame: int = 10,
    width: int = DEFAULT_WIDTH,
    height: int = DEFAULT_HEIGHT,
    fps: int = DEFAULT_FPS,
    also_gif: bool = False,
) -> RenderResult:
    """Step *runtime* for *n_frames*, capture each frame, write an mp4.

    ``controller(frame_index, runtime)`` is invoked before each frame's
    physics steps and is where a caller sets actuator commands (a scripted
    arm motion, an ECM episode, etc.). When ``controller`` is None the scene
    is rendered as it steps under its current ctrl (useful for a static
    establishing shot).

    The named ``camera`` must exist in the scene (e.g. ``"demo_cam"``);
    ``-1`` uses MuJoCo's free camera.

    Each frame is piped straight into ffmpeg as it is rendered — no frame
    buffer is accumulated — so memory stays flat regardless of episode length.
    """
    import mujoco

    if n_frames < 1:
        raise ValueError("n_frames must be >= 1")

    model: Any = runtime.model
    ffmpeg = _require_ffmpeg()
    mp4_out = Path(out_path)
    mp4_out.parent.mkdir(parents=True, exist_ok=True)
    gif_path = mp4_out.with_suffix(".gif") if also_gif else None

    n = 0
    with contextlib.ExitStack() as stack:
        renderer = stack.enter_context(
            contextlib.closing(mujoco.Renderer(model, height=height, width=width))
        )
        mp4_sink = stack.enter_context(
            _FfmpegSink(_mp4_command(ffmpeg, width, height, fps, mp4_out))
        )
        gif_sink = (
            stack.enter_context(
                _FfmpegSink(_gif_command(ffmpeg, width, height, _GIF_FPS, gif_path))
            )
            if gif_path is not None
            else None
        )
        for i in range(n_frames):
            if controller is not None:
                controller(i, runtime)
            runtime.step(n=steps_per_frame)
            runtime.forward()
            renderer.update_scene(runtime.data, camera=camera)
            frame = np.ascontiguousarray(renderer.render())
            mp4_sink.write(frame)
            if gif_sink is not None:
                gif_sink.write(frame)
            n += 1
        # Leaving the ExitStack flushes + closes each sink (raising if ffmpeg
        # failed) and closes the renderer.

    logger.info("rendered %d frames → %s", n, mp4_out)
    return RenderResult(
        path=mp4_out,
        n_frames=n,
        width=width,
        height=height,
        fps=fps,
        gif_path=gif_path,
    )

"""regression: render_rgbd must run on one pinned OS thread.

MuJoCo's offscreen ``Renderer`` creates an EGL/GLX OpenGL context that is
bound to whichever OS thread first touches it. The ECM v2 caller wraps
``render_rgbd`` in ``asyncio.to_thread``, which uses the default
``ThreadPoolExecutor`` — that pool spreads calls across multiple
workers, so the second render can land on a different OS thread, see an
invalid context, and silently produce a corrupt/black frame. Perception
v2 then falls back to v1 with reason ``render_failed``, which masks the
real bug as a benign fallback.

These tests pin the contract that all renderer interactions
(creation + render + close) execute on a single dedicated
``franka-render`` worker for the lifetime of the robot.

Located under ``tests/runtime/`` (not ``tests/sim/``) so the default CI
invocation (``pytest --ignore=tests/sim``) sees them; they skip cleanly
when the optional sim extras aren't installed.

The renderer eventually opens a real OpenGL context via GLFW. On hosts
without X11/Wayland (the headless test daemon, headless CI, etc.) GLFW
cannot attach to a display and the test process either core-dumps
(rc=134) or hangs in a retry loop. See the test-execution discipline and . The
module-level gate below auto-skips in those environments so the
canonical pytest recipe no longer needs an explicit
``--ignore=tests/runtime/test_franka_render_thread_safety.py``.
"""

from __future__ import annotations

import asyncio
import os
import threading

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

from aeros.sim.franka_robot import SimulatedFrankaRobot  # noqa: E402


@pytest.fixture
def robot() -> SimulatedFrankaRobot:
    bot = SimulatedFrankaRobot(
        viewer_mode="none",
        application_id="test-render-thread-safety",
    )
    yield bot
    bot.shutdown()


def test_render_rgbd_uses_dedicated_worker_thread(
    robot: SimulatedFrankaRobot,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Ten consecutive renders all run on the same ``franka-render`` thread."""
    seen_thread_names: list[str] = []
    real_worker = SimulatedFrankaRobot._render_rgbd_on_worker

    def spying_worker(
        self: SimulatedFrankaRobot,
        width: int,
        height: int,
    ) -> dict:
        seen_thread_names.append(threading.current_thread().name)
        return real_worker(self, width, height)

    monkeypatch.setattr(
        SimulatedFrankaRobot,
        "_render_rgbd_on_worker",
        spying_worker,
    )

    for _ in range(10):
        robot.render_rgbd(width=64, height=64)

    assert len(seen_thread_names) == 10
    assert all(name.startswith("franka-render") for name in seen_thread_names), (
        f"render_rgbd ran on non-franka-render threads: {seen_thread_names}"
    )
    # All ten calls must land on the *same* worker — otherwise the EGL
    # context created by the first render is invalid for the rest.
    assert len(set(seen_thread_names)) == 1, (
        f"renders fanned out across {set(seen_thread_names)} — pinning broken"
    )


@pytest.mark.asyncio
async def test_concurrent_render_rgbd_returns_consistent_frames(
    robot: SimulatedFrankaRobot,
) -> None:
    """Twenty concurrent ``asyncio.to_thread`` renders all return valid frames.

    Pre-fix this would dispatch each call to a default-pool worker,
    corrupting MuJoCo's EGL context across workers; the symptom is
    a black frame (rgb summing to zero) or an exception. Post-fix all
    calls funnel through the single ``franka-render`` worker.
    """
    n = 20
    results = await asyncio.gather(
        *(asyncio.to_thread(robot.render_rgbd, width=64, height=64) for _ in range(n)),
    )

    assert len(results) == n
    for idx, out in enumerate(results):
        assert "rgb" in out, f"render {idx} missing 'rgb' key"
        assert out["rgb"].shape == (64, 64, 3), f"render {idx} rgb has shape {out['rgb'].shape}"
        # An invalid GL context typically returns an all-zero buffer; a
        # legitimate workshop frame has plenty of non-zero pixels.
        assert int(out["rgb"].sum()) > 0, (
            f"render {idx} rgb is all-zero — likely a corrupted GL context"
        )


def test_render_executor_shutdown_releases_worker() -> None:
    """``shutdown()`` shuts down the ``franka-render`` worker thread."""
    bot = SimulatedFrankaRobot(
        viewer_mode="none",
        application_id="test-render-shutdown",
    )
    bot.render_rgbd(width=64, height=64)

    franka_threads_before = [t for t in threading.enumerate() if t.name.startswith("franka-render")]
    assert franka_threads_before, (
        "expected at least one franka-render worker alive after first render"
    )

    bot.shutdown()

    # ThreadPoolExecutor.shutdown(wait=True) joins workers; the join
    # below is a belt-and-braces wait for the OS to mark them dead.
    for thread in franka_threads_before:
        thread.join(timeout=2.0)
        assert not thread.is_alive(), (
            f"franka-render worker {thread.name} still alive after shutdown"
        )

    assert bot._render_executor is None  # noqa: SLF001 — internal probe
    assert bot._renderer is None  # noqa: SLF001

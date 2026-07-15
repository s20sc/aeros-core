"""Headless GL portability gate.

On a display-less host, mujoco's default glfw backend eagerly initialises X11
the moment mujoco is imported and *hard-aborts* the process (an uncatchable
libc++ recursive-init) when there is no DISPLAY. ``aeros.sim.render`` pins an
offscreen backend at import so that importing it and probing GL availability on
such a host degrades to a clean ``True``/``False`` instead of a core dump.

This runs in a fresh subprocess with DISPLAY/WAYLAND/MUJOCO_GL stripped — the
exact configuration that used to SIGABRT — and asserts a clean exit. It is not
GL-gated: the whole point is that it stays sane when no GL is reachable.
"""

from __future__ import annotations

import os
import subprocess
import sys

import pytest

pytest.importorskip("mujoco", reason="aeros[sim] extra not installed")

_PROBE = "from aeros.sim.render import offscreen_render_available as a; print('AVAIL', a())"


def test_headless_import_and_probe_does_not_abort() -> None:
    env = {k: v for k, v in os.environ.items() if k not in ("DISPLAY", "WAYLAND_DISPLAY")}
    env.pop("MUJOCO_GL", None)  # force the headless auto-detect path

    proc = subprocess.run(
        [sys.executable, "-c", _PROBE],
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )

    # The pre-fix failure mode is SIGABRT (exit 134 / -6), no stdout.
    assert proc.returncode == 0, (
        f"headless probe crashed (rc={proc.returncode}); stderr tail:\n{proc.stderr[-800:]}"
    )
    assert "AVAIL" in proc.stdout, f"probe produced no result; stdout={proc.stdout!r}"
    verdict = proc.stdout.split("AVAIL", 1)[1].strip()
    assert verdict in ("True", "False"), f"unexpected probe verdict: {verdict!r}"

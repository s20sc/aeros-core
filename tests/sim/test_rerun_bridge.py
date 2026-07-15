"""Tests for RerunBridge — focused on no-op safety and signature stability.

We do NOT spin up a real Rerun viewer in unit tests (would block on a port
and pollute CI). The disabled() factory + log methods are exercised with
the rerun import absent or stubbed so we cover:

  * a disabled bridge silently accepts every log call
  * the in-memory bridge accepts log calls without raising
  * the entity-path layout is the documented `world/...`
"""

from __future__ import annotations

import logging
import os
import shutil
import socket
import subprocess
import sys
import textwrap
import threading
import time
from pathlib import Path

import numpy as np
import pytest

mujoco = pytest.importorskip("mujoco", reason="aeros[sim] extra not installed")
pytest.importorskip("rerun", reason="rerun-sdk not installed")

from aeros.sim import MuJoCoRuntime, RerunBridge  # noqa: E402

_PENDULUM_XML = """
<mujoco model="pendulum">
  <option timestep="0.005"/>
  <worldbody>
    <body name="link" pos="0 0 0">
      <joint name="hinge" type="hinge" axis="0 1 0"/>
      <inertial pos="0 0 -0.5" mass="1" diaginertia="0.1 0.1 0.001"/>
      <geom type="capsule" fromto="0 0 0  0 0 -1" size="0.04"/>
    </body>
  </worldbody>
</mujoco>
"""


@pytest.fixture()
def rt() -> MuJoCoRuntime:
    return MuJoCoRuntime.from_xml_string(_PENDULUM_XML)


def test_disabled_bridge_is_disabled() -> None:
    bridge = RerunBridge.disabled()
    assert bridge.enabled is False


def test_disabled_bridge_accepts_log_calls(rt: MuJoCoRuntime) -> None:
    """Every log method must be safe to call on a disabled bridge."""
    bridge = RerunBridge.disabled()
    bridge.log_state(rt)
    bridge.log_target(np.array([0.0, 0.0, 0.0]))
    bridge.log_text("nothing happens")
    bridge.set_time(1.23)
    bridge.shutdown()  # idempotent on a never-active bridge


def test_disabled_entity_layout_is_world_rooted() -> None:
    """Internal _entity helper must put logs under world/ regardless of mode."""
    bridge = RerunBridge.disabled()
    assert bridge._entity("robot", "link") == "world/robot/link"
    assert bridge._entity("target") == "world/target"


def test_server_start_timeout_degrades_instead_of_blocking(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.ERROR, logger="aeros.sim.rerun_bridge")
    monkeypatch.setattr("aeros.sim.rerun_bridge._SERVER_START_TIMEOUT_S", 0.01)
    entered = threading.Event()
    never_return = threading.Event()

    def stuck_server() -> None:
        entered.set()
        never_return.wait()

    bridge = RerunBridge.disabled()
    started_at = time.monotonic()
    ok, result = bridge._call_server_with_timeout("rr.test_server", stuck_server)

    assert entered.is_set()
    assert ok is False
    assert result is None
    assert time.monotonic() - started_at < 1.0
    assert "rr.test_server did not return within" in caplog.text


def test_active_bridge_in_none_mode_logs_without_serving(rt: MuJoCoRuntime) -> None:
    """mode='none' initializes Rerun in-memory but does NOT bind a port,
    so this is safe to run on CI / inside the test process."""
    bridge = RerunBridge.start(application_id="aeros-test", mode="none")
    try:
        assert bridge.enabled is True
        bridge.log_state(rt)
        bridge.log_target(np.array([0.5, 0.0, 0.3]))
        bridge.log_text("test message")
        bridge.set_time(0.5)
    finally:
        bridge.shutdown()


def test_context_manager_shuts_down_on_exit(rt: MuJoCoRuntime) -> None:
    with RerunBridge.start(application_id="aeros-test", mode="none") as bridge:
        bridge.log_state(rt)
    # After __exit__ the bridge is shut down; further calls must be safe.
    bridge.log_state(rt)
    bridge.log_text("after shutdown is fine")


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _port_in_use(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            s.bind(("127.0.0.1", port))
        except OSError:
            return True
    return False


@pytest.mark.skipif(
    not sys.platform.startswith("linux"),
    reason="rerun child-PID tracking is /proc-based (Linux only)",
)
def test_shutdown_terminates_tracked_rerun_subprocess() -> None:
    """a `rerun_cli/rerun --serve-web --port N` subprocess holding the
    rerun gRPC port must be terminated by `RerunBridge.shutdown()` within the
    bridge-down acceptance budget (<5s); otherwise `make bridge-down` hangs in
    `wait_bridge_ports_free`.

    `rr.spawn()` itself can't be exercised reliably from a headless test
    runner (the rerun binary opens a winit event loop on $DISPLAY). The
    leak path that production hits is identical regardless of who started
    the viewer — what matters is that the bridge tracks the PID and
    SIGTERMs it on shutdown. We spawn `python -m rerun --serve-web`
    directly, plug its PID into the bridge's tracking list, and assert
    that shutdown releases the port.
    """
    grpc_port = _free_port()
    web_port = _free_port()
    assert not _port_in_use(grpc_port)

    rerun_before = _list_rerun_pids_for_test()
    proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "rerun",
            "--serve-web",
            "--port",
            str(grpc_port),
            "--web-viewer-port",
            str(web_port),
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        bind_deadline = time.monotonic() + 10.0
        while time.monotonic() < bind_deadline:
            if _port_in_use(grpc_port):
                break
            if proc.poll() is not None:
                pytest.skip(f"rerun viewer exited early (rc={proc.returncode})")
            time.sleep(0.1)
        assert _port_in_use(grpc_port), "rerun viewer never bound the grpc port"

        # The rerun subprocess we want cleaned up is the rerun_cli/rerun binary
        # that `python -m rerun` execs into; diff /proc against the pre-spawn
        # snapshot so we only target what this test introduced — mirrors what
        # `_activate` would record after `rr.spawn()`.
        from aeros.sim.rerun_bridge import _read_comm, _TrackedPid

        tracked_pids = sorted(_list_rerun_pids_for_test() - rerun_before)
        assert tracked_pids, "could not locate spawned rerun PID via /proc"
        tracked = [_TrackedPid(pid=p, comm=_read_comm(p) or "rerun") for p in tracked_pids]

        bridge = RerunBridge.disabled()
        bridge._enabled = True  # force shutdown path to run cleanup
        bridge._rr = object()  # any non-None sentinel; disconnect is wrapped in suppress
        bridge._spawned_rerun_pids = tracked
    except BaseException:
        proc.kill()
        proc.wait()
        raise

    shutdown_started = time.monotonic()
    bridge.shutdown()
    shutdown_elapsed = time.monotonic() - shutdown_started
    proc.wait(timeout=5.0)

    release_deadline = time.monotonic() + 5.0
    while time.monotonic() < release_deadline:
        if not _port_in_use(grpc_port):
            break
        time.sleep(0.1)
    assert not _port_in_use(grpc_port), (
        f"grpc port {grpc_port} still held 5s after shutdown "
        f"(shutdown call returned in {shutdown_elapsed:.2f}s)"
    )


def _list_rerun_pids_for_test() -> set[int]:
    from aeros.sim.rerun_bridge import _list_rerun_pids

    return _list_rerun_pids()


@pytest.mark.skipif(
    not sys.platform.startswith("linux"),
    reason="comm-based PID verification is /proc-based (Linux only)",
)
def test_shutdown_skips_pid_with_stale_comm() -> None:
    """guard against PID reuse in the shutdown signaling path.

    If the original rerun child exited and its PID was reused by an
    unrelated process before shutdown runs, the live process's
    /proc/<pid>/comm will no longer match the value captured at spawn.
    shutdown() must skip the signal so the new occupant is left alone.

    Simulated here by stashing a tracking entry whose `comm` field is
    "rerun" against a python interpreter (comm="python3.x") — the
    comm-mismatch on the verification re-read stands in for a real
    rerun-then-reused-by-other-process sequence.
    """
    from aeros.sim.rerun_bridge import _TrackedPid

    proc = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(30)"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        # Sanity: subprocess is reachable in /proc and its comm is NOT "rerun".
        deadline = time.monotonic() + 3.0
        actual_comm = ""
        while time.monotonic() < deadline:
            try:
                with open(f"/proc/{proc.pid}/comm") as fh:
                    actual_comm = fh.read().strip()
            except OSError:
                actual_comm = ""
            if actual_comm:
                break
            time.sleep(0.05)
        assert actual_comm and actual_comm != "rerun", (
            f"test invariant: expected non-rerun comm, got {actual_comm!r}"
        )

        bridge = RerunBridge.disabled()
        bridge._enabled = True
        bridge._rr = object()
        # Pretend this pid was tracked as a rerun child whose comm WAS
        # "rerun" at spawn; the live comm won't match, so shutdown must
        # NOT signal.
        bridge._spawned_rerun_pids = [_TrackedPid(pid=proc.pid, comm="rerun")]

        bridge.shutdown()
        # Wait briefly so any errant SIGTERM has time to terminate the
        # python interpreter before we sample poll().
        time.sleep(0.2)
        assert proc.poll() is None, (
            f"shutdown signaled pid {proc.pid} whose live comm "
            f"{actual_comm!r} did not match the stashed comm 'rerun'"
        )
    finally:
        proc.terminate()
        proc.wait(timeout=5.0)


_CLEANUP_SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "cleanup_rerun_port.sh"


@pytest.mark.skipif(
    not sys.platform.startswith("linux"),
    reason="cleanup script targets `ss` output format on Linux",
)
@pytest.mark.skipif(shutil.which("bash") is None, reason="bash required")
def test_cleanup_script_lists_only_rerun_pids(tmp_path: Path) -> None:
    """the Makefile fallback (`scripts/cleanup_rerun_port.sh list`)
    must extract a port-holding PID only when the program name reported
    by `ss -ltnpH` is "rerun" or "rerun_cli". An unrelated service that
    happens to be bound to the same port on a developer workstation
    must NOT be returned for SIGTERM/SIGKILL.
    """
    assert _CLEANUP_SCRIPT.exists(), f"missing {_CLEANUP_SCRIPT}"

    stub = tmp_path / "ss"
    stub.write_text(
        textwrap.dedent("""\
            #!/usr/bin/env bash
            cat <<'EOF'
            LISTEN 0      4096          0.0.0.0:9876        0.0.0.0:*    users:(("rerun",pid=11111,fd=10))
            LISTEN 0      4096          0.0.0.0:9876        0.0.0.0:*    users:(("nginx",pid=22222,fd=10))
            LISTEN 0      4096          0.0.0.0:9876        0.0.0.0:*    users:(("rerun_cli",pid=33333,fd=10))
            LISTEN 0      4096          0.0.0.0:7777        0.0.0.0:*    users:(("rerun",pid=44444,fd=10))
            EOF
            """)
    )
    stub.chmod(0o755)

    env = os.environ.copy()
    env["PATH"] = f"{tmp_path}{os.pathsep}{env['PATH']}"

    result = subprocess.run(
        ["bash", str(_CLEANUP_SCRIPT), "list", "9876"],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    pids = sorted(p for p in result.stdout.strip().splitlines() if p)
    assert pids == ["11111", "33333"], (
        f"expected only rerun/rerun_cli pids on port 9876, got {pids}"
    )


@pytest.mark.skipif(
    not sys.platform.startswith("linux"),
    reason="cleanup script targets `ss` output format on Linux",
)
@pytest.mark.skipif(shutil.which("bash") is None, reason="bash required")
def test_cleanup_script_term_skips_unrelated_listener(tmp_path: Path) -> None:
    """spawn a real long-running process pretending to listen on
    a port, hand `ss` a stub claiming a non-rerun program holds that
    port, and assert that `cleanup_rerun_port.sh term` does NOT signal
    the process — it must only target listeners whose program name is
    `rerun`/`rerun_cli`.
    """
    assert _CLEANUP_SCRIPT.exists(), f"missing {_CLEANUP_SCRIPT}"

    bystander = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(30)"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        stub = tmp_path / "ss"
        stub.write_text(
            textwrap.dedent(f"""\
                #!/usr/bin/env bash
                cat <<'EOF'
                LISTEN 0      4096          0.0.0.0:9876        0.0.0.0:*    users:(("python3",pid={bystander.pid},fd=10))
                EOF
                """)
        )
        stub.chmod(0o755)

        env = os.environ.copy()
        env["PATH"] = f"{tmp_path}{os.pathsep}{env['PATH']}"

        subprocess.run(
            ["bash", str(_CLEANUP_SCRIPT), "term", "9876"],
            env=env,
            capture_output=True,
            text=True,
            check=True,
        )
        time.sleep(0.2)
        assert bystander.poll() is None, (
            "cleanup script signaled an unrelated process whose program name "
            "was not 'rerun'/'rerun_cli'"
        )
    finally:
        bystander.terminate()
        bystander.wait(timeout=5.0)

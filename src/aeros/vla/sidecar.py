"""The VLA inference sidecar: a standalone HTTP service wrapping a backend.

Run as its own process so model inference lives outside the (seccomp-confined)
skill process::

    python -m aeros.vla.sidecar --backend stub --port 8900
    python -m aeros.vla.sidecar --backend smolvla --port 8900   # needs aeros[vla]

The backend defaults to ``$AEROS_VLA_BACKEND`` (``stub`` if unset). Endpoints:

* ``GET  /healthz`` → ``{"status","backend","pid"}``
* ``POST /infer``   → action chunk (see :mod:`aeros.vla.backends`) plus
  ``server_pid`` so a caller can *prove* inference happened in another process.

:func:`launch_sidecar` spawns the server as a child process and blocks until
it is healthy — used by the governed e2e test to stand up a real out-of-process
sidecar.
"""

from __future__ import annotations

import argparse
import contextlib
import logging
import os
import socket
import subprocess
import sys
import time
from typing import TYPE_CHECKING, Any

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    from fastapi import FastAPI

    from aeros.vla.backends import VLABackend

_DEFAULT_HOST = "127.0.0.1"
_DEFAULT_PORT = 8900


def create_app(backend: VLABackend) -> FastAPI:
    """Build the FastAPI app serving ``backend``."""
    from fastapi import FastAPI

    app = FastAPI(title="aeros-vla-sidecar", version="1.0.0")

    @app.get("/healthz")
    async def healthz() -> dict[str, Any]:
        return {"status": "ok", "backend": backend.name, "pid": os.getpid()}

    # A single ``dict`` parameter is treated by FastAPI as the JSON request
    # body; ``dict``/``Any`` resolve from this module's globals (a locally
    # imported ``Request`` annotation would not).
    @app.post("/infer")
    async def infer(observation: dict[str, Any]) -> dict[str, Any]:
        chunk = backend.infer(observation)
        chunk["server_pid"] = os.getpid()
        return chunk

    return app


def _build_app_from_env() -> FastAPI:
    """Entry point for ``uvicorn aeros.vla.sidecar:_build_app_from_env`` factory use."""
    from aeros.vla.backends import make_backend

    backend = make_backend(os.environ.get("AEROS_VLA_BACKEND", "stub"))
    return create_app(backend)


def run(
    backend_name: str = "stub", *, host: str = _DEFAULT_HOST, port: int = _DEFAULT_PORT
) -> None:
    """Run the sidecar in the foreground (blocking) — the ``__main__`` path."""
    import uvicorn

    from aeros.vla.backends import make_backend

    backend = make_backend(backend_name)
    logger.info("starting VLA sidecar backend=%s on %s:%d", backend.name, host, port)
    uvicorn.run(create_app(backend), host=host, port=port, log_level="warning")


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind((_DEFAULT_HOST, 0))
        return int(s.getsockname()[1])


class SidecarProcess:
    """Handle for a sidecar launched as a child process."""

    def __init__(self, proc: subprocess.Popen[bytes], base_url: str) -> None:
        self.proc = proc
        self.base_url = base_url

    @property
    def pid(self) -> int:
        return self.proc.pid

    def stop(self) -> None:
        if self.proc.poll() is None:
            self.proc.terminate()
            with contextlib.suppress(subprocess.TimeoutExpired):
                self.proc.wait(timeout=5.0)
            if self.proc.poll() is None:
                self.proc.kill()

    def __enter__(self) -> SidecarProcess:
        return self

    def __exit__(self, *exc: object) -> None:
        self.stop()


def launch_sidecar(
    backend_name: str = "stub",
    *,
    host: str = _DEFAULT_HOST,
    port: int | None = None,
    startup_timeout_s: float = 30.0,
) -> SidecarProcess:
    """Spawn ``python -m aeros.vla.sidecar`` as a child and wait until healthy.

    Inherits the parent environment (so a worktree's ``PYTHONPATH`` resolves
    in the child). Raises ``RuntimeError`` if the process dies or never
    answers ``/healthz`` within ``startup_timeout_s``.
    """
    import requests

    chosen_port = port or _free_port()
    base_url = f"http://{host}:{chosen_port}"
    proc = subprocess.Popen(  # noqa: S603 — args are fixed, not user-controlled
        [
            sys.executable,
            "-m",
            "aeros.vla.sidecar",
            "--backend",
            backend_name,
            "--host",
            host,
            "--port",
            str(chosen_port),
        ],
        env=os.environ.copy(),
    )

    deadline = time.monotonic() + startup_timeout_s
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(
                f"VLA sidecar (backend={backend_name}) exited early with code {proc.returncode}",
            )
        try:
            resp = requests.get(f"{base_url}/healthz", timeout=1.0)
            if resp.status_code == 200:
                return SidecarProcess(proc, base_url)
        except requests.RequestException:
            time.sleep(0.2)
    proc.terminate()
    raise RuntimeError(
        f"VLA sidecar (backend={backend_name}) did not become healthy within {startup_timeout_s}s",
    )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="AEROS VLA inference sidecar")
    parser.add_argument(
        "--backend",
        default=os.environ.get("AEROS_VLA_BACKEND", "stub"),
        help="inference backend: stub | smolvla",
    )
    parser.add_argument("--host", default=_DEFAULT_HOST)
    parser.add_argument("--port", type=int, default=_DEFAULT_PORT)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO)
    run(args.backend, host=args.host, port=args.port)


if __name__ == "__main__":
    main()

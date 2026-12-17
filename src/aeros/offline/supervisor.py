"""Bounded, serial execution for a trusted, spawnable offline plugin."""

from __future__ import annotations

import json
from collections.abc import Callable
from contextlib import suppress
from dataclasses import asdict
from multiprocessing import get_context
from multiprocessing.process import BaseProcess
from socket import socket, socketpair
from threading import TIMEOUT_MAX
from time import monotonic
from types import TracebackType
from typing import Self

from aeros.interfaces import Position
from aeros.offline.plugin import Command, Specialist

_STARTUP_S = 5.0
_REAP_S = 1.0
_READY, _ACCEPTED, _REJECTED, _FAILED, _CLOSED = b"A", b"Y", b"N", b"E", b"C"


class SupervisionError(RuntimeError):
    def __init__(self, reason: str) -> None:
        self.reason = reason
        super().__init__(reason)


def _remaining(deadline: float) -> float:
    remaining = deadline - monotonic()
    if remaining <= 0:
        raise TimeoutError
    return remaining


def _serve(wire: socket, factory: Callable[[], Specialist]) -> None:
    # One JSON command per line. Only an explicit empty line requests clean shutdown.
    with wire, wire.makefile("rb") as requests:
        try:
            plugin = factory()
            plugin.install()
            plugin.activate()
            wire.sendall(_READY)
            for line in requests:
                if line == b"\n":
                    plugin.deactivate()
                    plugin.uninstall()
                    wire.sendall(_CLOSED)
                    return
                if not line.endswith(b"\n"):
                    return
                data = json.loads(line)
                command = Command(data["action"], Position(**data["target"]))
                if plugin.execute(command) is not True:
                    wire.sendall(_REJECTED)
                    return
                wire.sendall(_ACCEPTED)
        except Exception:
            with suppress(OSError):
                wire.sendall(_FAILED)


class Supervisor:
    """One session for a single caller. An acknowledgement only confirms acceptance.

    Any fault ends the session. Killing this local worker cannot undo a command
    or establish that a physical device has stopped.
    """

    def __init__(self, factory: Callable[[], Specialist], timeout_s: float = 1.0) -> None:
        if type(timeout_s) not in (float, int) or not 0 < timeout_s <= TIMEOUT_MAX:
            raise SupervisionError("invalid_timeout")
        self._factory = factory
        self._timeout_s = timeout_s
        self._used = False
        self._worker: BaseProcess | None = None
        self._wire: socket | None = None

    def __enter__(self) -> Self:
        if self._used:
            self._abort()
            raise SupervisionError("closed")
        self._used = True
        deadline = monotonic() + _STARTUP_S
        try:
            self._wire, child = socketpair()
            with child:
                self._worker = get_context("spawn").Process(
                    target=_serve, args=(child, self._factory), daemon=True
                )
                self._worker.start()
            self._exchange(b"", _READY, deadline)
        except BaseException as exc:
            self._abort()
            if isinstance(exc, SupervisionError) or not isinstance(exc, Exception):
                raise
            raise SupervisionError("startup_failed") from exc
        return self

    def execute(self, command: Command) -> None:
        deadline = monotonic() + self._timeout_s
        try:
            payload = json.dumps(asdict(command), allow_nan=False).encode() + b"\n"
        except (TypeError, ValueError) as exc:
            self._abort()
            raise SupervisionError("invalid_command") from exc
        self._exchange(payload, _ACCEPTED, deadline)

    def _exchange(self, payload: bytes, expected: bytes, deadline: float) -> None:
        if self._wire is None:
            raise SupervisionError("closed")
        try:
            # A single deadline covers writing and reading, including a late wake-up.
            if payload:
                self._wire.settimeout(_remaining(deadline))
                self._wire.sendall(payload)
            self._wire.settimeout(_remaining(deadline))
            reply = self._wire.recv(1)
            _remaining(deadline)
            if reply == expected:
                return
            reason = {b"": "disconnected", _REJECTED: "rejected", _FAILED: "plugin_error"}.get(
                reply, "invalid_response"
            )
        except TimeoutError:
            reason = "timeout"
        except OSError:
            reason = "disconnected"
        self._abort()
        raise SupervisionError(reason)

    def _abort(self) -> None:
        if self._wire is not None:
            self._wire.close()
            self._wire = None
        if self._worker is not None:
            if self._worker.is_alive():
                self._worker.kill()
                self._worker.join(_REAP_S)
                if self._worker.is_alive():
                    raise SupervisionError("cleanup_failed")
            self._worker.close()
            self._worker = None

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        if self._worker is None:
            return
        try:
            if exc_type is None:
                self._exchange(b"\n", _CLOSED, monotonic() + self._timeout_s)
                self._worker.join(_REAP_S)
                if self._worker.exitcode is None:
                    raise SupervisionError("timeout")
                if self._worker.exitcode != 0:
                    raise SupervisionError("disconnected")
        finally:
            self._abort()

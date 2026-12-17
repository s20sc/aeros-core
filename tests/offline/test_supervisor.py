"""Exercise the real child process, with a file recording each plugin call."""

from __future__ import annotations

import os
import time
import unittest
from functools import partial
from multiprocessing import active_children
from pathlib import Path
from socket import socket
from tempfile import TemporaryDirectory
from typing import cast
from unittest.mock import patch

from aeros.interfaces import Position
from aeros.offline.plugin import Command, Specialist
from aeros.offline.supervisor import SupervisionError, Supervisor

_APPROACH = Command("approach", Position(x=0.25, qz=1, qw=0))
_GRASP = Command("grasp", Position())


class RecordingPlugin(Specialist):
    def __init__(self, path: Path, fault: str) -> None:
        self.path = path
        self.fault = fault

    def record(self, event: str) -> None:
        with self.path.open("a", encoding="utf-8") as log:
            print(event, file=log)
        if self.fault == event:
            time.sleep(60)

    def install(self) -> None:
        self.record("install")

    def activate(self) -> None:
        self.record("activate")
        if self.fault == "slow_start":
            time.sleep(0.3)

    def execute(self, command: Command) -> bool:
        self.record(command.action)
        if self.fault == "disconnect":
            os._exit(7)
        if self.fault == "exception":
            raise ValueError("plugin exception")
        if self.fault == "truthy":
            return cast(bool, 1)
        return self.fault != "reject" and command in (_APPROACH, _GRASP)

    def deactivate(self) -> None:
        self.record("deactivate")

    def uninstall(self) -> None:
        self.record("uninstall")


class TestSupervisor(unittest.TestCase):
    def setUp(self) -> None:
        self.path = Path(self.enterContext(TemporaryDirectory())) / "events"
        self.children = {p.pid for p in active_children()}

    def tearDown(self) -> None:
        self.assertFalse({p.pid for p in active_children()} - self.children)

    def session(self, fault: str = "") -> Supervisor:
        return Supervisor(partial(RecordingPlugin, self.path, fault), timeout_s=0.2)

    def events(self) -> list[str]:
        return self.path.read_text(encoding="utf-8").splitlines()

    def test_full_lifecycle_with_independent_startup_budget(self) -> None:
        with self.session("slow_start") as channel:
            channel.execute(_APPROACH)
            channel.execute(_GRASP)
        self.assertEqual(
            self.events(), ["install", "activate", "approach", "grasp", "deactivate", "uninstall"]
        )
        with self.assertRaisesRegex(SupervisionError, "closed"):
            channel.execute(_GRASP)

    def test_faults_are_terminal_even_when_caught_inside_session(self) -> None:
        for fault, reason in (
            ("approach", "timeout"),
            ("disconnect", "disconnected"),
            ("reject", "rejected"),
            ("truthy", "rejected"),
            ("exception", "plugin_error"),
        ):
            with self.subTest(fault=fault):
                self.path.write_text("", encoding="utf-8")
                with self.session(fault) as channel:
                    with self.assertRaises(SupervisionError) as caught:
                        channel.execute(_APPROACH)
                    self.assertEqual(caught.exception.reason, reason)
                    with self.assertRaisesRegex(SupervisionError, "closed"):
                        channel.execute(_GRASP)
                with self.assertRaisesRegex(SupervisionError, "closed"), channel:
                    self.fail("a failed session reopened")
                self.assertEqual(self.events(), ["install", "activate", "approach"])

    def test_late_acknowledgement_is_discarded(self) -> None:
        with (
            self.session() as channel,
            patch("aeros.offline.supervisor.monotonic", return_value=0.0) as clock,
        ):
            receive = socket.recv

            def late_receive(wire: socket, size: int) -> bytes:
                reply = receive(wire, size)
                clock.return_value = 1.0
                return reply

            with (
                patch.object(socket, "recv", late_receive),
                self.assertRaisesRegex(SupervisionError, "timeout"),
            ):
                channel.execute(_APPROACH)
            with self.assertRaisesRegex(SupervisionError, "closed"):
                channel.execute(_GRASP)
        self.assertEqual(self.events(), ["install", "activate", "approach"])

    @patch("aeros.offline.supervisor._STARTUP_S", 0.3)
    def test_stalled_activation(self) -> None:
        with self.assertRaisesRegex(SupervisionError, "timeout"), self.session("activate"):
            self.fail("a stalled worker became ready")

    def test_stalled_shutdown(self) -> None:
        with self.assertRaisesRegex(SupervisionError, "timeout"), self.session("deactivate"):
            pass
        self.assertEqual(self.events(), ["install", "activate", "deactivate"])

    def test_caller_failure_aborts_without_more_calls(self) -> None:
        with self.assertRaisesRegex(ValueError, "cancel"), self.session() as channel:
            channel.execute(_APPROACH)
            raise ValueError("cancel")
        self.assertEqual(self.events(), ["install", "activate", "approach"])

    def test_invalid_timeout(self) -> None:
        for value in (0, -1.0, float("nan"), float("inf"), 1e100):
            with (
                self.subTest(value=value),
                self.assertRaisesRegex(SupervisionError, "invalid_timeout"),
            ):
                Supervisor(partial(RecordingPlugin, self.path, ""), timeout_s=value)

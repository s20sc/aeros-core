"""The only authority a specialist gets is one approved command at a time."""

from __future__ import annotations

import os
import time
from abc import abstractmethod
from dataclasses import dataclass

from aeros.interfaces import ECMBase, Position


@dataclass(frozen=True)
class Command:
    action: str
    target: Position


class Specialist(ECMBase):
    """Implement in a trusted, importable module. The worker owns the ECM lifecycle."""

    @abstractmethod
    def execute(self, command: Command) -> bool:
        """Acknowledge one command. Only a separate sensor can confirm its effect."""


class FixtureArm(Specialist):
    """A command sink with deterministic fault injection. No hardware bindings."""

    def __init__(self, fault: str = "") -> None:
        self._fault = fault
        self._state = "new"
        self._step = 0

    def _switch(self, current: str, following: str) -> None:
        if self._state != current:
            raise RuntimeError("Invalid ECM lifecycle")
        self._state = following

    def install(self) -> None:
        self._switch("new", "installed")

    def activate(self) -> None:
        self._switch("installed", "active")

    def deactivate(self) -> None:
        self._switch("active", "installed")

    def uninstall(self) -> None:
        self._switch("installed", "new")

    def execute(self, command: Command) -> bool:
        order = ("approach", "grasp", "carry", "release")
        if self._state != "active" or self._step >= len(order):
            return False
        if command.action != order[self._step]:
            return False
        if self._fault == "disconnect":
            os._exit(17)  # Emulate a lost connection inside the disposable worker.
        if self._fault == "hang":
            time.sleep(60)
        self._step += 1
        return True

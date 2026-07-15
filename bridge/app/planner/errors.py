"""Planner-specific error types for the AEROS bridge."""

from __future__ import annotations


class PlannerParseError(Exception):
    """Raised when a planner cannot parse a command into a valid intent."""

    def __init__(self, command: str, reason: str) -> None:
        self.command = command
        self.reason = reason
        super().__init__(f"Failed to parse command '{command}': {reason}")


class CapabilityNamespaceError(Exception):
    """Raised when a requested capability does not exist in the registered namespace."""

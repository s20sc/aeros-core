"""Shared fixtures for tests/mcp.

The MCP tools call the bridge through ``BridgeTransport``. Most tests
do not need a live bridge — they exercise the envelope projection,
schema gates, and perception-handle registry against a fake transport
whose responses are scripted per-test.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import pytest

from aeros.mcp.bridge_client import BridgeTransport
from aeros.mcp.server import AerosMcpServer


@dataclass
class FakeBridgeTransport:
    """In-process ``BridgeTransport`` for unit tests.

    Tests script the next response per `(method, path)` pair via
    ``script(method, path, payload)``. Each call returns the scripted
    payload and records a call entry under ``calls``.
    """

    responses: dict[tuple[str, str], list[dict[str, Any]]] = field(default_factory=dict)
    calls: list[dict[str, Any]] = field(default_factory=list)

    def script(self, method: str, path: str, payload: dict[str, Any]) -> None:
        self.responses.setdefault((method.upper(), path), []).append(payload)

    async def get(self, path: str, *, params: dict[str, Any] | None = None) -> dict[str, Any]:
        self.calls.append({"method": "GET", "path": path, "params": params})
        return self._pop("GET", path)

    async def post(self, path: str, body: dict[str, Any]) -> dict[str, Any]:
        self.calls.append({"method": "POST", "path": path, "body": body})
        return self._pop("POST", path)

    async def aclose(self) -> None:
        return None

    def _pop(self, method: str, path: str) -> dict[str, Any]:
        queue = self.responses.get((method, path))
        if not queue:
            raise AssertionError(
                f"No scripted response for {method} {path}; calls so far={self.calls!r}"
            )
        return queue.pop(0)


@pytest.fixture()
def fake_transport() -> FakeBridgeTransport:
    """A fresh script-driven transport per test."""
    return FakeBridgeTransport()


@pytest.fixture()
def mcp_server(fake_transport: FakeBridgeTransport) -> AerosMcpServer:
    """An ``AerosMcpServer`` wired to the fake transport, with tools attached."""
    transport: BridgeTransport = fake_transport
    server = AerosMcpServer(transport=transport)
    # Seed the capability whitelist so perception's schema gate doesn't
    # short-circuit on an empty registry.
    server.capability_whitelist = frozenset(
        [
            "perception.locate_object",
            "manipulation.grasp",
            "manipulation.place",
            "navigation.move_to",
        ]
    )
    server.attach_tools()
    return server

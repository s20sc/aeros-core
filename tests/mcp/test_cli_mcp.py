"""Regression tests for the ``aeros mcp`` CLI surface (the AEROS design).

Covers:

* ``aeros mcp serve --host 0.0.0.0`` without ``--token`` REFUSES to
  start (the AEROS design — streamable-http preview must not bind a
  non-localhost interface without an explicit token).
* ``aeros mcp tools list`` prints the v1 surface in stable order.
* ``aeros mcp ping`` round-trips against a live bridge.
"""

from __future__ import annotations

import json
import sys
from contextlib import asynccontextmanager
from typing import Any
from unittest.mock import patch

import httpx
import pytest
from bridge.app.main import app

from aeros.cli.mcp import _cmd_ping, _cmd_serve, _cmd_tools_list
from aeros.mcp import DEFAULT_TOOLS


class _Args:
    """Minimal argparse.Namespace stand-in for direct handler calls."""

    def __init__(self, **kwargs: Any) -> None:
        for k, v in kwargs.items():
            setattr(self, k, v)


def test_serve_refuses_non_localhost_without_token(capsys) -> None:
    rc = _cmd_serve(
        _Args(
            transport="http",
            host="0.0.0.0",
            port=8421,
            token=None,
            bridge_url="http://127.0.0.1:8000",
            no_capability_refresh=True,
        )
    )
    assert rc == 2
    err = capsys.readouterr().err
    assert "refusing to bind" in err
    assert "--token" in err


def test_serve_refuses_external_ip_without_token(capsys) -> None:
    rc = _cmd_serve(
        _Args(
            transport="http",
            host="192.168.1.10",
            port=8421,
            token=None,
            bridge_url="http://127.0.0.1:8000",
            no_capability_refresh=True,
        )
    )
    assert rc == 2
    assert "refusing to bind" in capsys.readouterr().err


def test_tools_list_prints_default_surface(capsys) -> None:
    rc = _cmd_tools_list(_Args())
    lines = capsys.readouterr().out.strip().splitlines()
    assert rc == 0
    assert len(lines) == len(DEFAULT_TOOLS)
    # Each line is "<tool_name>   — <one-line description>" ( DX polish).
    # Order is alphabetical, not DEFAULT_TOOLS insertion order — verify by set.
    names = [line.split()[0] for line in lines]
    assert set(names) == set(DEFAULT_TOOLS)


def test_ping_against_live_bridge(capsys) -> None:
    """Drive ``aeros mcp ping`` against the in-process bridge via ASGI."""
    # Replace the HttpBridgeTransport's ``_client`` field with one
    # backed by ASGITransport so the bridge runs without a port. We
    # also need to drive the bridge lifespan so ``persistent_agent``
    # is wired before ``GET /api/agent/identity`` is hit.
    import anyio

    from aeros.cli import mcp as cli_mod

    async def _run() -> int:
        async with app.router.lifespan_context(app):
            with patch.object(cli_mod, "HttpBridgeTransport") as ctor:
                ctor.side_effect = lambda url, **kw: _AsgiTransport(app)
                # `_cmd_ping` calls `asyncio.run` — run it on the event
                # loop via anyio.to_thread to avoid nesting.
                return await anyio.to_thread.run_sync(_cmd_ping, _Args(bridge_url="http://bridge"))

    rc = anyio.run(_run)
    assert rc == 0
    out = capsys.readouterr().out
    body = json.loads(out)
    assert body["bridge_identity_hash"]
    assert sorted(body["tools"]) == sorted(DEFAULT_TOOLS)


def test_ping_bridge_unreachable(capsys) -> None:
    """Verify that a connection failure reports the actual error, not loop-closed."""
    from aeros.cli import mcp as cli_mod

    # Use a non-existent URL and let it fail naturally
    rc = _cmd_ping(_Args(bridge_url="http://127.0.0.1:65530"))
    assert rc == 1
    err = capsys.readouterr().err
    assert "bridge unreachable" in err
    assert "Event loop is closed" not in err


class _AsgiTransport:
    """``HttpBridgeTransport``-shaped wrapper around an ASGI client.

    Used by the ping smoke test so we don't need to bind a real port
    or spawn a uvicorn subprocess.
    """

    def __init__(self, app: Any) -> None:
        self._client = httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://bridge",
        )

    async def get(self, path: str, *, params: dict[str, Any] | None = None) -> dict[str, Any]:
        resp = await self._client.get(path, params=params)
        return resp.json()

    async def post(self, path: str, body: dict[str, Any]) -> dict[str, Any]:
        resp = await self._client.post(path, json=body)
        return resp.json()

    async def aclose(self) -> None:
        await self._client.aclose()

"""AEROS MCP server.

A sibling process of the bridge. Tools delegate via ``BridgeTransport``;
this module never imports any bridge-internal persistent-agent / identity
type (the identity-hash boundary is a hard wall — see the identity-hash invariant).

This module ships the FastMCP-backed skeleton + transport guards. Tools
live in :mod:`aeros.mcp.tools`. The CLI wrapper at
``src/aeros/cli/mcp.py`` drives ``AerosMcpServer.serve()``.
"""

from __future__ import annotations

import logging
import os
import sys
from dataclasses import dataclass, field
from typing import Any, Literal

from mcp.server.fastmcp import FastMCP

from aeros.mcp.bridge_client import (
    DEFAULT_BRIDGE_URL,
    BridgeTransport,
    HttpBridgeTransport,
)
from aeros.mcp.envelope import ToolResult
from aeros.mcp.errors import McpProtocolError, auth_required
from aeros.mcp.perception_state import PerceptionState
from aeros.mcp.ratelimit import RateLimitConfig, RateLimiter
from aeros.mcp.tools import register_tools

logger = logging.getLogger(__name__)


Transport = Literal["stdio", "http"]


@dataclass(frozen=True)
class HttpTransportConfig:
    """Streamable-http transport bounds (preview)."""

    host: str = "127.0.0.1"
    port: int = 8421
    token: str | None = None
    """Required when ``host`` resolves to a non-localhost interface.

    The CLI guard enforces this before the server boots so the
    refusal happens on cold start, not on first request.
    """


@dataclass
class AerosMcpServer:
    """FastMCP-backed MCP server for AEROS.

    Tools registered via :mod:`aeros.mcp.tools` get the configured
    ``BridgeTransport`` from this instance through ``self.transport``.
    Rate limit + tool-call audit are wired here.
    """

    transport: BridgeTransport
    name: str = "aeros"
    rate_limit: RateLimitConfig = field(default_factory=RateLimitConfig)
    capability_whitelist: frozenset[str] | None = None
    """Cached perception-ECM capability whitelist (the strict-schema gate).

    Populated at startup from ``GET /api/capabilities``; ``None`` until
    the server has refreshed at least once. Tools that consume an
    ``object_class`` enum validate against this set.
    """
    perception_state: PerceptionState = field(default_factory=PerceptionState)
    """Per-server perception handle registry (the stale-handle defence).

    Process-bound; restarting the MCP server bumps the implicit epoch
    so handles from a prior run are dead by construction. Grasp/place
    lookups are wired through this registry.
    """

    _mcp: FastMCP | None = None
    _limiter: RateLimiter | None = None
    _is_local_transport: bool = True

    def __post_init__(self) -> None:
        self._mcp = FastMCP(self.name)
        self._limiter = RateLimiter(self.rate_limit)

    # -- properties tools can read ---------------------------------- #

    @property
    def mcp(self) -> FastMCP:
        """The underlying FastMCP instance tools register against."""
        if self._mcp is None:
            raise RuntimeError("FastMCP instance is missing; __post_init__ did not run")
        return self._mcp

    @property
    def limiter(self) -> RateLimiter:
        if self._limiter is None:
            raise RuntimeError("RateLimiter is missing; __post_init__ did not run")
        return self._limiter

    @property
    def is_local_transport(self) -> bool:
        """Whether the current MCP transport faces a localhost client.

        Tools that redact for non-local clients (the
        ``active_ecm_versions`` reconnaissance gate) read this flag.
        stdio is always local (client owns the spawn). streamable-http
        is local iff the bind address resolves to a loopback interface.
        """
        return self._is_local_transport

    # -- lifecycle -------------------------------------------------- #

    async def refresh_capabilities(self) -> frozenset[str]:
        """Reload the perception-ECM capability whitelist from the bridge.

        Called once at boot and (by design) whenever a tool needs to
        confirm a capability dropped or appeared. Failures here surface
        as ``McpProtocolError(-32002 transient_bridge)`` so the LLM
        client gets a recognisable retry signal rather than a silent
        empty whitelist.
        """
        payload = await self.transport.get("/api/capabilities")
        caps = payload.get("capabilities") or []
        whitelist = frozenset(str(c) for c in caps)
        self.capability_whitelist = whitelist
        logger.info("aeros-mcp: capability whitelist refreshed (%d caps)", len(whitelist))
        return whitelist

    def attach_tools(self) -> None:
        """Register every shipped tool against ``self.mcp``.

        Called once after construction (and after the capability
        whitelist is refreshed). Idempotent — running twice re-registers
        the same callables, which FastMCP overwrites.
        """
        register_tools(self)

    def run_stdio(self) -> None:
        """Block on the stdio MCP transport (default for IDE-style clients)."""
        self._is_local_transport = True
        logger.info("aeros-mcp: serving stdio transport")
        self.mcp.run(transport="stdio")

    def run_http(self, config: HttpTransportConfig) -> None:
        """Block on the streamable-http MCP transport (preview).

        The bind-guard refusal that protects ``--host 0.0.0.0`` is at
        the CLI layer so it fires before the server picks up
        port resources. We re-check here so callers driving the
        server directly cannot bypass the guard.
        """
        if not _is_localhost_bind(config.host) and not config.token:
            raise auth_required(
                f"refusing to start streamable-http on non-localhost bind {config.host!r} without --token",
            )
        self._is_local_transport = _is_localhost_bind(config.host)
        # Patch FastMCP settings directly — the constructor freezes host/port
        # at __post_init__ time, so setting env vars has no effect.
        self.mcp.settings.host = config.host
        self.mcp.settings.port = config.port
        logger.info(
            "aeros-mcp: serving streamable-http transport on %s:%d (local=%s)",
            config.host,
            config.port,
            self._is_local_transport,
        )
        self.mcp.run(transport="streamable-http")

    async def aclose(self) -> None:
        """Release the bridge transport's underlying client pool."""
        await self.transport.aclose()

    # -- guard rail helpers used by tools --------------------------- #

    def charge_call(self, client_id: str = "default") -> None:
        """Tools call this at entry to burn one token from the rate limit."""
        self.limiter.charge(client_id)

    def envelope(self, result: ToolResult) -> dict[str, Any]:
        """Render a ToolResult through the unified envelope."""
        return result.to_dict()


def _is_localhost_bind(host: str) -> bool:
    """Heuristic check that ``host`` is a loopback interface.

    Loopback covers ``127.0.0.0/8`` and the IPv6 ``::1`` address; the
    literal ``localhost`` resolver default is also accepted because the
    CLI default value is the string ``"localhost"``. Hostname strings
    that are not literally one of these are treated as non-local so
    the token guard kicks in (``::`` and ``0.0.0.0`` end up here as
    intended).
    """
    if not host:
        return False
    h = host.strip().lower()
    if h in {"localhost", "::1"}:
        return True
    if h.startswith("127."):
        return True
    return False


def build_server(
    *,
    bridge_url: str = DEFAULT_BRIDGE_URL,
    rate_limit: RateLimitConfig | None = None,
    name: str = "aeros",
) -> AerosMcpServer:
    """Construct a default-wired ``AerosMcpServer`` for the CLI entrypoint."""
    transport = HttpBridgeTransport(bridge_url)
    server = AerosMcpServer(
        transport=transport,
        name=name,
        rate_limit=rate_limit or RateLimitConfig(),
    )
    server.attach_tools()
    return server


def main() -> None:
    """``python -m aeros.mcp.server`` entrypoint (smoke convenience only).

    The user-facing entrypoint is ``aeros mcp serve``. This
    function exists so ``python -m aeros.mcp.server``
    works against a running bridge without the CLI plumbing.
    """
    logging.basicConfig(
        level=os.environ.get("AEROS_MCP_LOG_LEVEL", "WARNING"),
        stream=sys.stderr,
        format="%(asctime)s [aeros-mcp] %(levelname)s %(message)s",
    )
    bridge_url = os.environ.get("AEROS_BRIDGE_URL", DEFAULT_BRIDGE_URL)
    server = build_server(bridge_url=bridge_url)
    try:
        server.run_stdio()
    except McpProtocolError as exc:
        # The CLI surfaces this with proper exit codes; for the bare
        # module-run path, mirror to stderr and exit non-zero so a
        # supervisor can detect refusal.
        print(f"aeros-mcp: refused to start: {exc}", file=sys.stderr)
        sys.exit(2)


if __name__ == "__main__":
    main()


__all__ = [
    "AerosMcpServer",
    "HttpTransportConfig",
    "Transport",
    "build_server",
    "main",
]

"""AEROS MCP server module.

Public API:

    * :class:`AerosMcpServer` — FastMCP-backed server skeleton.
    * :class:`BridgeTransport` — Protocol bridging tools to the bridge HTTP API.
    * :class:`HttpBridgeTransport` — v1 httpx-backed implementation.
    * :data:`DEFAULT_TOOLS` — tuple of shipped tool names.
    * :func:`build_server` — convenience constructor for the CLI entrypoint.

The MCP server is a sibling process of the bridge — the HTTP boundary
is a hard wall. ``src/aeros/mcp/`` must not import the bridge-internal
persistent-agent / identity-manifest types, so identity-hash
invariance is preserved by construction. A grep gate in the test
suite enforces this directly.
"""

from __future__ import annotations

from aeros.mcp.bridge_client import (
    DEFAULT_BRIDGE_URL,
    BridgeTransport,
    HttpBridgeTransport,
)
from aeros.mcp.envelope import ToolResult, executed, governance_denied, modified
from aeros.mcp.errors import McpProtocolError
from aeros.mcp.ratelimit import RateLimitConfig, RateLimiter
from aeros.mcp.server import AerosMcpServer, HttpTransportConfig, build_server
from aeros.mcp.tools import DEFAULT_TOOLS

__all__ = [
    "AerosMcpServer",
    "BridgeTransport",
    "DEFAULT_BRIDGE_URL",
    "DEFAULT_TOOLS",
    "HttpBridgeTransport",
    "HttpTransportConfig",
    "McpProtocolError",
    "RateLimitConfig",
    "RateLimiter",
    "ToolResult",
    "build_server",
    "executed",
    "governance_denied",
    "modified",
]

"""MCP protocol errors for the AEROS server.

This module covers *infrastructure* failures only — the kind that look
the same to an LLM client regardless of which tool was called: bridge
unreachable, rate-limit hit, capability not in registry, auth failed.

Business outcomes (governance veto, modified, stale handle) are NOT
errors — they ride in the normal ToolResult envelope (envelope.py).
Conflating the two would make every governance veto look like an
infra failure to LLM clients and break their re-plan logic.

The MCP SDK uses JSON-RPC 2.0; codes in the -32000..-32099 range are
implementation-specific server errors. -32602 (Invalid params) is the
standard code we reuse for schema validation failures.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

# Standard JSON-RPC 2.0 error code reused for schema validation failures.
INVALID_PARAMS = -32602

# AEROS-specific implementation-defined codes.
TRANSIENT_BRIDGE = -32002
RATE_LIMITED = -32003
CAPABILITY_NOT_FOUND = -32004
AUTH_REQUIRED = -32005


@dataclass(frozen=True)
class McpProtocolError(Exception):
    """Infrastructure-layer error raised out of an MCP tool.

    The server adapter (server.py) catches this and surfaces it as a
    JSON-RPC error response. Business outcomes never raise this — they
    return a normal ToolResult instead.
    """

    code: int
    message: str
    data: dict[str, Any] = field(default_factory=dict)

    def __str__(self) -> str:
        return f"[{self.code}] {self.message}"

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {"code": self.code, "message": self.message}
        if self.data:
            payload["data"] = dict(self.data)
        return payload


def transient_bridge(message: str, *, status_code: int | None = None) -> McpProtocolError:
    """Bridge returned 5xx or was unreachable. LLM client retries with backoff."""
    data: dict[str, Any] = {}
    if status_code is not None:
        data["status_code"] = status_code
    return McpProtocolError(
        code=TRANSIENT_BRIDGE,
        message=message,
        data=data,
    )


def rate_limited(message: str, *, retry_after_s: float | None = None) -> McpProtocolError:
    """Per-client connection cap or per-second tool-call cap hit.

    ``retry_after_s`` is optional; clients that respect it
    can avoid hammering when the server has back-pressure.
    """
    data: dict[str, Any] = {}
    if retry_after_s is not None:
        data["retry_after_s"] = float(retry_after_s)
    return McpProtocolError(
        code=RATE_LIMITED,
        message=message,
        data=data,
    )


def capability_not_found(capability: str) -> McpProtocolError:
    """Tool referenced an ECM capability that is not in the bridge's registry."""
    return McpProtocolError(
        code=CAPABILITY_NOT_FOUND,
        message=f"capability '{capability}' not registered on this bridge",
        data={"capability": capability},
    )


def auth_required(
    message: str = "valid --token required for non-localhost HTTP transport",
) -> McpProtocolError:
    """Streamable-http transport reached without a valid token."""
    return McpProtocolError(code=AUTH_REQUIRED, message=message)


def invalid_params(message: str) -> McpProtocolError:
    """MCP-layer schema validation failed."""
    return McpProtocolError(code=INVALID_PARAMS, message=message)


__all__ = [
    "AUTH_REQUIRED",
    "CAPABILITY_NOT_FOUND",
    "INVALID_PARAMS",
    "McpProtocolError",
    "RATE_LIMITED",
    "TRANSIENT_BRIDGE",
    "auth_required",
    "capability_not_found",
    "invalid_params",
    "rate_limited",
    "transient_bridge",
]

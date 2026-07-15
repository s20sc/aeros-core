"""MCP protocol-level smoke regression.

Exercises the FastMCP protocol surface end-to-end:

* ``list_tools`` returns the seven v1 tools (the AEROS design).
* A read-only tool call resolves through the bridge transport and
  returns the unified envelope.
* A governance_denied verdict from the bridge surfaces as a normal
  tool result (the AEROS design — governance is *never* a protocol error).
"""

from __future__ import annotations

from typing import Any

import pytest

from aeros.mcp import DEFAULT_TOOLS


def test_list_tools_matches_default_surface(mcp_server) -> None:
    """The FastMCP ``list_tools`` view matches the public ``DEFAULT_TOOLS``."""
    tools = mcp_server.mcp._tool_manager.list_tools()
    names = {t.name for t in tools}
    assert names == set(DEFAULT_TOOLS), (
        f"FastMCP surface drifted from DEFAULT_TOOLS:\n"
        f"  registered: {sorted(names)}\n"
        f"  expected:   {sorted(DEFAULT_TOOLS)}"
    )


@pytest.mark.asyncio
async def test_read_only_tool_smoke(mcp_server, fake_transport) -> None:
    """One read-only tool call resolves cleanly through the transport."""
    fake_transport.script(
        "GET",
        "/api/agent/identity",
        {
            "identity_hash": "abc",
            "identity_drift": 0.0,
            "episodic_count": 0,
            "backend": "MockRobot",
            "manifest": {"persona_hash": "p"},
        },
    )
    result = await mcp_server.mcp._tool_manager.call_tool("aeros_identity_hash", {})
    assert result["status"] == "executed"
    assert result["data"]["identity_hash"] == "abc"


@pytest.mark.asyncio
async def test_governance_denied_surfaces_as_tool_result(mcp_server, fake_transport) -> None:
    """A deny verdict comes back as a normal tool result (the AEROS design).

    The MCP protocol error path is reserved for infra failures
    (transport, rate limit, capability not found). A governance
    rejection MUST NOT raise — the LLM client needs the explanation
    to re-plan.
    """
    fake_transport.script(
        "POST",
        "/api/intent",
        {
            "execution_id": None,
            "intent": {},
            "decision": {
                "final_verdict": "deny",
                "verdict_reason": "object class not on safe-class policy",
            },
            "execution_result": None,
        },
    )
    result: dict[str, Any] = await mcp_server.mcp._tool_manager.call_tool(
        "aeros_perception_locate", {"object_class": "kitchen_knife"}
    )
    assert result["status"] == "governance_denied"
    assert "object class" in result["explanation"]
    # Critically: NOT an exception — the call returned a result envelope.


@pytest.mark.asyncio
async def test_rate_limit_blocks_burst(mcp_server) -> None:
    """The rate limiter shuts off after the burst capacity is exhausted.

    Configure a tiny burst (1 token, 0/s refill) and confirm the second
    call raises a ``ToolError`` whose message carries the
    ``rate_limited`` signal. The retry_after_s payload rides in the
    underlying ``McpProtocolError``; in the v1 preview, FastMCP wraps
    it as a ``ToolError`` whose ``__cause__`` is the protocol error,
    so audit clients that need the structured code can introspect.
    """
    from mcp.server.fastmcp.exceptions import ToolError

    from aeros.mcp.errors import RATE_LIMITED, McpProtocolError
    from aeros.mcp.ratelimit import RateLimitConfig, RateLimiter

    mcp_server._limiter = RateLimiter(
        RateLimitConfig(max_concurrent_clients=0, calls_per_second=1.0, burst=1)
    )

    fake_payload = {
        "identity_hash": "h",
        "identity_drift": 0.0,
        "episodic_count": 0,
        "backend": "mock",
        "manifest": {},
    }
    # Cannot script through the fake transport fixture here because
    # the second call must raise before reaching the bridge. Inject a
    # passthrough stub on demand.
    mcp_server.transport.script("GET", "/api/agent/identity", fake_payload)

    first = await mcp_server.mcp._tool_manager.call_tool("aeros_identity_hash", {})
    assert first["status"] == "executed"

    with pytest.raises(ToolError) as excinfo:
        await mcp_server.mcp._tool_manager.call_tool("aeros_identity_hash", {})

    # The wrapped cause carries the structured -32003 code per the AEROS design.
    cause = excinfo.value.__cause__
    assert isinstance(cause, McpProtocolError)
    assert cause.code == RATE_LIMITED
    assert "retry_after_s" in cause.data

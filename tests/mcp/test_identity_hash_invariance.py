"""Invariance regression — identity_hash byte-equality across MCP tool churn.

Boots the bridge ASGI app + an in-process ``AerosMcpServer`` wired to
the bridge via ``ASGITransport``. Captures ``identity_hash`` from
``aeros_identity_hash``, exercises every read-only tool 10 times (the
write tools depend on the executor having ECMs registered; the
identity-hash invariance is a *boundary* claim that holds even without
executing intents), and re-captures the hash. The two MUST be
byte-equal — the identity-hash invariant is the load-bearing claim of the entire
``src/aeros/mcp/`` module.

The grep gate (``grep -rE "PersistentAgent|IdentityManifest"
src/aeros/mcp/`` empty) proves the *boundary* statically; this test
proves the *behaviour* dynamically.
"""

from __future__ import annotations

from typing import Any

import httpx
import pytest
from bridge.app.main import app

from aeros.mcp.bridge_client import BridgeTransport
from aeros.mcp.ratelimit import RateLimitConfig
from aeros.mcp.server import AerosMcpServer


class _AsgiBridgeTransport:
    """``BridgeTransport`` backed by an ASGI transport so the bridge runs
    in-process for the test.

    Identical surface to ``HttpBridgeTransport``; the only difference is
    the underlying httpx transport, which lets the bridge lifespan run
    without binding a real port.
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


@pytest.fixture()
async def mcp_against_bridge():
    """Construct an MCP server bound to a live bridge lifespan.

    Rate-limit + connection caps are disabled so the 30+ tool calls
    this regression makes don't trip the bucket; the test is about
    identity invariance, not rate-limit behaviour (that lives in
    ``test_protocol_smoke.py``).
    """
    transport: BridgeTransport = _AsgiBridgeTransport(app)
    server = AerosMcpServer(
        transport=transport,
        rate_limit=RateLimitConfig(max_concurrent_clients=0, calls_per_second=0, burst=0),
    )
    async with app.router.lifespan_context(app):
        server.attach_tools()
        try:
            yield server
        finally:
            await server.aclose()


async def _call(server: AerosMcpServer, name: str, **kwargs: Any) -> dict[str, Any]:
    return await server.mcp._tool_manager.call_tool(name, kwargs)


async def _capture_identity(server: AerosMcpServer) -> str:
    result = await _call(server, "aeros_identity_hash")
    assert result["status"] == "executed", result
    return result["data"]["identity_hash"]


@pytest.mark.asyncio
async def test_identity_hash_invariant_under_readonly_churn(
    mcp_against_bridge,
) -> None:
    server = mcp_against_bridge
    before = await _capture_identity(server)
    assert before is not None and isinstance(before, str)

    # Hammer each read-only tool 10 times. Identity must not budge.
    for _ in range(10):
        await _call(server, "aeros_governance_status")
        await _call(server, "aeros_audit_chain_query", last_n=5)
        await _call(server, "aeros_identity_hash")

    after = await _capture_identity(server)
    assert before == after, f"identity drifted under MCP tool churn: {before!r} → {after!r}"


@pytest.mark.asyncio
async def test_identity_hash_invariant_under_perception_churn(
    mcp_against_bridge,
) -> None:
    """Driving the locate→grasp→place cycle must NOT flip identity.

    The full pipeline runs through the bridge executor (perception ECM
    is registered, manipulation ECMs return placeholder dicts in the
    mock backend). Identity remains byte-equal across the cycle.
    """
    server = mcp_against_bridge
    before = await _capture_identity(server)

    for _ in range(3):  # three cycles is plenty to surface drift
        locate = await _call(server, "aeros_perception_locate", object_class="red_cup")
        if locate["status"] != "executed":
            # Some bridge configs may deny the locate (e.g. no
            # registered class). Identity must still not budge.
            continue
        object_id = locate["data"]["object_id"]
        await _call(server, "aeros_manipulation_grasp", object_id=object_id)
        await _call(server, "aeros_manipulation_place", target=[0.5, 0.2, 0.0])

    after = await _capture_identity(server)
    assert before == after, f"identity drift under exec churn: {before!r} → {after!r}"

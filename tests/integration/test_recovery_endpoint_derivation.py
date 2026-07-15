"""Server-side outcome derivation for POST /api/recovery.

The endpoint must (a) reject non-monotonic level chains and (b) derive
``final_success`` from the escalation ladder itself — never from the
client-supplied per-step ``success`` flag.
"""

from __future__ import annotations

import pytest
from bridge.app.main import app
from httpx import ASGITransport, AsyncClient


@pytest.fixture()
async def bridge_client():
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        async with app.router.lifespan_context(app):
            yield client


@pytest.mark.asyncio
async def test_client_success_flag_is_ignored_for_final_success(bridge_client) -> None:
    """A chain that escalated to L4 is NOT a success, even if the client says so."""
    resp = await bridge_client.post(
        "/api/recovery",
        json={
            "failure_reason": "jammed",
            "levels": [
                {"level": "L1", "action": "retry", "success": True},
                {"level": "L4", "action": "human", "success": True},  # client lies
            ],
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    # Reaching L4 (human escalation) is fail-safe: derived final_success=False.
    assert body["final_success"] is False
    last = body["trace"][-1]
    assert last["metadata"]["level"] == "L4"
    assert last["metadata"]["success"] == "false"
    assert last["metadata"]["state_compliant"] == "false"


@pytest.mark.asyncio
async def test_chain_resolved_below_l4_is_success(bridge_client) -> None:
    """A chain that terminates below L4 is a derived success regardless of flags."""
    resp = await bridge_client.post(
        "/api/recovery",
        json={
            "failure_reason": "slip",
            "levels": [
                {"level": "L1", "action": "retry", "success": False},
                {"level": "L2", "action": "replan", "success": False},  # client says fail
            ],
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["final_success"] is True
    # Non-terminal step is always recorded as not-yet-resolved.
    assert body["trace"][1]["metadata"]["success"] == "false"
    assert body["trace"][-1]["metadata"]["success"] == "true"


@pytest.mark.asyncio
async def test_non_monotonic_levels_rejected(bridge_client) -> None:
    """A descending level chain (L3 → L1) is rejected with 400."""
    resp = await bridge_client.post(
        "/api/recovery",
        json={
            "failure_reason": "weird",
            "levels": [
                {"level": "L3", "action": "peer"},
                {"level": "L1", "action": "retry"},
            ],
        },
    )
    assert resp.status_code == 400

"""Regression for ``GET /api/audit/recent`` (the AEROS design).

The endpoint is a dedicated bridge surface — the MCP server consumes
it via :func:`aeros_audit_chain_query`. This coverage proves
the projection (oldest-first slice of episodic memory) is stable so
later tools can rely on the shape.
"""

from __future__ import annotations

from typing import Any

import pytest
from bridge.app.main import app
from httpx import ASGITransport, AsyncClient


@pytest.fixture()
async def bridge_client():
    """Async client wired to the bridge ASGI app with lifespan run."""
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        async with app.router.lifespan_context(app):
            yield client


def _emit_audit_rows(app_state: Any, kinds: list[str]) -> None:
    """Force-inject a few episodic_memory rows for the endpoint to project."""
    agent = app_state.persistent_agent
    for i, kind in enumerate(kinds):
        agent.record(
            kind=kind,
            intent_id=f"intent-{i}",
            summary=f"row-{i}",
            payload={"index": i, "kind": kind},
        )


@pytest.mark.asyncio
async def test_audit_recent_default_limit(bridge_client) -> None:
    _emit_audit_rows(app.state, ["intent", "operator_override", "intent"])
    resp = await bridge_client.get("/api/audit/recent")
    assert resp.status_code == 200
    body = resp.json()
    assert "events" in body
    assert "identity_hash" in body
    assert body["limit"] == 10
    assert body["returned"] == len(body["events"])
    assert body["returned"] >= 3
    # Each event has the projected shape.
    for evt in body["events"]:
        assert set(evt.keys()) >= {
            "event_seq",
            "timestamp_utc",
            "kind",
            "intent_id",
            "summary",
            "payload",
        }


@pytest.mark.asyncio
async def test_audit_recent_honours_limit(bridge_client) -> None:
    _emit_audit_rows(app.state, ["intent"] * 5)
    resp = await bridge_client.get("/api/audit/recent", params={"limit": 2})
    assert resp.status_code == 200
    body = resp.json()
    assert body["limit"] == 2
    assert body["returned"] <= 2
    assert len(body["events"]) <= 2


@pytest.mark.asyncio
async def test_audit_recent_rejects_oversized_limit(bridge_client) -> None:
    resp = await bridge_client.get("/api/audit/recent", params={"limit": 5000})
    assert resp.status_code == 400


@pytest.mark.asyncio
async def test_audit_recent_rejects_zero_limit(bridge_client) -> None:
    resp = await bridge_client.get("/api/audit/recent", params={"limit": 0})
    assert resp.status_code == 400

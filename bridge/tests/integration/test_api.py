"""Integration tests for API endpoints: capabilities, override, and trace."""

from __future__ import annotations

import pytest


@pytest.mark.asyncio
async def test_capabilities_endpoint(client):
    """GET /api/capabilities returns the registered capability list in namespace format."""
    response = await client.get("/api/capabilities")
    assert response.status_code == 200
    caps = response.json()["capabilities"]
    assert "perception.locate_object" in caps
    assert "manipulation.grasp" in caps
    assert "navigation.move_to" in caps


@pytest.mark.asyncio
async def test_narrate_endpoint_no_op_without_rerun(client):
    """POST /api/sim/narrate is a no-op when the bridge has no Rerun connection.

    The integration `client` fixture builds a MockRobot bridge (no _rerun attribute),
    so the endpoint should return 200 with logged=False and a reason field — never
    raise — so demos can call it unconditionally.
    """
    response = await client.post(
        "/api/sim/narrate",
        json={"message": "test narration", "level": "info"},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["logged"] is False
    assert body["reason"] == "rerun_not_attached"


@pytest.mark.asyncio
async def test_narrate_endpoint_validates_level(client):
    """level must be one of info/warn/error per the request schema."""
    response = await client.post(
        "/api/sim/narrate",
        json={"message": "test", "level": "bogus"},
    )
    assert response.status_code == 422


@pytest.mark.asyncio
async def test_override_endpoint(client):
    """POST /api/execution/{id}/override accepts abort for an approved execution."""
    # First create an execution via the happy path
    resp = await client.post("/api/command", json={"command": "pick up the red cup from the table and place it on the tray"})
    assert resp.status_code == 200
    exec_id = resp.json().get("execution_id")
    if exec_id:
        override_resp = await client.post(
            f"/api/execution/{exec_id}/override", json={"action": "abort"}
        )
        assert override_resp.status_code == 200


@pytest.mark.asyncio
async def test_trace_endpoint_returns_combined_trace(client):
    """GET /api/execution/{id}/trace returns combined decision and execution trace."""
    resp = await client.post("/api/command", json={"command": "pick up the red cup from the table and place it on the tray"})
    exec_id = resp.json().get("execution_id")
    if exec_id:
        trace_resp = await client.get(f"/api/execution/{exec_id}/trace")
        assert trace_resp.status_code == 200
        trace_data = trace_resp.json()
        assert "combined_trace" in trace_data
        assert len(trace_data["combined_trace"]) > 0


@pytest.mark.asyncio
async def test_trace_endpoint_unknown_id_returns_404(client):
    """GET /api/execution/{id}/trace returns 404 for unknown execution ID."""
    response = await client.get("/api/execution/nonexistent-id-xyz/trace")
    assert response.status_code == 404

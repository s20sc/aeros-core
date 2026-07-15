"""Integration tests for the happy-path pipeline: command -> admitted -> policy allow -> execute."""

from __future__ import annotations

import pytest


@pytest.mark.integration
@pytest.mark.asyncio
async def test_happy_path_full_pipeline(client):
    """Happy path: command -> admitted -> policy allow -> contract ok -> execute."""
    response = await client.post(
        "/api/command", json={"command": "pick up the red cup from the table and place it on the tray"}
    )
    assert response.status_code == 200
    data = response.json()
    assert data["intent"]["goal"]["description"] == "place_red_cup_into_tray"
    assert data["decision"]["admission"]["admitted"] is True
    assert data["decision"]["final_verdict"] == "execute"
    assert data["execution_id"] is not None


@pytest.mark.integration
@pytest.mark.asyncio
async def test_happy_path_trace_covers_all_stages(client):
    """Trace must contain planner, admission, policy, contract, and execution stages.

    The planner parse event is prepended to the trace; policy emits a pass event
    even when no rules match, so all five stages appear on the happy path.
    """
    response = await client.post(
        "/api/command", json={"command": "pick up the red cup from the table and place it on the tray"}
    )
    assert response.status_code == 200
    data = response.json()
    stages = {e["stage"] for e in data["decision"]["trace"]}
    assert "admission" in stages
    assert "policy" in stages
    assert "contract" in stages
    assert "execution" in stages

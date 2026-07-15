"""Integration tests for failure-path scenarios: denial, empty command, unknown intent."""

from __future__ import annotations

import pytest


@pytest.mark.integration
@pytest.mark.asyncio
async def test_policy_denies_restricted_zone(client):
    """Restricted zone -> AEROS denies even though planner parsed successfully."""
    response = await client.post(
        "/api/command",
        json={"command": "enter the restricted area and grab the hazardous object"},
    )
    assert response.status_code == 200
    data = response.json()
    assert data["decision"]["final_verdict"] in ("deny", "require_human_review")
    assert data["execution_id"] is None


@pytest.mark.integration
@pytest.mark.asyncio
async def test_empty_command_returns_error(client):
    """Empty command -> 400 error."""
    response = await client.post("/api/command", json={"command": ""})
    assert response.status_code == 400


@pytest.mark.integration
@pytest.mark.asyncio
async def test_unknown_command_generic_intent_denied(client):
    """Unknown command -> generic intent with no capabilities -> admission denied."""
    response = await client.post("/api/command", json={"command": "fly to the moon"})
    assert response.status_code == 200
    data = response.json()
    assert data["decision"]["admission"]["admitted"] is False

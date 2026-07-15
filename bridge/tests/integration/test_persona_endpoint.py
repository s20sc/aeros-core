"""Integration tests for GET /api/agent/persona (phase F)."""

from __future__ import annotations

import pytest


@pytest.mark.asyncio
async def test_persona_endpoint_returns_default_profile(client) -> None:
    resp = await client.get("/api/agent/persona")
    assert resp.status_code == 200
    body = resp.json()
    assert body["name"] == "default"
    # Defaults defined in PersonaProfile
    assert body["risk_appetite"] == "balanced"
    assert body["human_check"] == "on_high_risk"
    assert body["accept_unsoaked_ecm"] is False
    assert body["min_ecm_soak_days"] == 7


@pytest.mark.asyncio
async def test_identity_endpoint_includes_persona_hash(client) -> None:
    resp = await client.get("/api/agent/identity")
    assert resp.status_code == 200
    body = resp.json()
    assert "persona_hash" in body["manifest"]
    assert body["manifest"]["persona_hash"]  # non-empty for the default persona


@pytest.mark.asyncio
async def test_persona_core_endpoint_byte_equals_persona_in_current_revision(client) -> None:
    """While the adaptive overlay is empty: /agent/persona == /agent/persona/core."""
    merged = await client.get("/api/agent/persona")
    core = await client.get("/api/agent/persona/core")
    assert merged.status_code == 200
    assert core.status_code == 200
    assert merged.json() == core.json()

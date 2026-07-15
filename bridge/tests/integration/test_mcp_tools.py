"""Unit tests for MCP tool rendering.

Each tool calls _get / _post and renders the response as Markdown. We
mock the HTTP layer so the tests don't need a live bridge subprocess.
"""

from __future__ import annotations

from unittest.mock import patch

import pytest

from bridge.mcp import aeros_mcp_server as mcp


@pytest.mark.asyncio
async def test_query_identity_renders_hash_and_drift() -> None:
    fake = {
        "identity_hash": "a4cd808e14b690d6",
        "identity_drift": 0.0,
        "episodic_count": 7,
        "manifest": {
            "system_prompt": "",
            "env_policies_hash": "deadbeef",
            "policy_rules_hash": "cafebabe",
            "ecm_registry_hash": "12345678",
            "runtime_version": "0.5.0",
            "schema_version": "v1",
        },
    }
    with patch.object(mcp, "_get", return_value=fake):
        out = await mcp.aeros_query_identity()
    assert "a4cd808e14b690d6" in out
    assert "0.0" in out
    assert "7 events" in out
    assert "deadbeef" in out


@pytest.mark.asyncio
async def test_query_identity_surfaces_bridge_error() -> None:
    with patch.object(
        mcp, "_get", return_value={"_aeros_mcp_error": "bridge down"}
    ):
        out = await mcp.aeros_query_identity()
    assert "bridge down" in out
    assert "AEROS bridge error" in out


@pytest.mark.asyncio
async def test_get_trace_renders_combined_events() -> None:
    fake = {
        "execution_id": "ex-123",
        "status": "completed",
        "combined_trace": [
            {"stage": "admission", "event_type": "pass", "message": "all caps registered"},
            {"stage": "policy", "event_type": "pass", "message": "no rule blocks"},
            {"stage": "execution", "event_type": "info", "message": "skill done"},
        ],
    }
    with patch.object(mcp, "_get", return_value=fake):
        out = await mcp.aeros_get_trace("ex-123")
    assert "ex-123" in out
    assert "admission" in out
    assert "all caps registered" in out
    assert "skill done" in out


@pytest.mark.asyncio
async def test_get_trace_handles_empty_trace() -> None:
    fake = {"execution_id": "ex-empty", "status": "completed", "combined_trace": []}
    with patch.object(mcp, "_get", return_value=fake):
        out = await mcp.aeros_get_trace("ex-empty")
    assert "trace is empty" in out


@pytest.mark.asyncio
async def test_approve_review_rejects_invalid_action() -> None:
    out = await mcp.aeros_approve_review("ex-1", action="nuke_it")
    assert "Invalid action" in out
    assert "nuke_it" in out


@pytest.mark.asyncio
async def test_approve_review_renders_accepted_response() -> None:
    fake = {
        "execution_id": "ex-1",
        "accepted": True,
        "message": "approved",
    }
    with patch.object(mcp, "_post", return_value=fake):
        out = await mcp.aeros_approve_review("ex-1", action="approve")
    assert "approve" in out
    assert "✓" in out
    assert "ex-1" in out


@pytest.mark.asyncio
async def test_approve_review_renders_rejected_response() -> None:
    fake = {
        "execution_id": "ex-1",
        "accepted": False,
        "message": "no such record",
    }
    with patch.object(mcp, "_post", return_value=fake):
        out = await mcp.aeros_approve_review("ex-1", action="abort")
    assert "✗" in out
    assert "no such record" in out


@pytest.mark.asyncio
async def test_list_capabilities_renders_each() -> None:
    fake = {"capabilities": ["manipulation.grasp", "navigation.move_to"]}
    with patch.object(mcp, "_get", return_value=fake):
        out = await mcp.aeros_list_capabilities()
    assert "manipulation.grasp" in out
    assert "navigation.move_to" in out


@pytest.mark.asyncio
async def test_list_capabilities_handles_empty() -> None:
    fake = {"capabilities": []}
    with patch.object(mcp, "_get", return_value=fake):
        out = await mcp.aeros_list_capabilities()
    assert "(none registered)" in out


@pytest.mark.asyncio
async def test_query_persona_renders_full_profile() -> None:
    fake = {
        "name": "cautious",
        "description": "for high-stakes deployments",
        "risk_appetite": "conservative",
        "human_check": "always",
        "value_ordering": "human_first",
        "verbosity": "verbose",
        "accept_unsoaked_ecm": False,
        "min_ecm_soak_days": 30,
        "tags": ["medical", "elder_care"],
    }
    with patch.object(mcp, "_get", return_value=fake):
        out = await mcp.aeros_query_persona()
    assert "cautious" in out
    assert "conservative" in out
    assert "always" in out
    assert "30" in out
    assert "medical" in out


@pytest.mark.asyncio
async def test_query_evolution_renders_state() -> None:
    async def fake_get(path: str) -> dict:
        return {
            "/api/evolution/active": {"manipulation.grasp": "1.0.0", "navigation.move_to": "1.5.0"},
            "/api/evolution/registry": {
                "manipulation.grasp": ["1.0.0"],
                "navigation.move_to": ["1.0.0", "1.5.0"],
            },
            "/api/evolution/audit": [
                {
                    "timestamp": "2026-04-28T10:00:00",
                    "action": "register",
                    "capability": "navigation.move_to",
                    "from_version": None,
                    "to_version": "1.5.0",
                    "reason": "",
                },
                {
                    "timestamp": "2026-04-28T10:01:00",
                    "action": "upgrade",
                    "capability": "navigation.move_to",
                    "from_version": "1.0.0",
                    "to_version": "1.5.0",
                    "reason": "speed boost",
                },
            ],
            "/api/agent/identity": {
                "identity_hash": "deadbeefcafe",
                "identity_drift": 0.0,
            },
        }[path]

    with patch.object(mcp, "_get", side_effect=fake_get):
        out = await mcp.aeros_query_evolution()
    assert "deadbeefcafe" in out
    assert "manipulation.grasp" in out
    assert "navigation.move_to" in out
    assert "1.5.0" in out
    # The "(known: 1.0.0, 1.5.0)" suffix should appear when len(known) > 1
    assert "1.0.0, 1.5.0" in out
    assert "upgrade" in out


@pytest.mark.asyncio
async def test_upgrade_capability_renders_response() -> None:
    fake = {
        "capability": "manipulation.grasp",
        "active_version": "2.0.0",
        "previous_version": "1.0.0",
        "known_versions": ["1.0.0", "2.0.0"],
        "identity_hash": "deadbeef",
        "identity_drift": 0.0,
        "accepted": True,
        "message": "upgraded manipulation.grasp: 1.0.0 → 2.0.0",
    }
    with patch.object(mcp, "_post", return_value=fake):
        out = await mcp.aeros_upgrade_capability("manipulation.grasp", "2.0.0")
    assert "✓" in out
    assert "manipulation.grasp" in out
    assert "1.0.0" in out
    assert "2.0.0" in out
    assert "deadbeef" in out


@pytest.mark.asyncio
async def test_query_persona_skips_empty_description() -> None:
    fake = {
        "name": "default",
        "description": "",
        "risk_appetite": "balanced",
        "human_check": "on_high_risk",
        "value_ordering": "human_first",
        "verbosity": "balanced",
        "accept_unsoaked_ecm": False,
        "min_ecm_soak_days": 7,
        "tags": [],
    }
    with patch.object(mcp, "_get", return_value=fake):
        out = await mcp.aeros_query_persona()
    assert "description:" not in out  # empty description suppressed

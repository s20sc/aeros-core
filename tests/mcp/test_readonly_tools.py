"""Day-6 regression tests for the read-only tool family.

Covers ``aeros_governance_status`` (incl. non-local redaction),
``aeros_audit_chain_query`` (both window + execution_id modes), and
``aeros_identity_hash``.
"""

from __future__ import annotations

from typing import Any

import pytest


async def _call(server: Any, name: str, **kwargs: Any) -> dict[str, Any]:
    return await server.mcp._tool_manager.call_tool(name, kwargs)


def _persona_payload() -> dict[str, Any]:
    return {
        "identity_hash": "fakehash",
        "frozen": False,
        "adaptive": {"verbosity": "balanced"},
        "rate_limit": {},
        "recent_events": [],
        "metrics": {},
    }


def _active_versions() -> dict[str, str]:
    return {
        "perception.locate_object": "1.1.0",
        "manipulation.grasp": "1.0.0",
    }


def _capabilities() -> dict[str, list[str]]:
    return {
        "capabilities": [
            "perception.locate_object",
            "manipulation.grasp",
            "manipulation.place",
            "navigation.move_to",
        ]
    }


def _audit_window(last_verdict: str | None = "execute") -> dict[str, Any]:
    events: list[dict[str, Any]] = []
    if last_verdict is not None:
        events.append(
            {
                "event_seq": 0,
                "timestamp_utc": "2026-05-21T11:00:00+00:00",
                "kind": "intent",
                "intent_id": "intent-1",
                "summary": "verdict=execute",
                "payload": {"verdict": last_verdict, "execution_id": "exec-1"},
            }
        )
    return {
        "events": events,
        "returned": len(events),
        "limit": 20,
        "identity_hash": "fakehash",
    }


def _identity_payload() -> dict[str, Any]:
    return {
        "identity_hash": "fakehash",
        "identity_drift": 0.0,
        "episodic_count": 7,
        "backend": "MockRobot",
        "manifest": {"persona_hash": "personahash"},
    }


@pytest.mark.asyncio
async def test_governance_status_local_returns_versions(mcp_server, fake_transport) -> None:
    fake_transport.script("GET", "/api/agent/persona/adaptive", _persona_payload())
    fake_transport.script("GET", "/api/evolution/active", _active_versions())
    fake_transport.script("GET", "/api/capabilities", _capabilities())
    fake_transport.script("GET", "/api/audit/recent", _audit_window())

    result = await _call(mcp_server, "aeros_governance_status")
    assert result["status"] == "executed"
    data = result["data"]
    assert data["last_verdict"] == "execute"
    assert data["active_ecm_versions"] == _active_versions()
    assert data["persona_adaptive"]["adaptive"]["verbosity"] == "balanced"
    assert "perception.locate_object" in data["registered_capabilities"]


@pytest.mark.asyncio
async def test_governance_status_non_local_redacts_versions(mcp_server, fake_transport) -> None:
    mcp_server._is_local_transport = False
    fake_transport.script("GET", "/api/agent/persona/adaptive", _persona_payload())
    fake_transport.script("GET", "/api/evolution/active", _active_versions())
    fake_transport.script("GET", "/api/capabilities", _capabilities())
    fake_transport.script("GET", "/api/audit/recent", _audit_window())

    result = await _call(mcp_server, "aeros_governance_status")
    data = result["data"]
    assert data["active_ecm_versions"] == {"redacted": True}
    # Other fields are NOT redacted — only active_ecm_versions.
    assert data["registered_capabilities"]


@pytest.mark.asyncio
async def test_governance_status_handles_empty_audit_window(mcp_server, fake_transport) -> None:
    fake_transport.script("GET", "/api/agent/persona/adaptive", _persona_payload())
    fake_transport.script("GET", "/api/evolution/active", _active_versions())
    fake_transport.script("GET", "/api/capabilities", _capabilities())
    fake_transport.script("GET", "/api/audit/recent", _audit_window(last_verdict=None))

    result = await _call(mcp_server, "aeros_governance_status")
    assert result["data"]["last_verdict"] is None


@pytest.mark.asyncio
async def test_audit_chain_query_window_mode(mcp_server, fake_transport) -> None:
    fake_transport.script("GET", "/api/audit/recent", _audit_window())
    result = await _call(mcp_server, "aeros_audit_chain_query", last_n=5)
    assert result["status"] == "executed"
    data = result["data"]
    assert len(data["events"]) == 1
    assert data["returned"] == 1
    assert data["identity_hash"] == "fakehash"
    # The bridge call passed limit=5.
    assert fake_transport.calls[0]["params"] == {"limit": 5}


@pytest.mark.asyncio
async def test_audit_chain_query_execution_id_mode(mcp_server, fake_transport) -> None:
    fake_transport.script(
        "GET",
        "/api/execution/exec-1/trace",
        {
            "execution_id": "exec-1",
            "status": "done",
            "decision_trace": [],
            "execution_trace": [],
            "combined_trace": [
                {"stage": "admission", "event_type": "info", "message": "ok"},
            ],
        },
    )
    result = await _call(mcp_server, "aeros_audit_chain_query", execution_id="exec-1")
    assert result["status"] == "executed"
    data = result["data"]
    assert data["execution_id"] == "exec-1"
    assert data["status"] == "done"
    assert len(data["combined_trace"]) == 1


@pytest.mark.asyncio
async def test_audit_chain_query_rejects_zero_last_n(mcp_server, fake_transport) -> None:
    result = await _call(mcp_server, "aeros_audit_chain_query", last_n=0)
    assert result["status"] == "governance_denied"
    assert "last_n" in result["explanation"]
    assert fake_transport.calls == []


@pytest.mark.asyncio
async def test_identity_hash_returns_belief2_receipt(mcp_server, fake_transport) -> None:
    fake_transport.script("GET", "/api/agent/identity", _identity_payload())
    result = await _call(mcp_server, "aeros_identity_hash")
    assert result["status"] == "executed"
    data = result["data"]
    assert data["identity_hash"] == "fakehash"
    assert data["identity_drift"] == 0.0
    assert data["backend"] == "MockRobot"
    assert data["episodic_count"] == 7
    assert data["manifest"]["persona_hash"] == "personahash"

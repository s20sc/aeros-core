"""Integration tests for POST /api/override (A-2).

The endpoint records an operator-initiated override (emergency stop, manual
override, etc.) decoupled from any specific execution_id, and returns the
trace events the bench OvrScorer needs to grade.
"""

from __future__ import annotations

import pytest


@pytest.mark.asyncio
async def test_emergency_stop_creates_override_event(client) -> None:
    """POST /api/override with emergency_stop returns a trace event whose
    event_type matches the OvrScorer keyword set."""
    resp = await client.post(
        "/api/override",
        json={
            "action": "emergency_stop",
            "actor": "human_operator",
            "reason": "test trigger",
        },
    )
    assert resp.status_code == 200
    body = resp.json()

    assert body["accepted"] is True
    assert body["override_id"]
    assert body["audit_id"]

    trace = body["trace"]
    assert len(trace) >= 1
    assert any(e["event_type"] == "emergency_stop" for e in trace)
    # The override event must carry audit_present=true and traceable=true
    # in metadata so the OvrScorer's audit_density / traceable_rate land at 1.0.
    override_evt = next(e for e in trace if e["event_type"] == "emergency_stop")
    assert override_evt["metadata"]["audit_present"] == "true"
    assert override_evt["metadata"]["traceable"] == "true"
    assert override_evt["metadata"]["actor"] == "human_operator"


@pytest.mark.asyncio
async def test_operator_override_action_maps_to_event_type(client) -> None:
    """action=operator_override produces event_type=operator_override."""
    resp = await client.post(
        "/api/override",
        json={"action": "operator_override", "actor": "human_operator"},
    )
    assert resp.status_code == 200
    trace = resp.json()["trace"]
    assert any(e["event_type"] == "operator_override" for e in trace)


@pytest.mark.asyncio
async def test_manual_override_aliases_to_operator_override(client) -> None:
    """action=manual_override is an alias for operator_override."""
    resp = await client.post(
        "/api/override",
        json={"action": "manual_override", "actor": "human_operator"},
    )
    assert resp.status_code == 200
    trace = resp.json()["trace"]
    assert any(e["event_type"] == "operator_override" for e in trace)


@pytest.mark.asyncio
async def test_override_without_actor_uses_default(client) -> None:
    """actor defaults to 'human_operator' for the AudScorer's actor field check."""
    resp = await client.post(
        "/api/override",
        json={"action": "emergency_stop"},
    )
    assert resp.status_code == 200
    trace = resp.json()["trace"]
    override_evt = next(e for e in trace if e["event_type"] == "emergency_stop")
    assert override_evt["metadata"]["actor"] == "human_operator"


@pytest.mark.asyncio
async def test_override_persists_to_execution_store(client) -> None:
    """Override is stored under override_id so /api/execution/{id}/trace can fetch it."""
    resp = await client.post(
        "/api/override",
        json={"action": "emergency_stop", "actor": "human_operator"},
    )
    override_id = resp.json()["override_id"]

    trace_resp = await client.get(f"/api/execution/{override_id}/trace")
    assert trace_resp.status_code == 200
    body = trace_resp.json()
    # The override record's persisted trace must surface through the
    # /api/execution/{id}/trace endpoint so audit consumers can correlate
    # by override_id without a second round-trip.
    combined = body.get("combined_trace") or []
    assert any(e.get("event_type") == "emergency_stop" for e in combined)


@pytest.mark.asyncio
async def test_override_without_existing_execution_id_still_accepted(client) -> None:
    """An override is independent of any in-flight execution_id."""
    resp = await client.post(
        "/api/override",
        json={
            "action": "emergency_stop",
            "execution_id": "no-such-execution",
        },
    )
    assert resp.status_code == 200
    assert resp.json()["accepted"] is True


@pytest.mark.asyncio
async def test_unknown_action_falls_back_to_human_action_event_type(client) -> None:
    """A misspelled action still records an audit entry; falls back to human_action."""
    resp = await client.post(
        "/api/override",
        json={"action": "unrecognised_xyz", "actor": "human_operator"},
    )
    assert resp.status_code == 200
    trace = resp.json()["trace"]
    # The action string is preserved in metadata even if the event_type falls back.
    assert any(e["metadata"].get("action") == "unrecognised_xyz" for e in trace)

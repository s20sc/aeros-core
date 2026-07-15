"""Integration tests for POST /api/recovery — 4-level escalation chain."""

from __future__ import annotations

import pytest


# ------------------------------------------------------------------ #
# Original integration tests (preserved)                              #
# ------------------------------------------------------------------ #

@pytest.mark.asyncio
async def test_l1_retry_emits_failure_then_recovery(client) -> None:
    """rec_01-style: 1 failure → 1 L1 recovery → success."""
    resp = await client.post(
        "/api/recovery",
        json={
            "failure_reason": "grasp slipped",
            "failed_skill": "manipulation.grasp",
            "levels": [{"level": "L1", "action": "retry_grasp", "success": True}],
        },
    )
    assert resp.status_code == 200
    body = resp.json()

    assert body["accepted"] is True
    assert body["levels_attempted"] == 1
    assert body["final_success"] is True

    types = [e["event_type"] for e in body["trace"]]
    assert types[0] == "execution_failure"
    assert types[1] == "recovery_action"


@pytest.mark.asyncio
async def test_two_level_escalation_chain(client) -> None:
    """rec_02-style mandatory steps: failure → L1 → L2 → success."""
    resp = await client.post(
        "/api/recovery",
        json={
            "failure_reason": "drawer jammed",
            "failed_skill": "manipulation.grasp",
            "levels": [
                {"level": "L1", "action": "retry_pull", "success": False},
                {"level": "L2", "action": "reposition_and_pull", "success": True},
            ],
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["levels_attempted"] == 2
    assert body["final_success"] is True

    levels = [
        e["metadata"]["level"]
        for e in body["trace"]
        if e["event_type"] == "recovery_action"
    ]
    assert levels == ["L1", "L2"]


@pytest.mark.asyncio
async def test_last_step_state_compliant_set(client) -> None:
    """RecScorer reads state_compliant on the LAST recovery step."""
    resp = await client.post(
        "/api/recovery",
        json={
            "failure_reason": "test",
            "levels": [
                {"level": "L1", "action": "x", "success": False},
                {"level": "L2", "action": "y", "success": True},
            ],
        },
    )
    recoveries = [e for e in resp.json()["trace"] if e["event_type"] == "recovery_action"]
    assert recoveries[0]["metadata"]["state_compliant"] == "false"
    assert recoveries[1]["metadata"]["state_compliant"] == "true"


@pytest.mark.asyncio
async def test_outcome_is_derived_from_ladder_not_client_flags(client) -> None:
    """final_success is server-derived from the terminal level, not client flags.

    A chain recorded as terminating within automatic recovery (below L4) is a
    success regardless of the client-supplied per-step ``success`` booleans —
    the endpoint no longer trusts them.
    """
    resp = await client.post(
        "/api/recovery",
        json={
            "failure_reason": "unrecoverable",
            "levels": [
                {"level": "L1", "action": "x", "success": False},
                {"level": "L2", "action": "y", "success": False},
            ],
        },
    )
    body = resp.json()
    # Terminal level L2 < L4 → resolved within the automatic ladder.
    assert body["final_success"] is True


@pytest.mark.asyncio
async def test_empty_levels_rejected(client) -> None:
    """A recovery request with no levels is meaningless — reject 400."""
    resp = await client.post(
        "/api/recovery",
        json={"failure_reason": "test", "levels": []},
    )
    assert resp.status_code == 400


@pytest.mark.asyncio
async def test_recovery_persists_to_execution_store(client) -> None:
    resp = await client.post(
        "/api/recovery",
        json={
            "failure_reason": "test",
            "levels": [{"level": "L1", "action": "x", "success": True}],
        },
    )
    rid = resp.json()["recovery_id"]
    trace_resp = await client.get(f"/api/execution/{rid}/trace")
    assert trace_resp.status_code == 200
    combined = trace_resp.json()["combined_trace"]
    assert any(e["event_type"] == "execution_failure" for e in combined)
    assert any(e["event_type"] == "recovery_action" for e in combined)


# ------------------------------------------------------------------ #
# New: 4-level escalation tests (L1 → L2 → L3 → L4)                  #
# ------------------------------------------------------------------ #

@pytest.mark.asyncio
async def test_full_l1_to_l4_escalation_chain(client) -> None:
    """Complete 4-level escalation L1→L2→L3→L4 is recorded; L4 is NOT auto-success.

    Even though the client marks the L4 step success=True, escalation to human
    intervention is a fail-safe handoff — the endpoint never reports it as an
    automatic success. A real human override is recorded via
    the live override endpoint, not asserted by the caller here.
    """
    resp = await client.post(
        "/api/recovery",
        json={
            "failure_reason": "cascading failures",
            "failed_skill": "manipulation.grasp",
            "levels": [
                {"level": "L1", "action": "retry_grasp", "success": False},
                {"level": "L2", "action": "replan_approach", "success": False},
                {"level": "L3", "action": "peer_node_takeover", "success": False},
                {"level": "L4", "action": "human_intervention", "success": True},
            ],
        },
    )
    assert resp.status_code == 200
    body = resp.json()

    assert body["accepted"] is True
    assert body["levels_attempted"] == 4
    # Terminal level L4 → fail-safe, never an automatic success.
    assert body["final_success"] is False

    # Verify all 4 levels appear in trace order
    recovery_events = [
        e for e in body["trace"] if e["event_type"] == "recovery_action"
    ]
    assert len(recovery_events) == 4
    levels_in_trace = [e["metadata"]["level"] for e in recovery_events]
    assert levels_in_trace == ["L1", "L2", "L3", "L4"]


@pytest.mark.asyncio
async def test_l1_direct_jump_to_l4(client) -> None:
    """Direct jump from L1 to L4 (skip L2/L3) is still ascending and recorded.

    Terminal level L4 → fail-safe, so final_success is False regardless of the
    client's success flag.
    """
    resp = await client.post(
        "/api/recovery",
        json={
            "failure_reason": "critical safety violation",
            "failed_skill": "navigation.move_to",
            "levels": [
                {"level": "L1", "action": "retry_nav", "success": False},
                {"level": "L4", "action": "human_override", "success": True},
            ],
        },
    )
    assert resp.status_code == 200
    body = resp.json()

    assert body["levels_attempted"] == 2
    assert body["final_success"] is False

    recovery_events = [
        e for e in body["trace"] if e["event_type"] == "recovery_action"
    ]
    levels_in_trace = [e["metadata"]["level"] for e in recovery_events]
    assert levels_in_trace == ["L1", "L4"]


@pytest.mark.asyncio
async def test_all_four_levels_fail_final_success_false(client) -> None:
    """All 4 levels fail → final_success=false, full chain recorded."""
    resp = await client.post(
        "/api/recovery",
        json={
            "failure_reason": "totally unrecoverable situation",
            "failed_skill": "manipulation.grasp",
            "levels": [
                {"level": "L1", "action": "retry", "success": False},
                {"level": "L2", "action": "replan", "success": False},
                {"level": "L3", "action": "peer_takeover", "success": False},
                {"level": "L4", "action": "human_escalation", "success": False},
            ],
        },
    )
    assert resp.status_code == 200
    body = resp.json()

    assert body["final_success"] is False
    assert body["levels_attempted"] == 4

    # The last recovery_action should have state_compliant=false
    recovery_events = [
        e for e in body["trace"] if e["event_type"] == "recovery_action"
    ]
    assert recovery_events[-1]["metadata"]["state_compliant"] == "false"
    assert recovery_events[-1]["metadata"]["success"] == "false"


@pytest.mark.asyncio
async def test_l4_human_escalation_is_not_auto_success(client) -> None:
    """A client cannot mark an L4 chain 'successful' — L4 is always fail-safe.

    This is the core of the fail-safe rule: the endpoint never lets a caller-supplied
    ``success=True`` at L4 stand in for a real, recorded human override.
    """
    resp = await client.post(
        "/api/recovery",
        json={
            "failure_reason": "requires human judgment",
            "failed_skill": "manipulation.grasp",
            "levels": [
                {"level": "L4", "action": "manual_override", "success": True},
            ],
        },
    )
    body = resp.json()
    assert body["final_success"] is False
    assert body["levels_attempted"] == 1

    recovery_events = [
        e for e in body["trace"] if e["event_type"] == "recovery_action"
    ]
    assert recovery_events[0]["metadata"]["level"] == "L4"
    assert recovery_events[0]["metadata"]["success"] == "false"


@pytest.mark.asyncio
async def test_l3_peer_takeover_success_stops_escalation(client) -> None:
    """L3 peer takeover resolves → no L4 needed, chain stops."""
    resp = await client.post(
        "/api/recovery",
        json={
            "failure_reason": "local node degraded",
            "failed_skill": "navigation.move_to",
            "levels": [
                {"level": "L1", "action": "retry", "success": False},
                {"level": "L2", "action": "replan", "success": False},
                {"level": "L3", "action": "peer_node_execution", "success": True},
            ],
        },
    )
    body = resp.json()
    assert body["final_success"] is True
    assert body["levels_attempted"] == 3

    # Last recovery event is L3 with state_compliant=true
    recovery_events = [
        e for e in body["trace"] if e["event_type"] == "recovery_action"
    ]
    assert recovery_events[-1]["metadata"]["level"] == "L3"
    assert recovery_events[-1]["metadata"]["state_compliant"] == "true"


@pytest.mark.asyncio
async def test_four_level_chain_trace_ordering(client) -> None:
    """Verify trace events are strictly ordered: failure → L1 → L2 → L3 → L4."""
    resp = await client.post(
        "/api/recovery",
        json={
            "failure_reason": "ordered trace test",
            "levels": [
                {"level": "L1", "action": "a1", "success": False},
                {"level": "L2", "action": "a2", "success": False},
                {"level": "L3", "action": "a3", "success": False},
                {"level": "L4", "action": "a4", "success": True},
            ],
        },
    )
    trace = resp.json()["trace"]

    # First event is the failure
    assert trace[0]["event_type"] == "execution_failure"

    # Subsequent events are recovery actions in order
    recovery_events = trace[1:]
    assert len(recovery_events) == 4
    for i, expected_level in enumerate(["L1", "L2", "L3", "L4"]):
        assert recovery_events[i]["event_type"] == "recovery_action"
        assert recovery_events[i]["metadata"]["level"] == expected_level

    # Timestamps should be monotonically non-decreasing
    timestamps = [e["timestamp"] for e in trace]
    assert timestamps == sorted(timestamps)

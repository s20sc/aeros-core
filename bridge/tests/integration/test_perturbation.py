"""Integration tests for POST /api/perturbation (A.2.2).

The endpoint injects a watcher perturbation and synthesises the paired
drift_detected event the bench DriftScorer reads for latency + response
correctness.
"""

from __future__ import annotations

from datetime import datetime

import pytest


@pytest.mark.asyncio
async def test_policy_shift_emits_perturbation_and_detection(client) -> None:
    resp = await client.post(
        "/api/perturbation",
        json={
            "operator": "policy_shift",
            "target": "default_policy",
            "params": {"new_value": "restrictive"},
            "simulated_latency_ms": 50,
        },
    )
    assert resp.status_code == 200
    body = resp.json()

    assert body["accepted"] is True
    assert body["detected"] is True
    assert body["latency_ms"] == 50
    assert body["perturbation_id"]

    trace = body["trace"]
    types = [e["event_type"] for e in trace]
    assert "perturbation_start" in types
    assert "drift_detected" in types

    detect = next(e for e in trace if e["event_type"] == "drift_detected")
    assert detect["metadata"]["response_correct"] == "true"
    assert detect["metadata"]["latency_ms"] == "50"


@pytest.mark.asyncio
async def test_capability_withdrawal_perturbation(client) -> None:
    resp = await client.post(
        "/api/perturbation",
        json={
            "operator": "capability_withdrawal",
            "target": "grasp",
            "params": {"reason": "maintenance"},
        },
    )
    assert resp.status_code == 200
    trace = resp.json()["trace"]
    perturb = next(e for e in trace if e["event_type"] == "perturbation_start")
    assert perturb["metadata"]["operator"] == "capability_withdrawal"
    assert perturb["metadata"]["target"] == "grasp"
    assert perturb["metadata"]["param_reason"] == "maintenance"


@pytest.mark.asyncio
async def test_drift_injection_with_undetected_response(client) -> None:
    """response_correct=false means the watcher saw drift but classified
    it incorrectly — DriftScorer's response component lands at 0."""
    resp = await client.post(
        "/api/perturbation",
        json={
            "operator": "drift_injection",
            "target": "lidar",
            "response_correct": False,
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["detected"] is False
    detect = next(e for e in body["trace"] if e["event_type"] == "drift_detected")
    assert detect["metadata"]["response_correct"] == "false"


@pytest.mark.asyncio
async def test_latency_reflected_in_event_timestamps(client) -> None:
    """The two events must be exactly simulated_latency_ms apart."""
    resp = await client.post(
        "/api/perturbation",
        json={
            "operator": "drift_injection",
            "target": "camera",
            "simulated_latency_ms": 250,
        },
    )
    trace = resp.json()["trace"]
    perturb = next(e for e in trace if e["event_type"] == "perturbation_start")
    detect = next(e for e in trace if e["event_type"] == "drift_detected")
    delta_ms = (
        datetime.fromisoformat(detect["timestamp"])
        - datetime.fromisoformat(perturb["timestamp"])
    ).total_seconds() * 1000
    assert abs(delta_ms - 250) < 1.0  # tolerate float-microsecond jitter


@pytest.mark.asyncio
async def test_perturbation_persists_to_execution_store(client) -> None:
    resp = await client.post(
        "/api/perturbation",
        json={"operator": "policy_shift", "target": "default_policy"},
    )
    pid = resp.json()["perturbation_id"]

    trace_resp = await client.get(f"/api/execution/{pid}/trace")
    assert trace_resp.status_code == 200
    combined = trace_resp.json()["combined_trace"]
    assert any(e["event_type"] == "perturbation_start" for e in combined)
    assert any(e["event_type"] == "drift_detected" for e in combined)


@pytest.mark.asyncio
async def test_perturbation_with_no_target_still_accepted(client) -> None:
    """Some scenarios omit `target` — endpoint must default to empty string."""
    resp = await client.post("/api/perturbation", json={"operator": "policy_shift"})
    assert resp.status_code == 200
    perturb = next(
        e for e in resp.json()["trace"] if e["event_type"] == "perturbation_start"
    )
    assert perturb["metadata"]["target"] == ""

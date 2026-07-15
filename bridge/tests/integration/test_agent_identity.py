"""Integration tests for /api/agent/identity and episodic-memory wiring."""

from __future__ import annotations

import pytest

from bridge.tests._helpers import make_intent


@pytest.mark.asyncio
async def test_identity_endpoint_returns_hash_and_zero_drift(client) -> None:
    """At a clean startup the persistent agent reports zero drift."""
    response = await client.get("/api/agent/identity")
    assert response.status_code == 200
    body = response.json()
    assert body["identity_drift"] == 0.0
    assert isinstance(body["identity_hash"], str)
    assert len(body["identity_hash"]) == 64  # SHA-256 hex
    assert body["episodic_count"] >= 0
    assert body["backend"] == "MockRobot"
    manifest = body["manifest"]
    assert manifest["system_prompt"]
    for field in ("env_policies_hash", "policy_rules_hash", "ecm_registry_hash"):
        assert manifest[field]


@pytest.mark.asyncio
async def test_identity_hash_stable_across_intents(client) -> None:
    """Submitting intents must not perturb identity (identity invariance)."""
    before = (await client.get("/api/agent/identity")).json()["identity_hash"]

    # Run several diverse intents.
    for command in (
        "place the red cup on the tray",
        "deliver the box to the destination",
        "do something unknown",
    ):
        await client.post("/api/command", json={"command": command})

    after_body = (await client.get("/api/agent/identity")).json()
    assert after_body["identity_hash"] == before
    assert after_body["identity_drift"] == 0.0


@pytest.mark.asyncio
async def test_episodic_memory_grows_per_intent(client) -> None:
    """Each handled intent appends exactly one episodic record.

    Uses a grasp-only intent whose executor succeeds under the mock
    backend, so no side-channel rows (e.g. failure-driven persona
    adaptations) are written and the count grows by exactly one per
    intent.
    """
    initial = (await client.get("/api/agent/identity")).json()["episodic_count"]

    for _ in range(3):
        intent = make_intent(
            ["manipulation.grasp"],
            goal="place the red cup on the tray",
            risk_level="medium",
            extra_context={"object": "red_cup", "target": "tray"},
            planner_id="identity-test",
        )
        await client.post("/api/intent", json=intent.model_dump(mode="json"))

    final = (await client.get("/api/agent/identity")).json()["episodic_count"]
    assert final == initial + 3

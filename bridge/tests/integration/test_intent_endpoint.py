"""Integration tests for the canonical /api/intent and /api/intent/{planner_id} endpoints."""

from __future__ import annotations

import pytest

from bridge.tests._helpers import make_intent


@pytest.mark.integration
@pytest.mark.asyncio
async def test_canonical_intent_happy_path(client) -> None:
    """A canonical StructuredIntent posted to /api/intent runs through the full pipeline."""
    intent = make_intent(
        ["perception.locate_object", "manipulation.grasp"],
        goal="Place red cup into tray",
        risk_level="medium",
        extra_context={"object": "red_cup", "target": "tray"},
        planner_id="external-planner-test",
    )

    response = await client.post("/api/intent", json=intent.model_dump(mode="json"))
    assert response.status_code == 200

    data = response.json()
    assert data["decision"]["final_verdict"] == "execute"
    assert data["decision"]["admission"]["admitted"] is True
    assert data["execution_id"] is not None
    # The intake trace event should record the canonical receipt
    intake_events = [
        e for e in data["decision"]["trace"] if "Canonical StructuredIntent received" in e["message"]
    ]
    assert len(intake_events) == 1
    assert intake_events[0]["metadata"]["planner_id"] == "external-planner-test"


@pytest.mark.integration
@pytest.mark.asyncio
async def test_canonical_intent_invalid_payload_returns_400(client) -> None:
    """A malformed body must yield 400 with a Pydantic validation error."""
    response = await client.post("/api/intent", json={"goal": "missing required fields"})
    assert response.status_code == 400
    assert "Invalid StructuredIntent" in response.json()["detail"]


@pytest.mark.integration
@pytest.mark.asyncio
async def test_canonical_intent_policy_denies_restricted_zone(client) -> None:
    """An intent whose context.zone == 'restricted' is denied at the policy gate."""
    intent = make_intent(
        ["navigation.move_to", "manipulation.grasp"],
        goal="Enter restricted area",
        risk_level="high",
        zone="restricted",
        human_nearby=True,
        planner_id="external-planner-test",
    )
    response = await client.post("/api/intent", json=intent.model_dump(mode="json"))
    assert response.status_code == 200
    data = response.json()
    assert data["decision"]["final_verdict"] == "deny"


@pytest.mark.integration
@pytest.mark.asyncio
async def test_native_intent_openclaw_adapter(client) -> None:
    """The /api/intent/openclaw endpoint uses OpenClawAdapter.from_openclaw_plan() server-side."""
    plan = {
        "task": "Place red cup into tray",
        "tool_calls": [
            {
                "name": "perception.locate_object",
                "ecm": "perception.object_detect",
                "args": {"target": "red_cup"},
            },
            {
                "name": "manipulation.grasp",
                "ecm": "manip.grasp_basic",
                "args": {"object": "red_cup"},
            },
        ],
        "metadata": {"risk": "low"},
    }
    response = await client.post("/api/intent/openclaw", json=plan)
    assert response.status_code == 200
    data = response.json()
    assert data["decision"]["final_verdict"] == "execute"
    # Intake trace should record adaptation from native shape
    intake_events = [
        e for e in data["decision"]["trace"] if "openclaw" in e["message"].lower()
    ]
    assert len(intake_events) >= 1


@pytest.mark.integration
@pytest.mark.asyncio
async def test_native_intent_unknown_planner_returns_404(client) -> None:
    """Asking for a planner_id that has no registered adapter returns 404."""
    response = await client.post(
        "/api/intent/unregistered_planner",
        json={"task": "test", "tool_calls": []},
    )
    assert response.status_code == 404
    assert "No native adapter registered" in response.json()["detail"]


@pytest.mark.integration
@pytest.mark.asyncio
async def test_native_intent_openclaw_invalid_payload_returns_400(client) -> None:
    """An openclaw plan with no task field must be rejected as 400."""
    response = await client.post(
        "/api/intent/openclaw",
        json={"tool_calls": [{"name": "x", "ecm": "y", "args": {}}]},
    )
    assert response.status_code == 400
    assert "Adapter rejected payload" in response.json()["detail"]

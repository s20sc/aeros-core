"""End-to-end HTTP tests for the HumanOverrideInterface verdict path.

Exercises the full route layer: a planner submits a StructuredIntent that
triggers `require_human_review` because of env_policy approval rules, then an
operator approves or aborts via /api/execution/{id}/override.
"""

from __future__ import annotations

import pytest


def _build_human_shared_intent_payload(*, max_force_n: float = 40.0) -> dict:
    """Canonical StructuredIntent that should land on the human_shared review path.

    env=human_shared, risk_level=medium → HumanOverrideInterface returns
    APPROVAL_REQUIRED triggered by env_policy. MODIFY also clamps force.
    """
    return {
        "schema_version": "v1",
        "planner_id": "test-suite",
        "goal": {
            "description": "pick up cup near operator",
            "natural_language": "Pick up the red cup carefully",
            "priority": "normal",
        },
        "proposed_skills": [
            {
                "skill_id": "manipulation.grasp",
                "ecm_id": "manip.grasp_basic",
                "parameters": {"max_force_n": max_force_n, "object": "red_cup"},
                "risk_hints": [],
                "contract": {
                    "perm": {
                        "risk_level": "medium",
                        "physical": {"max_force_n": max_force_n},
                        "network_access": False,
                        "audit_level": None,
                    },
                },
            },
        ],
        "context": {
            "world_state_snapshot": {"environment": "human_shared", "object": "red_cup"},
            "constraints": [],
        },
    }


@pytest.mark.asyncio
async def test_human_review_record_created_for_human_shared_env(client) -> None:
    """A human_shared + medium-risk intent yields a pending_review record on POST /api/intent."""
    resp = await client.post("/api/intent", json=_build_human_shared_intent_payload())
    assert resp.status_code == 200
    body = resp.json()

    assert body["decision"]["final_verdict"] == "require_human_review"
    assert body["decision"]["human_review"]["authority_mode"] == "approval_required"
    assert body["decision"]["human_review"]["triggered_by"] == "env_policy"
    assert body["decision"]["human_review"]["environment"] == "human_shared"

    # MODIFY still produced its audit record even though we're holding for review.
    assert len(body["decision"]["modifications"]) == 1
    assert body["decision"]["modifications"][0]["clamped"] == 25.0

    # Execution result must be None because the run is held.
    assert body["execution_result"] is None
    assert body["execution_id"] is not None


@pytest.mark.asyncio
async def test_override_approve_resolves_human_review_record(client) -> None:
    """POST /api/execution/{id}/override with action=approve flips the held status."""
    resp = await client.post("/api/intent", json=_build_human_shared_intent_payload())
    assert resp.status_code == 200
    exec_id = resp.json()["execution_id"]
    assert exec_id is not None

    override = await client.post(
        f"/api/execution/{exec_id}/override",
        json={"action": "approve"},
    )
    assert override.status_code == 200
    payload = override.json()
    assert payload["accepted"] is True
    assert payload["execution_id"] == exec_id


@pytest.mark.asyncio
async def test_override_abort_is_accepted(client) -> None:
    """An operator can abort a held execution via the override endpoint."""
    resp = await client.post("/api/intent", json=_build_human_shared_intent_payload())
    exec_id = resp.json()["execution_id"]
    assert exec_id is not None

    override = await client.post(
        f"/api/execution/{exec_id}/override",
        json={"action": "abort"},
    )
    assert override.status_code == 200
    assert override.json()["accepted"] is True


@pytest.mark.asyncio
async def test_override_unknown_action_rejected(client) -> None:
    """Unknown override actions return accepted=false at the recovery bridge level."""
    resp = await client.post("/api/intent", json=_build_human_shared_intent_payload())
    exec_id = resp.json()["execution_id"]

    override = await client.post(
        f"/api/execution/{exec_id}/override",
        json={"action": "yolo"},
    )
    assert override.status_code == 200
    assert override.json()["accepted"] is False


@pytest.mark.asyncio
async def test_trace_endpoint_includes_override_event_for_held_intent(client) -> None:
    """The held decision trace must include the [override] gate event."""
    resp = await client.post("/api/intent", json=_build_human_shared_intent_payload())
    exec_id = resp.json()["execution_id"]
    assert exec_id is not None

    trace_resp = await client.get(f"/api/execution/{exec_id}/trace")
    assert trace_resp.status_code == 200
    trace = trace_resp.json()["combined_trace"]

    override_events = [evt for evt in trace if evt["stage"] == "override"]
    assert override_events, "expected at least one override-stage event in the trace"
    assert override_events[0]["metadata"]["authority_mode"] == "approval_required"

"""Day-4 regression tests for ``aeros_perception_locate``."""

from __future__ import annotations

from typing import Any

import pytest


def _execute_intent_response(
    *,
    object_pose: list[float] = None,
    confidence: float = 0.92,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a fake bridge ``CommandResponse`` for a successful intent."""
    if object_pose is None:
        object_pose = [0.3, 0.1, 0.8]
    skill_outputs = {
        "perception.locate_object": {
            "object_pose": object_pose,
            "confidence": confidence,
            "note": "ee-position placeholder",
            **(extra or {}),
        }
    }
    return {
        "execution_id": "exec-perception-fake",
        "intent": {},
        "decision": {
            "final_verdict": "execute",
            "verdict_reason": "admitted",
        },
        "execution_result": {
            "success": True,
            "trace": [],
            "skill_outputs": skill_outputs,
        },
    }


async def _call_tool(server: Any, name: str, **kwargs: Any) -> dict[str, Any]:
    """Invoke a registered FastMCP tool by name via the public manager API."""
    return await server.mcp._tool_manager.call_tool(name, kwargs)


@pytest.mark.asyncio
async def test_locate_returns_executed_with_object_id(mcp_server, fake_transport) -> None:
    fake_transport.script("POST", "/api/intent", _execute_intent_response())
    result = await _call_tool(mcp_server, "aeros_perception_locate", object_class="red_cup")
    assert result["status"] == "executed"
    data = result["data"]
    assert data["pose"] == [0.3, 0.1, 0.8]
    assert data["confidence"] == pytest.approx(0.92)
    assert isinstance(data["object_id"], str) and len(data["object_id"]) >= 8
    assert data["perception_epoch"] == 1
    assert data["object_class"] == "red_cup"
    assert data["execution_id"] == "exec-perception-fake"
    assert "expires_at" in data
    # Handle is registered for downstream grasp/place lookup.
    state = mcp_server.perception_state.snapshot()
    assert data["object_id"] in state["active_handles"]


@pytest.mark.asyncio
async def test_locate_passes_object_class_into_intent(mcp_server, fake_transport) -> None:
    fake_transport.script("POST", "/api/intent", _execute_intent_response())
    await _call_tool(
        mcp_server,
        "aeros_perception_locate",
        object_class="apple",
        confidence_threshold=0.7,
    )
    body = fake_transport.calls[0]["body"]
    skill = body["proposed_skills"][0]
    assert skill["skill_id"] == "perception.locate_object"
    assert skill["parameters"]["object_class"] == "apple"
    assert skill["parameters"]["confidence_threshold"] == pytest.approx(0.7)


@pytest.mark.asyncio
async def test_locate_denied_when_capability_missing(mcp_server, fake_transport) -> None:
    mcp_server.capability_whitelist = frozenset(["navigation.move_to"])
    result = await _call_tool(mcp_server, "aeros_perception_locate", object_class="red_cup")
    assert result["status"] == "governance_denied"
    assert "perception.locate_object" in result["explanation"]
    # The tool MUST NOT hit the bridge when the capability is not registered.
    assert fake_transport.calls == []


@pytest.mark.asyncio
async def test_locate_rejects_bad_confidence(mcp_server, fake_transport) -> None:
    result = await _call_tool(
        mcp_server,
        "aeros_perception_locate",
        object_class="red_cup",
        confidence_threshold=2.0,
    )
    assert result["status"] == "governance_denied"
    assert "confidence_threshold" in result["explanation"]
    assert fake_transport.calls == []


@pytest.mark.asyncio
async def test_locate_maps_deny_verdict_to_governance_denied(mcp_server, fake_transport) -> None:
    fake_transport.script(
        "POST",
        "/api/intent",
        {
            "execution_id": None,
            "intent": {},
            "decision": {
                "final_verdict": "deny",
                "verdict_reason": "restricted zone",
            },
            "execution_result": None,
        },
    )
    result = await _call_tool(mcp_server, "aeros_perception_locate", object_class="red_cup")
    assert result["status"] == "governance_denied"
    assert "restricted zone" in result["explanation"]
    # No handle minted on deny.
    assert mcp_server.perception_state.snapshot()["active_handles"] == []

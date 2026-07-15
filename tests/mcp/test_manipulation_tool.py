"""Day-5 regression tests for grasp + place + stale-handle path."""

from __future__ import annotations

import time
from typing import Any

import pytest


def _perception_intent_response(pose: list[float] = None) -> dict[str, Any]:
    if pose is None:
        pose = [0.4, 0.0, 0.7]
    return {
        "execution_id": "exec-loc-1",
        "intent": {},
        "decision": {"final_verdict": "execute", "verdict_reason": "admitted"},
        "execution_result": {
            "success": True,
            "trace": [],
            "skill_outputs": {
                "perception.locate_object": {
                    "object_pose": pose,
                    "confidence": 0.9,
                }
            },
        },
    }


def _grasp_intent_response(
    *,
    success: bool = True,
    force_n: float = 8.5,
    verdict: str = "execute",
) -> dict[str, Any]:
    return {
        "execution_id": "exec-grasp-1",
        "intent": {},
        "decision": {"final_verdict": verdict, "verdict_reason": "admitted"},
        "execution_result": {
            "success": success,
            "trace": [],
            "skill_outputs": {"manipulation.grasp": {"success": success, "grasp_force_n": force_n}},
        },
    }


def _place_intent_response(
    *,
    actual_xyz: list[float] = None,
    released: bool = True,
) -> dict[str, Any]:
    if actual_xyz is None:
        actual_xyz = [0.5, 0.2, 0.0]
    return {
        "execution_id": "exec-place-1",
        "intent": {},
        "decision": {"final_verdict": "execute", "verdict_reason": "admitted"},
        "execution_result": {
            "success": True,
            "trace": [],
            "skill_outputs": {
                "manipulation.place": {
                    "success": True,
                    "actual_xyz": actual_xyz,
                    "released": released,
                }
            },
        },
    }


async def _call(server: Any, name: str, **kwargs: Any) -> dict[str, Any]:
    return await server.mcp._tool_manager.call_tool(name, kwargs)


@pytest.mark.asyncio
async def test_locate_then_grasp_succeeds(mcp_server, fake_transport) -> None:
    fake_transport.script("POST", "/api/intent", _perception_intent_response())
    fake_transport.script("POST", "/api/intent", _grasp_intent_response())

    locate = await _call(mcp_server, "aeros_perception_locate", object_class="red_cup")
    assert locate["status"] == "executed"
    object_id = locate["data"]["object_id"]

    grasp = await _call(mcp_server, "aeros_manipulation_grasp", object_id=object_id)
    assert grasp["status"] == "executed"
    assert grasp["data"]["success"] is True
    assert grasp["data"]["grasp_force_n"] == pytest.approx(8.5)
    assert grasp["data"]["object_id"] == object_id


@pytest.mark.asyncio
async def test_grasp_threads_pose_into_intent(mcp_server, fake_transport) -> None:
    fake_transport.script("POST", "/api/intent", _perception_intent_response([0.4, 0.0, 0.7]))
    fake_transport.script("POST", "/api/intent", _grasp_intent_response())

    locate = await _call(mcp_server, "aeros_perception_locate", object_class="red_cup")
    object_id = locate["data"]["object_id"]
    await _call(mcp_server, "aeros_manipulation_grasp", object_id=object_id)

    grasp_call = fake_transport.calls[-1]["body"]["proposed_skills"][0]
    assert grasp_call["skill_id"] == "manipulation.grasp"
    assert grasp_call["parameters"]["object_id"] == object_id
    assert grasp_call["parameters"]["object_x"] == pytest.approx(0.4)
    assert grasp_call["parameters"]["object_y"] == pytest.approx(0.0)
    assert grasp_call["parameters"]["object_z"] == pytest.approx(0.7)
    assert grasp_call["parameters"]["object_class"] == "red_cup"


@pytest.mark.asyncio
async def test_grasp_unknown_object_id_returns_denied(mcp_server, fake_transport) -> None:
    result = await _call(mcp_server, "aeros_manipulation_grasp", object_id="ghost-id-123")
    assert result["status"] == "governance_denied"
    assert result["alternative_hints"] == ["re-run aeros_perception_locate"]
    assert fake_transport.calls == []


@pytest.mark.asyncio
async def test_grasp_after_ttl_expiry_denied(mcp_server, fake_transport) -> None:
    """Stale-handle regression — TTL expiry path.

    Drives the registry's TTL gate by issuing a handle with a 0-second
    TTL so the first lookup sees ``expires_at <= now``.
    """
    mcp_server.perception_state.ttl_seconds = 0.0
    fake_transport.script("POST", "/api/intent", _perception_intent_response())

    locate = await _call(mcp_server, "aeros_perception_locate", object_class="red_cup")
    object_id = locate["data"]["object_id"]

    # Let the wall clock tick past expiry.
    time.sleep(0.01)
    grasp = await _call(mcp_server, "aeros_manipulation_grasp", object_id=object_id)
    assert grasp["status"] == "governance_denied"
    assert "stale" in grasp["explanation"]
    assert grasp["alternative_hints"] == ["re-run aeros_perception_locate"]
    # Only the perception intent reached the bridge — grasp short-circuited.
    assert len(fake_transport.calls) == 1


@pytest.mark.asyncio
async def test_scene_reset_invalidates_handle(mcp_server, fake_transport) -> None:
    """Stale-handle regression — epoch-bump path.

    A scene reset bumps ``perception_epoch`` and clears the registry;
    the prior handle is then stale by construction.
    """
    fake_transport.script("POST", "/api/intent", _perception_intent_response())
    locate = await _call(mcp_server, "aeros_perception_locate", object_class="red_cup")
    object_id = locate["data"]["object_id"]
    issued_epoch = locate["data"]["perception_epoch"]

    new_epoch = mcp_server.perception_state.scene_reset()
    assert new_epoch == issued_epoch + 1

    grasp = await _call(mcp_server, "aeros_manipulation_grasp", object_id=object_id)
    assert grasp["status"] == "governance_denied"
    assert grasp["alternative_hints"] == ["re-run aeros_perception_locate"]


@pytest.mark.asyncio
async def test_pick_and_place_end_to_end(mcp_server, fake_transport) -> None:
    fake_transport.script("POST", "/api/intent", _perception_intent_response())
    fake_transport.script("POST", "/api/intent", _grasp_intent_response())
    fake_transport.script("POST", "/api/intent", _place_intent_response(actual_xyz=[0.5, 0.2, 0.0]))

    locate = await _call(mcp_server, "aeros_perception_locate", object_class="red_cup")
    grasp = await _call(
        mcp_server,
        "aeros_manipulation_grasp",
        object_id=locate["data"]["object_id"],
    )
    place = await _call(
        mcp_server,
        "aeros_manipulation_place",
        target=[0.5, 0.2, 0.0],
    )

    assert locate["status"] == grasp["status"] == place["status"] == "executed"
    assert place["data"]["actual_xyz"] == [0.5, 0.2, 0.0]
    assert place["data"]["released"] is True
    # Three intents in order: perception, grasp, place.
    intents = [
        c["body"]["proposed_skills"][0]["skill_id"]
        for c in fake_transport.calls
        if c["method"] == "POST"
    ]
    assert intents == [
        "perception.locate_object",
        "manipulation.grasp",
        "manipulation.place",
    ]


@pytest.mark.asyncio
async def test_place_rejects_wrong_length(mcp_server, fake_transport) -> None:
    result = await _call(mcp_server, "aeros_manipulation_place", target=[0.5, 0.2])
    assert result["status"] == "governance_denied"
    assert "exactly 3" in result["explanation"]
    assert fake_transport.calls == []


@pytest.mark.asyncio
async def test_grasp_with_empty_string_rejected(mcp_server, fake_transport) -> None:
    result = await _call(mcp_server, "aeros_manipulation_grasp", object_id="   ")
    assert result["status"] == "governance_denied"
    assert "object_id" in result["explanation"]
    assert fake_transport.calls == []

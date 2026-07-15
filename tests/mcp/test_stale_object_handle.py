"""Dedicated regression — stale-handle dispatch path.

Two scenarios from the AEROS design:

1. ``aeros_perception_locate → wait > TTL → aeros_manipulation_grasp(stale_id)``
   must return ``status: governance_denied`` with
   ``alternative_hints: ["re-run aeros_perception_locate"]``.
2. Scene reset → old ``object_id`` from prior epoch → grasp → denied.

Mirrors the coverage in ``test_manipulation_tool.py`` but kept as a
standalone file so this regression can be run in isolation
to confirm the stale-handle defence stays intact after a refactor.
"""

from __future__ import annotations

import time
from typing import Any

import pytest


def _locate_response() -> dict[str, Any]:
    return {
        "execution_id": "exec-loc",
        "intent": {},
        "decision": {"final_verdict": "execute", "verdict_reason": "admitted"},
        "execution_result": {
            "success": True,
            "trace": [],
            "skill_outputs": {
                "perception.locate_object": {
                    "object_pose": [0.3, 0.1, 0.7],
                    "confidence": 0.9,
                }
            },
        },
    }


async def _call(server: Any, name: str, **kwargs: Any) -> dict[str, Any]:
    return await server.mcp._tool_manager.call_tool(name, kwargs)


@pytest.mark.asyncio
async def test_grasp_denied_after_ttl_expiry(mcp_server, fake_transport) -> None:
    mcp_server.perception_state.ttl_seconds = 0.0
    fake_transport.script("POST", "/api/intent", _locate_response())
    locate = await _call(mcp_server, "aeros_perception_locate", object_class="red_cup")
    object_id = locate["data"]["object_id"]

    time.sleep(0.01)  # wait past TTL
    grasp = await _call(mcp_server, "aeros_manipulation_grasp", object_id=object_id)

    assert grasp["status"] == "governance_denied"
    assert "stale" in grasp["explanation"].lower()
    assert grasp["alternative_hints"] == ["re-run aeros_perception_locate"]
    # Bridge never hit on the stale dispatch.
    assert len([c for c in fake_transport.calls if c["method"] == "POST"]) == 1


@pytest.mark.asyncio
async def test_grasp_denied_after_scene_reset(mcp_server, fake_transport) -> None:
    fake_transport.script("POST", "/api/intent", _locate_response())
    locate = await _call(mcp_server, "aeros_perception_locate", object_class="red_cup")
    object_id = locate["data"]["object_id"]

    mcp_server.perception_state.scene_reset()
    grasp = await _call(mcp_server, "aeros_manipulation_grasp", object_id=object_id)
    assert grasp["status"] == "governance_denied"
    assert grasp["alternative_hints"] == ["re-run aeros_perception_locate"]


@pytest.mark.asyncio
async def test_relocate_after_stale_succeeds(mcp_server, fake_transport) -> None:
    """The hint in alternative_hints actually unblocks the LLM client."""
    fake_transport.script("POST", "/api/intent", _locate_response())
    fake_transport.script("POST", "/api/intent", _locate_response())
    fake_transport.script(
        "POST",
        "/api/intent",
        {
            "execution_id": "exec-grasp",
            "intent": {},
            "decision": {"final_verdict": "execute", "verdict_reason": "admitted"},
            "execution_result": {
                "success": True,
                "trace": [],
                "skill_outputs": {"manipulation.grasp": {"success": True, "grasp_force_n": 7.0}},
            },
        },
    )

    first = await _call(mcp_server, "aeros_perception_locate", object_class="red_cup")
    mcp_server.perception_state.scene_reset()
    # Old handle is dead — verify.
    bad = await _call(mcp_server, "aeros_manipulation_grasp", object_id=first["data"]["object_id"])
    assert bad["status"] == "governance_denied"

    # Follow the hint: re-locate, then grasp the fresh handle.
    fresh = await _call(mcp_server, "aeros_perception_locate", object_class="red_cup")
    good = await _call(mcp_server, "aeros_manipulation_grasp", object_id=fresh["data"]["object_id"])
    assert good["status"] == "executed"
    assert good["data"]["success"] is True

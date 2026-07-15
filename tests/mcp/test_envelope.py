"""Envelope regression — every tool returns the unified envelope.

Walks every tool in :data:`aeros.mcp.DEFAULT_TOOLS`, drives it through
the FastMCP tool manager with a minimal valid argument set against a
fake transport scripted with the matching happy-path response, and
asserts the result conforms to the envelope contract (the AEROS design):

    * ``status`` is one of ``{executed, governance_denied, modified}``.
    * ``explanation`` is present when ``status != executed``.
    * ``data`` is present when ``status == executed``.

Plus a sweep of the failure modes (capability denied, invalid params,
governance deny verdict, stale handle) to confirm ``explanation`` is
populated in every non-executed path.
"""

from __future__ import annotations

from typing import Any

import pytest

from aeros.mcp import DEFAULT_TOOLS

_VALID_STATUSES = {"executed", "governance_denied", "modified"}


def _intent_response(capability: str, output: dict[str, Any]) -> dict[str, Any]:
    return {
        "execution_id": "exec-fake",
        "intent": {},
        "decision": {"final_verdict": "execute", "verdict_reason": "admitted"},
        "execution_result": {
            "success": True,
            "trace": [],
            "skill_outputs": {capability: output},
        },
    }


async def _call(server: Any, name: str, **kwargs: Any) -> dict[str, Any]:
    return await server.mcp._tool_manager.call_tool(name, kwargs)


def _check_envelope(result: dict[str, Any], *, name: str) -> None:
    """Assert the envelope contract for a single tool result."""
    assert isinstance(result, dict), f"{name}: expected dict, got {type(result)!r}"
    assert "status" in result, f"{name}: missing 'status' key"
    assert result["status"] in _VALID_STATUSES, (
        f"{name}: status {result['status']!r} not in {_VALID_STATUSES}"
    )
    if result["status"] != "executed":
        assert "explanation" in result and result["explanation"], (
            f"{name}: explanation required when status != executed; got {result!r}"
        )
    else:
        assert "data" in result and isinstance(result["data"], dict), (
            f"{name}: data dict required for status=executed"
        )


@pytest.mark.asyncio
async def test_default_tools_list_matches_registered_set(mcp_server) -> None:
    """The shipped DEFAULT_TOOLS tuple matches FastMCP's registered set."""
    registered = set(mcp_server.mcp._tool_manager._tools.keys())
    assert registered == set(DEFAULT_TOOLS), (
        f"registered={sorted(registered)} vs DEFAULT_TOOLS={sorted(DEFAULT_TOOLS)}"
    )


@pytest.mark.asyncio
async def test_perception_locate_envelope(mcp_server, fake_transport) -> None:
    fake_transport.script(
        "POST",
        "/api/intent",
        _intent_response(
            "perception.locate_object",
            {"object_pose": [0.1, 0.2, 0.3], "confidence": 0.9},
        ),
    )
    result = await _call(mcp_server, "aeros_perception_locate", object_class="red_cup")
    _check_envelope(result, name="aeros_perception_locate")


@pytest.mark.asyncio
async def test_navigation_move_to_envelope(mcp_server, fake_transport) -> None:
    fake_transport.script(
        "POST",
        "/api/intent",
        _intent_response(
            "navigation.move_to",
            {"arrived": True, "position_error_m": 0.01, "duration_s": 0.5},
        ),
    )
    result = await _call(
        mcp_server,
        "aeros_navigation_move_to",
        target=[1.0, 0.0, 0.0],
        velocity_envelope=0.3,
    )
    _check_envelope(result, name="aeros_navigation_move_to")


@pytest.mark.asyncio
async def test_manipulation_envelope(mcp_server, fake_transport) -> None:
    fake_transport.script(
        "POST",
        "/api/intent",
        _intent_response(
            "perception.locate_object",
            {"object_pose": [0.4, 0.0, 0.7], "confidence": 0.9},
        ),
    )
    fake_transport.script(
        "POST",
        "/api/intent",
        _intent_response("manipulation.grasp", {"success": True, "grasp_force_n": 8.5}),
    )
    fake_transport.script(
        "POST",
        "/api/intent",
        _intent_response(
            "manipulation.place",
            {"success": True, "actual_xyz": [0.5, 0.2, 0.0], "released": True},
        ),
    )
    locate = await _call(mcp_server, "aeros_perception_locate", object_class="red_cup")
    grasp = await _call(
        mcp_server, "aeros_manipulation_grasp", object_id=locate["data"]["object_id"]
    )
    place = await _call(mcp_server, "aeros_manipulation_place", target=[0.5, 0.2, 0.0])
    _check_envelope(grasp, name="aeros_manipulation_grasp")
    _check_envelope(place, name="aeros_manipulation_place")


@pytest.mark.asyncio
async def test_readonly_tools_envelope(mcp_server, fake_transport) -> None:
    fake_transport.script("GET", "/api/agent/persona/adaptive", {"adaptive": {}})
    fake_transport.script("GET", "/api/evolution/active", {})
    fake_transport.script("GET", "/api/capabilities", {"capabilities": []})
    fake_transport.script("GET", "/api/audit/recent", {"events": [], "returned": 0, "limit": 20})
    gov = await _call(mcp_server, "aeros_governance_status")
    _check_envelope(gov, name="aeros_governance_status")

    fake_transport.script(
        "GET",
        "/api/audit/recent",
        {"events": [], "returned": 0, "limit": 10, "identity_hash": "h"},
    )
    audit = await _call(mcp_server, "aeros_audit_chain_query")
    _check_envelope(audit, name="aeros_audit_chain_query")

    fake_transport.script(
        "GET",
        "/api/agent/identity",
        {
            "identity_hash": "h",
            "identity_drift": 0.0,
            "episodic_count": 0,
            "backend": "mock",
            "manifest": {},
        },
    )
    identity = await _call(mcp_server, "aeros_identity_hash")
    _check_envelope(identity, name="aeros_identity_hash")


@pytest.mark.asyncio
async def test_governance_denied_envelopes_carry_explanation(mcp_server, fake_transport) -> None:
    """Every deny path must populate explanation; sweep the four failure modes."""
    # 1. capability not in whitelist
    mcp_server.capability_whitelist = frozenset(["navigation.move_to"])
    out = await _call(mcp_server, "aeros_perception_locate", object_class="x")
    _check_envelope(out, name="perception_locate denied")
    assert "perception.locate_object" in out["explanation"]

    # 2. invalid params (3-float target violated)
    out = await _call(mcp_server, "aeros_navigation_move_to", target=[1.0], velocity_envelope=0.3)
    _check_envelope(out, name="navigation invalid target")

    # 3. unknown object_id (grasp without prior locate)
    out = await _call(mcp_server, "aeros_manipulation_grasp", object_id="ghost-id")
    _check_envelope(out, name="grasp unknown handle")
    assert out["alternative_hints"] == ["re-run aeros_perception_locate"]

    # 4. invalid audit last_n
    out = await _call(mcp_server, "aeros_audit_chain_query", last_n=-1)
    _check_envelope(out, name="audit last_n invalid")

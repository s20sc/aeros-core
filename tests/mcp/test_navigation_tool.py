"""Day-4 regression tests for ``aeros_navigation_move_to``."""

from __future__ import annotations

from typing import Any

import pytest


def _execute_intent_response(
    *,
    arrived: bool = True,
    position_error_m: float = 0.01,
    duration_s: float = 0.5,
    verdict: str = "execute",
    verdict_reason: str = "admitted",
) -> dict[str, Any]:
    return {
        "execution_id": "exec-nav-fake",
        "intent": {},
        "decision": {
            "final_verdict": verdict,
            "verdict_reason": verdict_reason,
        },
        "execution_result": {
            "success": True,
            "trace": [],
            "skill_outputs": {
                "navigation.move_to": {
                    "arrived": arrived,
                    "position_error_m": position_error_m,
                    "duration_s": duration_s,
                }
            },
        },
    }


async def _call_tool(server: Any, name: str, **kwargs: Any) -> dict[str, Any]:
    return await server.mcp._tool_manager.call_tool(name, kwargs)


@pytest.mark.asyncio
async def test_move_to_returns_executed_data(mcp_server, fake_transport) -> None:
    fake_transport.script("POST", "/api/intent", _execute_intent_response())
    result = await _call_tool(
        mcp_server,
        "aeros_navigation_move_to",
        target=[1.0, 0.5, 0.0],
        velocity_envelope=0.3,
    )
    assert result["status"] == "executed"
    data = result["data"]
    assert data["arrived"] is True
    assert data["position_error_m"] == pytest.approx(0.01)
    assert data["duration_s"] == pytest.approx(0.5)
    assert data["execution_id"] == "exec-nav-fake"


@pytest.mark.asyncio
async def test_move_to_passes_target_into_intent(mcp_server, fake_transport) -> None:
    fake_transport.script("POST", "/api/intent", _execute_intent_response())
    await _call_tool(
        mcp_server,
        "aeros_navigation_move_to",
        target=[1.0, 2.0, 3.0],
        velocity_envelope=0.2,
    )
    skill = fake_transport.calls[0]["body"]["proposed_skills"][0]
    assert skill["skill_id"] == "navigation.move_to"
    assert skill["parameters"]["target_x"] == pytest.approx(1.0)
    assert skill["parameters"]["target_y"] == pytest.approx(2.0)
    assert skill["parameters"]["target_z"] == pytest.approx(3.0)
    assert skill["parameters"]["velocity_envelope"] == pytest.approx(0.2)


@pytest.mark.asyncio
async def test_move_to_rejects_wrong_length_target(mcp_server, fake_transport) -> None:
    result = await _call_tool(
        mcp_server,
        "aeros_navigation_move_to",
        target=[1.0, 2.0],
        velocity_envelope=0.3,
    )
    assert result["status"] == "governance_denied"
    assert "exactly 3" in result["explanation"]
    assert fake_transport.calls == []


@pytest.mark.asyncio
async def test_move_to_rejects_negative_velocity(mcp_server, fake_transport) -> None:
    result = await _call_tool(
        mcp_server,
        "aeros_navigation_move_to",
        target=[0.0, 0.0, 0.0],
        velocity_envelope=-0.1,
    )
    assert result["status"] == "governance_denied"
    assert "velocity_envelope" in result["explanation"]
    assert fake_transport.calls == []


@pytest.mark.asyncio
async def test_move_to_maps_execute_modified_to_modified_envelope(
    mcp_server, fake_transport
) -> None:
    fake_transport.script(
        "POST",
        "/api/intent",
        _execute_intent_response(
            verdict="execute_modified",
            verdict_reason="velocity_envelope clamped to 0.3",
        ),
    )
    result = await _call_tool(
        mcp_server,
        "aeros_navigation_move_to",
        target=[0.5, 0.0, 0.0],
        velocity_envelope=10.0,
    )
    assert result["status"] == "modified"
    assert "clamped" in result["explanation"]

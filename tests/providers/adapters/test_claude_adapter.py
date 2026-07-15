"""Unit tests for ClaudeLLMAdapter."""

from __future__ import annotations

import asyncio

import pytest

from aeros.providers.adapters.claude_llm import ClaudeLLMAdapter
from aeros.providers.types import AEROSDecision, StructuredIntent

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

VALID_TOOL_USE_BLOCK = {
    "type": "tool_use",
    "id": "toolu_abc123",
    "name": "submit_robot_intent",
    "input": {
        "goal": "pick up the cup",
        "skills": [
            {
                "skill_id": "pick",
                "ecm_id": "pick_place_v1",
                "parameters": {"target": "cup"},
            }
        ],
    },
}

MULTI_SKILL_BLOCK = {
    "type": "tool_use",
    "id": "toolu_multi",
    "name": "submit_robot_intent",
    "input": {
        "goal": "navigate and pick",
        "skills": [
            {"skill_id": "navigate", "ecm_id": "nav_v1"},
            {"skill_id": "pick", "ecm_id": "pick_place_v1", "parameters": {"force": 5}},
        ],
    },
}


def _make_adapter() -> ClaudeLLMAdapter:
    return ClaudeLLMAdapter()


def _make_decision(intent_id: str) -> AEROSDecision:
    return AEROSDecision(
        intent_id=intent_id,
        verdict="allow",
        allowed_skills=["pick"],
    )


# ---------------------------------------------------------------------------
# Tests: provider metadata
# ---------------------------------------------------------------------------


def test_provider_id() -> None:
    """provider_id must be 'claude-llm'."""
    assert ClaudeLLMAdapter.provider_id == "claude-llm"


def test_provider_version() -> None:
    """provider_version must be '1.0.0'."""
    assert ClaudeLLMAdapter.provider_version == "1.0.0"


# ---------------------------------------------------------------------------
# Tests: from_claude_tool_use
# ---------------------------------------------------------------------------


def test_from_claude_tool_use_returns_structured_intent() -> None:
    """A valid tool_use block must produce a StructuredIntent."""
    adapter = _make_adapter()
    intent = adapter.from_claude_tool_use(VALID_TOOL_USE_BLOCK)
    assert isinstance(intent, StructuredIntent)


def test_from_claude_tool_use_goal() -> None:
    """Goal fields must reflect the input 'goal' string."""
    adapter = _make_adapter()
    intent = adapter.from_claude_tool_use(VALID_TOOL_USE_BLOCK)
    assert intent.goal.description == "pick up the cup"
    assert intent.goal.natural_language == "pick up the cup"


def test_from_claude_tool_use_skills() -> None:
    """Skills list must be correctly parsed with skill_id and ecm_id."""
    adapter = _make_adapter()
    intent = adapter.from_claude_tool_use(MULTI_SKILL_BLOCK)
    assert len(intent.proposed_skills) == 2
    assert intent.proposed_skills[0].skill_id == "navigate"
    assert intent.proposed_skills[1].ecm_id == "pick_place_v1"


def test_from_claude_tool_use_parameters() -> None:
    """Primitive parameters must be transferred to ProposedSkill.parameters."""
    adapter = _make_adapter()
    intent = adapter.from_claude_tool_use(VALID_TOOL_USE_BLOCK)
    assert intent.proposed_skills[0].parameters["target"] == "cup"


def test_from_claude_tool_use_session_id_in_context() -> None:
    """When session_id is provided, it must appear in IntentContext."""
    adapter = _make_adapter()
    intent = adapter.from_claude_tool_use(VALID_TOOL_USE_BLOCK, session_id="session-xyz")
    assert intent.context.session_id == "session-xyz"


def test_from_claude_tool_use_planner_id() -> None:
    """planner_id on StructuredIntent must match the adapter provider_id."""
    adapter = _make_adapter()
    intent = adapter.from_claude_tool_use(VALID_TOOL_USE_BLOCK)
    assert intent.planner_id == "claude-llm"


def test_from_claude_tool_use_wrong_type_raises() -> None:
    """Wrong block type must raise ValueError."""
    adapter = _make_adapter()
    bad_block = dict(VALID_TOOL_USE_BLOCK)
    bad_block["type"] = "text"
    with pytest.raises(ValueError, match="tool_use"):
        adapter.from_claude_tool_use(bad_block)


def test_from_claude_tool_use_wrong_name_raises() -> None:
    """Wrong tool name must raise ValueError."""
    adapter = _make_adapter()
    bad_block = dict(VALID_TOOL_USE_BLOCK)
    bad_block["name"] = "other_tool"
    with pytest.raises(ValueError, match="submit_robot_intent"):
        adapter.from_claude_tool_use(bad_block)


def test_from_claude_tool_use_missing_goal_raises() -> None:
    """Missing 'goal' in input must raise ValueError."""
    adapter = _make_adapter()
    bad_block = {
        "type": "tool_use",
        "name": "submit_robot_intent",
        "input": {"skills": [{"skill_id": "pick", "ecm_id": "x"}]},
    }
    with pytest.raises(ValueError, match="goal"):
        adapter.from_claude_tool_use(bad_block)


def test_from_claude_tool_use_empty_skills_raises() -> None:
    """Empty skills list must raise ValueError."""
    adapter = _make_adapter()
    bad_block = {
        "type": "tool_use",
        "name": "submit_robot_intent",
        "input": {"goal": "do it", "skills": []},
    }
    with pytest.raises(ValueError, match="skill"):
        adapter.from_claude_tool_use(bad_block)


# ---------------------------------------------------------------------------
# Tests: get_aeros_tool_definition
# ---------------------------------------------------------------------------


def test_get_aeros_tool_definition_structure() -> None:
    """Tool definition must include name, description, and input_schema."""
    tool_def = ClaudeLLMAdapter.get_aeros_tool_definition()
    assert tool_def["name"] == "submit_robot_intent"
    assert "description" in tool_def
    schema = tool_def["input_schema"]
    assert schema["type"] == "object"
    assert "goal" in schema["properties"]
    assert "skills" in schema["properties"]
    assert "goal" in schema["required"]
    assert "skills" in schema["required"]


def test_get_aeros_tool_definition_skills_schema() -> None:
    """Skills items schema must require skill_id and ecm_id."""
    tool_def = ClaudeLLMAdapter.get_aeros_tool_definition()
    items = tool_def["input_schema"]["properties"]["skills"]["items"]
    assert "skill_id" in items["required"]
    assert "ecm_id" in items["required"]


# ---------------------------------------------------------------------------
# Tests: async queue behaviour
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_receive_decision_queued() -> None:
    """receive_decision must enqueue the decision for later retrieval."""
    adapter = _make_adapter()
    intent = adapter.from_claude_tool_use(VALID_TOOL_USE_BLOCK)
    decision = _make_decision(intent.intent_id)
    await adapter.receive_decision(decision)
    retrieved = await adapter.wait_for_decision(timeout=1.0)
    assert retrieved.decision_id == decision.decision_id


@pytest.mark.asyncio
async def test_receive_trace_queued() -> None:
    """receive_trace must enqueue the trace without raising."""
    from aeros.providers.types import TraceReport, TraceStep

    adapter = _make_adapter()
    trace = TraceReport(
        intent_id="intent-abc",
        outcome="success",
        steps=[TraceStep(step_index=0, skill_id="pick", outcome="success")],
    )
    await adapter.receive_trace(trace)
    assert adapter._traces.qsize() == 1


@pytest.mark.asyncio
async def test_wait_for_decision_timeout() -> None:
    """wait_for_decision must raise asyncio.TimeoutError when queue is empty."""
    adapter = _make_adapter()
    with pytest.raises(asyncio.TimeoutError):
        await adapter.wait_for_decision(timeout=0.05)

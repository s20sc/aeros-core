"""Unit tests for OpenClawAdapter."""

from __future__ import annotations

import asyncio

import pytest

from aeros.providers.adapters.openclaw import OpenClawAdapter
from aeros.providers.types import AEROSDecision, StructuredIntent, TraceReport

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

SIMPLE_PLAN = {
    "task": "pick up the cup",
    "tool_calls": [
        {"name": "pick", "args": {"target": "cup"}, "ecm": "pick_place_v1"},
    ],
    "metadata": {"risk": "low"},
}

MULTI_TOOL_PLAN = {
    "task": "pick and place the box",
    "tool_calls": [
        {"name": "pick", "args": {"target": "box", "force": 10}, "ecm": "pick_place_v1"},
        {"name": "move", "args": {"x": 1.0, "y": 2.5}, "ecm": "motion_v2"},
        {"name": "place", "args": {}, "ecm": "pick_place_v1"},
    ],
    "metadata": {"risk": "medium"},
}


def _make_adapter() -> OpenClawAdapter:
    return OpenClawAdapter()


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
    """provider_id must be the stable string 'openclaw'."""
    adapter = _make_adapter()
    assert adapter.provider_id == "openclaw"


def test_provider_version() -> None:
    """provider_version must be a non-empty semver string."""
    adapter = _make_adapter()
    assert adapter.provider_version == "1.0.0"


# ---------------------------------------------------------------------------
# Tests: from_openclaw_plan
# ---------------------------------------------------------------------------


def test_from_openclaw_plan_returns_structured_intent() -> None:
    """A valid plan dict must produce a StructuredIntent."""
    adapter = _make_adapter()
    intent = adapter.from_openclaw_plan(SIMPLE_PLAN)
    assert isinstance(intent, StructuredIntent)


def test_from_openclaw_plan_goal_text() -> None:
    """Goal description and natural_language must match plan['task']."""
    adapter = _make_adapter()
    intent = adapter.from_openclaw_plan(SIMPLE_PLAN)
    assert intent.goal.description == "pick up the cup"
    assert intent.goal.natural_language == "pick up the cup"


def test_from_openclaw_plan_skills_mapping() -> None:
    """Each tool_call must produce exactly one ProposedSkill with correct IDs."""
    adapter = _make_adapter()
    intent = adapter.from_openclaw_plan(MULTI_TOOL_PLAN)
    assert len(intent.proposed_skills) == 3
    assert intent.proposed_skills[0].skill_id == "pick"
    assert intent.proposed_skills[0].ecm_id == "pick_place_v1"
    assert intent.proposed_skills[1].skill_id == "move"
    assert intent.proposed_skills[2].skill_id == "place"


def test_from_openclaw_plan_risk_hints_attached() -> None:
    """Risk level from metadata must appear in risk_hints for each skill."""
    adapter = _make_adapter()
    intent = adapter.from_openclaw_plan(SIMPLE_PLAN)
    assert "openclaw_risk:low" in intent.proposed_skills[0].risk_hints


def test_from_openclaw_plan_primitive_params_extracted() -> None:
    """Primitive args (str/int/float) are carried into ProposedSkill.parameters."""
    adapter = _make_adapter()
    intent = adapter.from_openclaw_plan(MULTI_TOOL_PLAN)
    pick_skill = intent.proposed_skills[0]
    assert pick_skill.parameters["target"] == "box"
    assert pick_skill.parameters["force"] == 10


def test_from_openclaw_plan_planner_id() -> None:
    """planner_id on StructuredIntent must equal the adapter's provider_id."""
    adapter = _make_adapter()
    intent = adapter.from_openclaw_plan(SIMPLE_PLAN)
    assert intent.planner_id == "openclaw"


def test_from_openclaw_plan_missing_task_raises() -> None:
    """Missing 'task' field must raise ValueError."""
    adapter = _make_adapter()
    bad_plan = {"tool_calls": [{"name": "pick", "ecm": "x", "args": {}}], "metadata": {}}
    with pytest.raises(ValueError, match="task"):
        adapter.from_openclaw_plan(bad_plan)


def test_from_openclaw_plan_empty_tool_calls_raises() -> None:
    """Empty tool_calls list must raise ValueError."""
    adapter = _make_adapter()
    bad_plan = {"task": "do something", "tool_calls": [], "metadata": {}}
    with pytest.raises(ValueError, match="tool_calls"):
        adapter.from_openclaw_plan(bad_plan)


# ---------------------------------------------------------------------------
# Tests: to_openclaw_result
# ---------------------------------------------------------------------------


def test_to_openclaw_result_format() -> None:
    """to_openclaw_result must return a dict with expected keys."""
    adapter = _make_adapter()
    intent = adapter.from_openclaw_plan(SIMPLE_PLAN)
    decision = _make_decision(intent.intent_id)
    result = adapter.to_openclaw_result(decision)

    assert result["verdict"] == "allow"
    assert result["intent_id"] == intent.intent_id
    assert result["decision_id"] == decision.decision_id
    assert result["allowed_skills"] == ["pick"]
    assert result["denied_skills"] == []
    assert result["next_action"] == "await_completion"


def test_to_openclaw_result_denial_reasons() -> None:
    """Denial reasons must be serialised into the result dict."""
    from aeros.providers.types import DenialReason

    adapter = _make_adapter()
    decision = AEROSDecision(
        intent_id="intent-123",
        verdict="deny",
        denied_skills=["pick"],
        denial_reasons=[
            DenialReason(
                skill_id="pick",
                reason_code="ZONE_VIOLATION",
                human_readable="Restricted zone",
            )
        ],
    )
    result = adapter.to_openclaw_result(decision)
    assert len(result["denial_reasons"]) == 1
    assert result["denial_reasons"][0]["reason_code"] == "ZONE_VIOLATION"


# ---------------------------------------------------------------------------
# Tests: async queue behaviour
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_receive_decision_queued() -> None:
    """receive_decision must enqueue the decision for later retrieval."""
    adapter = _make_adapter()
    decision = _make_decision("test-intent-1")
    await adapter.receive_decision(decision)
    retrieved = await adapter.wait_for_decision(timeout=1.0)
    assert retrieved.decision_id == decision.decision_id


@pytest.mark.asyncio
async def test_wait_for_decision_timeout() -> None:
    """wait_for_decision must raise asyncio.TimeoutError when queue is empty."""
    adapter = _make_adapter()
    with pytest.raises(asyncio.TimeoutError):
        await adapter.wait_for_decision(timeout=0.05)


@pytest.mark.asyncio
async def test_receive_trace_queued() -> None:
    """receive_trace must enqueue the trace without raising."""
    from aeros.providers.types import TraceStep

    adapter = _make_adapter()
    trace = TraceReport(
        intent_id="intent-456",
        outcome="success",
        steps=[TraceStep(step_index=0, skill_id="pick", outcome="success")],
    )
    await adapter.receive_trace(trace)
    # No assertion needed beyond no exception; queue stores it
    assert adapter._traces.qsize() == 1

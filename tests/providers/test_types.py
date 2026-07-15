"""Tests for Pydantic v2 data models in aeros.providers.types."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from aeros.providers.types import (
    AEROSDecision,
    DenialReason,
    GoalSpec,
    IntentContext,
    ProposedSkill,
    ProviderConfig,
    StructuredIntent,
    TraceReport,
    TraceStep,
    TraceSummary,
)


def make_goal() -> GoalSpec:
    return GoalSpec(description="Pick block", natural_language="Pick up the red block")


def make_skill(skill_id: str = "grasp") -> ProposedSkill:
    return ProposedSkill(skill_id=skill_id, ecm_id="arm-ecm-01")


def make_intent(**overrides: object) -> StructuredIntent:
    defaults: dict[str, object] = {
        "planner_id": "test-planner",
        "goal": make_goal(),
        "proposed_skills": [make_skill()],
    }
    defaults.update(overrides)
    return StructuredIntent(**defaults)


# --- GoalSpec ---


def test_goal_spec_defaults():
    g = GoalSpec(description="desc", natural_language="nl")
    assert g.priority == "normal"


def test_goal_spec_priority_enum():
    for p in ("normal", "high", "urgent"):
        g = GoalSpec(description="d", natural_language="n", priority=p)
        assert g.priority == p


def test_goal_spec_invalid_priority():
    with pytest.raises(ValidationError):
        GoalSpec(description="d", natural_language="n", priority="low")  # type: ignore[arg-type]


# --- StructuredIntent ---


def test_structured_intent_auto_ids():
    intent = make_intent()
    assert intent.intent_id
    assert intent.schema_version == "v1"
    assert intent.timestamp


def test_structured_intent_frozen():
    intent = make_intent()
    with pytest.raises(ValidationError):
        intent.planner_id = "other"  # type: ignore[misc]


def test_structured_intent_context_defaults():
    intent = make_intent()
    assert intent.context.session_id  # auto-generated UUID


def test_structured_intent_multiple_skills():
    skills = [make_skill("grasp"), make_skill("move")]
    intent = make_intent(proposed_skills=skills)
    assert len(intent.proposed_skills) == 2


def test_structured_intent_missing_planner_id():
    with pytest.raises(ValidationError):
        StructuredIntent(goal=make_goal(), proposed_skills=[make_skill()])  # type: ignore[call-arg]


# --- AEROSDecision ---


def test_aeros_decision_defaults():
    d = AEROSDecision(intent_id="iid-001", verdict="allow")
    assert d.schema_version == "v1"
    assert d.decision_id
    assert d.next_action == "await_completion"
    assert d.allowed_skills == []
    assert d.denial_reasons == []


def test_aeros_decision_all_verdicts():
    for v in ("allow", "deny", "review", "partial_allow"):
        d = AEROSDecision(intent_id="x", verdict=v)
        assert d.verdict == v


def test_aeros_decision_invalid_verdict():
    with pytest.raises(ValidationError):
        AEROSDecision(intent_id="x", verdict="maybe")  # type: ignore[arg-type]


def test_aeros_decision_frozen():
    d = AEROSDecision(intent_id="x", verdict="deny")
    with pytest.raises(ValidationError):
        d.verdict = "allow"  # type: ignore[misc]


def test_aeros_decision_denial_reasons():
    dr = DenialReason(skill_id="grasp", reason_code="E001", human_readable="Too risky")
    d = AEROSDecision(intent_id="x", verdict="deny", denial_reasons=[dr])
    assert d.denial_reasons[0].skill_id == "grasp"


# --- TraceReport ---


def test_trace_report_basic():
    step = TraceStep(step_index=0, skill_id="grasp", outcome="success")
    tr = TraceReport(intent_id="iid", outcome="success", steps=[step])
    assert tr.schema_version == "v1"
    assert tr.trace_id
    assert len(tr.steps) == 1


def test_trace_step_frozen():
    step = TraceStep(step_index=0, skill_id="move", outcome="failure")
    with pytest.raises(ValidationError):
        step.outcome = "success"  # type: ignore[misc]


# --- ProviderConfig ---


def test_provider_config_defaults():
    cfg = ProviderConfig(provider_id="p1")
    assert cfg.aeros_endpoint == "http://localhost:8000"
    assert cfg.protocol == "rest"
    assert cfg.timeout_seconds == 30.0
    assert cfg.auth_token is None


def test_trace_summary_defaults():
    ts = TraceSummary()
    assert ts.steps_completed == 0
    assert ts.audit_ref is None


def test_intent_context_constraints():
    ctx = IntentContext(constraints=["no-lift", "safe-mode"])
    assert len(ctx.constraints) == 2


def test_proposed_skill_parameters():
    skill = ProposedSkill(
        skill_id="move",
        ecm_id="drive-ecm",
        parameters={"speed": 1.5, "safe": True},
    )
    assert skill.parameters["speed"] == 1.5

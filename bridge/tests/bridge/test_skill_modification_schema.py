"""Schema-level tests for SkillModification + the execute_modified verdict."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from bridge.schemas import (
    AdmissionResult,
    AEROSDecision,
    SkillModification,
)


def test_skill_modification_minimal_fields() -> None:
    """All five required fields must be set; extras are forbidden."""
    mod = SkillModification(
        skill_id="manipulation.grasp",
        field="parameters.max_force_n",
        original=40.0,
        clamped=25.0,
        environment="human_shared",
        reason="env human_shared scaled max_force from 40N to 25N",
    )
    assert mod.original == 40.0
    assert mod.clamped < mod.original


def test_skill_modification_rejects_extra_field() -> None:
    """ConfigDict(extra='forbid') keeps the schema tight for audit."""
    with pytest.raises(ValidationError):
        SkillModification.model_validate(
            {
                "skill_id": "manipulation.grasp",
                "field": "parameters.max_force_n",
                "original": 40.0,
                "clamped": 25.0,
                "environment": "human_shared",
                "reason": "irrelevant",
                "secret": "leaked",
            },
        )


def test_aeros_decision_supports_execute_modified() -> None:
    """The new execute_modified verdict round-trips through Pydantic."""
    decision = AEROSDecision(
        intent_goal="pick up cup",
        admission=AdmissionResult(admitted=True, reason="ok"),
        policy_decisions=[],
        contract_results=[],
        final_verdict="execute_modified",
        verdict_reason="env scaling clamped max_force_n",
        modifications=[
            SkillModification(
                skill_id="manipulation.grasp",
                field="parameters.max_force_n",
                original=40.0,
                clamped=25.0,
                environment="human_shared",
                reason="scaled from 40 to 25",
            ),
        ],
    )
    assert decision.final_verdict == "execute_modified"
    assert len(decision.modifications) == 1


def test_aeros_decision_modifications_default_empty() -> None:
    """Existing decisions that don't pass modifications still validate."""
    decision = AEROSDecision(
        intent_goal="pick up cup",
        admission=AdmissionResult(admitted=True, reason="ok"),
        policy_decisions=[],
        contract_results=[],
        final_verdict="execute",
        verdict_reason="all gates passed",
    )
    assert decision.modifications == []


def test_aeros_decision_rejects_unknown_verdict() -> None:
    """Verdict literal still rejects typos / new values not yet declared."""
    with pytest.raises(ValidationError):
        AEROSDecision.model_validate(
            {
                "intent_goal": "x",
                "admission": {"admitted": True, "reason": "ok"},
                "policy_decisions": [],
                "contract_results": [],
                "final_verdict": "execute_yolo",
                "verdict_reason": "nope",
            },
        )

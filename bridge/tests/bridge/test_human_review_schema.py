"""Schema-level tests for HumanReviewRequest + AuthorityMode."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from bridge.schemas import (
    AdmissionResult,
    AEROSDecision,
    HumanReviewRequest,
)


def test_authority_modes_round_trip() -> None:
    """All five authority modes parse and serialize."""
    modes = [
        "approval_required",
        "approval_on_escalation",
        "interrupt_enabled",
        "takeover_enabled",
        "review_only",
    ]
    for mode in modes:
        req = HumanReviewRequest(
            authority_mode=mode,  # type: ignore[arg-type]
            environment="human_shared",
            triggered_by="env_policy",
            reason=f"test {mode}",
        )
        assert req.authority_mode == mode
        assert req.allowed_actions == ["approve", "abort", "retry"]


def test_unknown_authority_mode_rejected() -> None:
    """The Literal type rejects modes outside the documented five."""
    with pytest.raises(ValidationError):
        HumanReviewRequest.model_validate(
            {
                "authority_mode": "yolo",
                "environment": "human_shared",
                "triggered_by": "env_policy",
                "reason": "nope",
            },
        )


def test_unknown_trigger_rejected() -> None:
    """triggered_by is a closed set so audit log can't drift."""
    with pytest.raises(ValidationError):
        HumanReviewRequest.model_validate(
            {
                "authority_mode": "approval_required",
                "environment": "human_shared",
                "triggered_by": "vibes",
                "reason": "nope",
            },
        )


def test_decision_carries_human_review() -> None:
    """A require_human_review decision can attach the structured request."""
    decision = AEROSDecision(
        intent_goal="pick up cup",
        admission=AdmissionResult(admitted=True, reason="ok"),
        policy_decisions=[],
        contract_results=[],
        final_verdict="require_human_review",
        verdict_reason="env human_shared requires approval for medium-risk skill",
        human_review=HumanReviewRequest(
            authority_mode="approval_required",
            environment="human_shared",
            triggered_by="env_policy",
            reason="env human_shared sets approval_required=True",
        ),
    )
    assert decision.human_review is not None
    assert decision.human_review.authority_mode == "approval_required"


def test_decision_human_review_default_none() -> None:
    """Existing decisions without an explicit review request still validate."""
    decision = AEROSDecision(
        intent_goal="pick up cup",
        admission=AdmissionResult(admitted=True, reason="ok"),
        policy_decisions=[],
        contract_results=[],
        final_verdict="execute",
        verdict_reason="all gates passed",
    )
    assert decision.human_review is None


def test_allowed_actions_defaults() -> None:
    """The default action list is approve / abort / retry; can be narrowed per mode."""
    review_only = HumanReviewRequest(
        authority_mode="review_only",
        environment="test_audit",
        triggered_by="env_policy",
        reason="post-hoc review only",
        allowed_actions=["approve"],
    )
    assert review_only.allowed_actions == ["approve"]

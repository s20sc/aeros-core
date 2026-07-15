"""Tests for HumanOverrideInterface (authority resolution)."""

from __future__ import annotations

import pytest

from aeros.providers.contract import ContractAssertion, PermAssertion
from aeros.providers.types import GoalSpec, IntentContext, ProposedSkill, StructuredIntent
from bridge.app.aeros.env_policy import EnvPolicy
from bridge.app.aeros.human_override import HumanOverrideInterface
from bridge.schemas import PolicyDecision


def _env(
    name: str,
    *,
    approval_required: bool = False,
) -> EnvPolicy:
    return EnvPolicy(
        name=name,
        description="test",
        max_speed_mult=1.0,
        max_force_mult=1.0,
        approval_required=approval_required,
        max_retries=3,
        watcher_sensitivity=0.5,
        forbidden_zones=(),
    )


def _intent(skills: list[ProposedSkill]) -> StructuredIntent:
    return StructuredIntent(
        planner_id="test",
        goal=GoalSpec(description="g", natural_language="g"),
        proposed_skills=skills,
        context=IntentContext(),
    )


def _skill(risk: str | None = None) -> ProposedSkill:
    contract = (
        ContractAssertion(perm=PermAssertion(risk_level=risk))  # type: ignore[arg-type]
        if risk is not None
        else None
    )
    return ProposedSkill(
        skill_id="manipulation.grasp",
        ecm_id="manip.grasp_basic",
        contract=contract,
    )


@pytest.fixture()
def override() -> HumanOverrideInterface:
    return HumanOverrideInterface()


# -------------------- rule 1: critical-risk skill -------------------- #


def test_critical_risk_triggers_approval_required(
    override: HumanOverrideInterface,
) -> None:
    """A critical-risk skill always escalates regardless of env or policy rules."""
    review = override.evaluate(
        intent=_intent([_skill("critical")]),
        env=_env("sim_relaxed"),
        policy_decisions=[],
    )
    assert review is not None
    assert review.authority_mode == "approval_required"
    assert review.triggered_by == "high_risk_skill"


# -------------------- rule 2: env approval_required + medium+ risk -------------------- #


def test_human_shared_with_medium_skill_requires_approval(
    override: HumanOverrideInterface,
) -> None:
    """env human_shared (approval_required=True) + medium-risk skill -> approval_required."""
    review = override.evaluate(
        intent=_intent([_skill("medium")]),
        env=_env("human_shared", approval_required=True),
        policy_decisions=[],
    )
    assert review is not None
    assert review.authority_mode == "approval_required"
    assert review.triggered_by == "env_policy"


def test_human_shared_with_low_skill_does_not_require_approval(
    override: HumanOverrideInterface,
) -> None:
    """approval_required env still allows low-risk skills through without review."""
    review = override.evaluate(
        intent=_intent([_skill("low")]),
        env=_env("human_shared", approval_required=True),
        policy_decisions=[],
    )
    assert review is None


# -------------------- rule 3: policy rule require_review -------------------- #


def test_policy_rule_review_triggers_approval_on_escalation(
    override: HumanOverrideInterface,
) -> None:
    """A require_review policy decision escalates without elevating to required."""
    review = override.evaluate(
        intent=_intent([_skill("low")]),
        env=_env("sim_relaxed"),
        policy_decisions=[
            PolicyDecision(
                action="require_review",
                rule_name="restrict_payload",
                reason="payload above limit",
            ),
        ],
    )
    assert review is not None
    assert review.authority_mode == "approval_on_escalation"
    assert review.triggered_by == "policy_rule"
    assert "restrict_payload" in review.reason


# -------------------- rule 4: test_audit post-hoc review -------------------- #


def test_test_audit_with_medium_skill_triggers_review_only(
    override: HumanOverrideInterface,
) -> None:
    """test_audit env logs medium+ risk skills for post-hoc review only."""
    review = override.evaluate(
        intent=_intent([_skill("medium")]),
        env=_env("test_audit"),  # approval_required=False
        policy_decisions=[],
    )
    assert review is not None
    assert review.authority_mode == "review_only"
    assert review.allowed_actions == ["approve"]


# -------------------- rule 5: clean path -------------------- #


def test_low_risk_in_relaxed_env_no_review(override: HumanOverrideInterface) -> None:
    """Low-risk skill, no env approval flag, no policy review -> None."""
    review = override.evaluate(
        intent=_intent([_skill("low")]),
        env=_env("sim_relaxed"),
        policy_decisions=[],
    )
    assert review is None


# -------------------- priority ordering -------------------- #


def test_critical_overrides_env_and_policy_rules(
    override: HumanOverrideInterface,
) -> None:
    """A critical-risk skill produces approval_required even when policy rule + env also trigger."""
    review = override.evaluate(
        intent=_intent([_skill("critical")]),
        env=_env("human_shared", approval_required=True),
        policy_decisions=[
            PolicyDecision(
                action="require_review",
                rule_name="another_rule",
                reason="x",
            ),
        ],
    )
    assert review is not None
    assert review.authority_mode == "approval_required"
    # Critical-risk wins over env_policy and policy_rule.
    assert review.triggered_by == "high_risk_skill"


def test_env_required_beats_policy_rule(override: HumanOverrideInterface) -> None:
    """env approval_required outranks a softer policy rule require_review."""
    review = override.evaluate(
        intent=_intent([_skill("medium")]),
        env=_env("human_shared", approval_required=True),
        policy_decisions=[
            PolicyDecision(
                action="require_review",
                rule_name="another_rule",
                reason="x",
            ),
        ],
    )
    assert review is not None
    assert review.authority_mode == "approval_required"
    assert review.triggered_by == "env_policy"

"""HumanOverrideInterface — decides whether a verdict needs human review.

The interface inspects the intent's skills, the active env_policy, and the
already-evaluated policy_rule decisions, and produces a structured
HumanReviewRequest when the run must hold for an operator. AEROSBridge.process
consults this AFTER admission + policy_rule evaluation but BEFORE final
verdict resolution, so the existing require_review path becomes one specific
trigger of the broader override interface.

Authority-mode resolution (priority order):

  1. Any proposed skill claims `contract.perm.risk_level == 'critical'`
     -> APPROVAL_REQUIRED  (triggered_by='high_risk_skill')
  2. Active env_policy declares `approval_required = True` AND at least one
     skill is medium or high risk
     -> APPROVAL_REQUIRED  (triggered_by='env_policy')
  3. At least one policy_rule decision is `require_review`
     -> APPROVAL_ON_ESCALATION  (triggered_by='policy_rule')
  4. test_audit environment with any non-low-risk skill
     -> REVIEW_ONLY  (triggered_by='env_policy', post-hoc review)
  5. Otherwise -> None  (no human review needed)

The first matching rule wins; subsequent triggers do not override (matches
the "most-restrictive" semantics for authority resolution).
"""

from __future__ import annotations

import logging
from typing import Literal

from aeros.providers.types import ProposedSkill, StructuredIntent

from bridge.app.aeros.env_policy import EnvPolicy
from bridge.schemas.aeros_decision import (
    AuthorityMode,
    HumanReviewRequest,
    PolicyDecision,
)

logger = logging.getLogger(__name__)

_RISK_RANK = {"low": 0, "medium": 1, "high": 2, "critical": 3}


def _skill_risk_rank(skill: ProposedSkill) -> int:
    """Rank a skill's claimed risk level; missing/unknown values rank as low."""
    if skill.contract and skill.contract.perm and skill.contract.perm.risk_level:
        return _RISK_RANK.get(skill.contract.perm.risk_level, 0)
    return 0


def _max_risk_rank(intent: StructuredIntent) -> int:
    """Highest risk rank across all proposed skills (0 = low ... 3 = critical)."""
    if not intent.proposed_skills:
        return 0
    return max(_skill_risk_rank(s) for s in intent.proposed_skills)


def _has_review_rule(decisions: list[PolicyDecision]) -> bool:
    return any(d.action == "require_review" for d in decisions)


def _build(
    *,
    authority_mode: AuthorityMode,
    env: EnvPolicy,
    triggered_by: Literal[
        "env_policy", "policy_rule", "high_risk_skill", "explicit_request"
    ],
    reason: str,
    allowed_actions: list[Literal["approve", "abort", "retry"]] | None = None,
) -> HumanReviewRequest:
    """Construct a HumanReviewRequest with sensible defaults."""
    return HumanReviewRequest(
        authority_mode=authority_mode,
        environment=env.name,
        triggered_by=triggered_by,
        reason=reason,
        allowed_actions=allowed_actions
        if allowed_actions is not None
        else ["approve", "abort", "retry"],
    )


class HumanOverrideInterface:
    """Stateless decider; threads through bridge.process for each intent."""

    def evaluate(
        self,
        intent: StructuredIntent,
        env: EnvPolicy,
        policy_decisions: list[PolicyDecision],
    ) -> HumanReviewRequest | None:
        """Return a HumanReviewRequest iff the verdict must hold for human review."""
        max_rank = _max_risk_rank(intent)

        # Rule 1: critical-risk skill always requires approval, regardless of env.
        if max_rank >= _RISK_RANK["critical"]:
            return _build(
                authority_mode="approval_required",
                env=env,
                triggered_by="high_risk_skill",
                reason="At least one proposed skill claims critical risk level",
            )

        # Rule 2: env_policy demands approval and at least one skill is medium+ risk.
        if env.approval_required and max_rank >= _RISK_RANK["medium"]:
            return _build(
                authority_mode="approval_required",
                env=env,
                triggered_by="env_policy",
                reason=(
                    f"Environment {env.name!r} sets approval_required=True; "
                    f"intent claims at least medium-risk skill (rank={max_rank})"
                ),
            )

        # Rule 3: a policy YAML rule demanded human review.
        if _has_review_rule(policy_decisions):
            triggering_rule = next(
                (d for d in policy_decisions if d.action == "require_review"),
                None,
            )
            rule_name = triggering_rule.rule_name if triggering_rule else "unknown"
            return _build(
                authority_mode="approval_on_escalation",
                env=env,
                triggered_by="policy_rule",
                reason=(
                    f"Policy rule {rule_name!r} requires escalation review for this intent"
                ),
            )

        # Rule 4: test_audit env post-hoc review for non-low-risk skills.
        if env.name == "test_audit" and max_rank >= _RISK_RANK["medium"]:
            return _build(
                authority_mode="review_only",
                env=env,
                triggered_by="env_policy",
                reason=(
                    "Environment 'test_audit' performs post-hoc review for medium+ risk skills"
                ),
                allowed_actions=["approve"],
            )

        # Rule 5: nothing to escalate.
        return None

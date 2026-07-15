"""AEROSBridge — orchestrates the three-gate decision pipeline.

Gate 1: Admission  — does AEROS have the required capabilities?
Gate 2: Policy     — do governance rules permit execution?
Gate 3: Contract   — are requested capabilities contract-compatible?
"""

from __future__ import annotations

import logging
from datetime import UTC, datetime

from bridge.app.aeros.admission import AdmissionEngine
from bridge.app.aeros.contract import ContractChecker
from bridge.app.aeros.human_override import HumanOverrideInterface
from bridge.app.aeros.policy import PolicyEngine
from bridge.schemas.aeros_decision import (
    AEROSDecision,
    ContractCheckResult,
    ExecutionTraceEvent,
    HumanReviewRequest,
)
from bridge.schemas.structured_intent import StructuredIntent

# Authority modes that BLOCK execution and require an explicit human approval
# before the intent can run. The other two authority modes are runtime
# concerns, not gate concerns: review_only attaches the request but does not
# block; takeover_enabled / interrupt_enabled act during execution and live
# on the watcher path, not the bridge gate.
_BLOCKING_AUTHORITY_MODES = frozenset(
    ("approval_required", "approval_on_escalation"),
)

logger = logging.getLogger(__name__)


def _now() -> str:
    """Return current UTC time as ISO-8601 string."""
    return datetime.now(UTC).isoformat()


def _trace(
    stage: str,
    event_type: str,
    message: str,
    metadata: dict[str, str] | None = None,
) -> ExecutionTraceEvent:
    """Build an immutable trace event."""
    return ExecutionTraceEvent(
        timestamp=_now(),
        stage=stage,  # type: ignore[arg-type]
        event_type=event_type,  # type: ignore[arg-type]
        message=message,
        metadata=metadata or {},
    )


class AEROSBridge:
    """Three-gate decision pipeline for evaluating a StructuredIntent.

    Evaluates each gate in sequence; the first gate to deny short-circuits
    the remaining checks and returns immediately.
    """

    def __init__(
        self,
        admission: AdmissionEngine,
        policy: PolicyEngine,
        contract: ContractChecker,
        human_override: HumanOverrideInterface | None = None,
    ) -> None:
        self._admission = admission
        self._policy = policy
        self._contract = contract
        self._human_override = human_override or HumanOverrideInterface()

    @staticmethod
    def _intent_goal_str(intent: StructuredIntent) -> str:
        """Flatten the structured GoalSpec into a single human-readable string for AEROSDecision."""
        return intent.goal.natural_language or intent.goal.description

    @staticmethod
    def _requested_capabilities(intent: StructuredIntent) -> list[str]:
        """De-duplicated, order-preserving capability strings (skill_id is the capability)."""
        seen: list[str] = []
        for s in intent.proposed_skills:
            if s.skill_id not in seen:
                seen.append(s.skill_id)
        return seen

    async def process(
        self, intent: StructuredIntent
    ) -> tuple[AEROSDecision, StructuredIntent]:
        """Run all gates and return (decision, effective_intent).

        Short-circuits on first denial; otherwise collects all gate results
        and returns the most restrictive verdict. The returned `effective_intent`
        is the (possibly clamped) intent the executor should run against —
        identical to the input unless PolicyGuard MODIFY rewrote a parameter,
        in which case `decision.modifications` is non-empty and
        `decision.final_verdict == 'execute_modified'`.
        """
        trace: list[ExecutionTraceEvent] = []

        # --- Gate 1: Admission ---
        admission_result = await self._admission.check(intent)
        trace.append(
            _trace(
                stage="admission",
                event_type="pass" if admission_result.admitted else "deny",
                message=admission_result.reason,
                metadata={
                    "admitted": str(admission_result.admitted),
                    "missing": ",".join(admission_result.missing_capabilities),
                },
            )
        )

        if not admission_result.admitted:
            logger.info("Gate 1 DENIED intent: %s", admission_result.reason)
            return (
                AEROSDecision(
                    intent_goal=self._intent_goal_str(intent),
                    admission=admission_result,
                    policy_decisions=[],
                    contract_results=[],
                    final_verdict="deny",
                    verdict_reason=admission_result.reason,
                    trace=trace,
                ),
                intent,
            )

        # --- Gate 2: Policy ---
        policy_decisions = await self._policy.evaluate(intent)

        for pd in policy_decisions:
            trace.append(
                _trace(
                    stage="policy",
                    event_type="deny"
                    if pd.action == "deny"
                    else "warn"
                    if pd.action == "require_review"
                    else "pass",
                    message=f"Rule '{pd.rule_name}': {pd.reason}",
                    metadata={"action": pd.action, "rule": pd.rule_name},
                )
            )

        # Emit an explicit pass event when no policy rules matched (clean path)
        if not policy_decisions:
            trace.append(
                _trace(
                    stage="policy",
                    event_type="pass",
                    message="No policy rules matched; policy gate passed",
                )
            )

        # Hard policy denials still short-circuit before anything else; only
        # require_review escalations are handled later by HumanOverrideInterface.
        deny_policies = [p for p in policy_decisions if p.action == "deny"]

        if deny_policies:
            reason = deny_policies[0].reason or deny_policies[0].rule_name
            logger.info("Gate 2 DENIED by policy rule '%s'", deny_policies[0].rule_name)
            return (
                AEROSDecision(
                    intent_goal=self._intent_goal_str(intent),
                    admission=admission_result,
                    policy_decisions=policy_decisions,
                    contract_results=[],
                    final_verdict="deny",
                    verdict_reason=reason,
                    trace=trace,
                ),
                intent,
            )

        # --- Gate 2.5: PolicyGuard MODIFY (clamp env-violating parameters) ---
        effective_intent, modifications = self._policy.apply_clamps(intent)
        for mod in modifications:
            trace.append(
                _trace(
                    stage="policy",
                    event_type="modify",
                    message=mod.reason,
                    metadata={
                        "skill_id": mod.skill_id,
                        "field": mod.field,
                        "original": f"{mod.original:g}",
                        "clamped": f"{mod.clamped:g}",
                        "environment": mod.environment,
                    },
                )
            )
        if modifications:
            logger.info(
                "PolicyGuard MODIFIED %d skill parameter(s) for env=%s",
                len(modifications),
                modifications[0].environment,
            )

        # --- Gate 2.7: HumanOverrideInterface (authority resolution) ---
        # Resolves the active env, then asks the override interface whether the
        # post-clamp intent needs to hold for an operator. Blocking modes
        # short-circuit the verdict; review_only attaches the request and
        # continues so the trace is still post-hoc reviewable.
        active_env = self._policy.env_policies.resolve_for_intent(effective_intent)
        human_review = self._human_override.evaluate(
            intent=effective_intent,
            env=active_env,
            policy_decisions=policy_decisions,
        )
        if human_review is not None:
            trace.append(
                _trace(
                    stage="override",
                    event_type="warn"
                    if human_review.authority_mode in _BLOCKING_AUTHORITY_MODES
                    else "info",
                    message=human_review.reason,
                    metadata={
                        "authority_mode": human_review.authority_mode,
                        "triggered_by": human_review.triggered_by,
                        "environment": human_review.environment,
                    },
                )
            )
        if (
            human_review is not None
            and human_review.authority_mode in _BLOCKING_AUTHORITY_MODES
        ):
            logger.info(
                "HumanOverride BLOCKING (mode=%s, trigger=%s)",
                human_review.authority_mode,
                human_review.triggered_by,
            )
            return (
                AEROSDecision(
                    intent_goal=self._intent_goal_str(intent),
                    admission=admission_result,
                    policy_decisions=policy_decisions,
                    contract_results=[],
                    final_verdict="require_human_review",
                    verdict_reason=human_review.reason,
                    trace=trace,
                    modifications=modifications,
                    human_review=human_review,
                ),
                effective_intent,
            )

        # --- Gate 3: Contract --- (run on the post-clamp effective intent) ---
        # Basic check: capability-name presence (existing).
        contract_results = await self._contract.check(
            self._requested_capabilities(effective_intent)
        )

        # Contract enforcement: per-skill 6-dim contract check.
        # Failures from check_skill are MERGED into the per-capability
        # ContractCheckResult — multiple skills sharing one capability
        # have their failures concatenated. review_signals are collected
        # separately and may escalate the verdict to require_human_review.
        skill_failures: dict[str, list[str]] = {}
        contract_review_signals: list[tuple[str, str]] = []
        for skill in effective_intent.proposed_skills:
            failures = self._contract.check_skill(skill)
            if failures:
                bucket = skill_failures.setdefault(skill.skill_id, [])
                bucket.extend(failures)
            for sig in self._contract.review_signals(skill):
                contract_review_signals.append((skill.skill_id, sig))

        # Merge per-skill 6-dim failures into per-capability results.
        merged: list[ContractCheckResult] = []
        for cr in contract_results:
            extra = skill_failures.get(cr.capability)
            if extra and cr.compatible:
                merged.append(
                    ContractCheckResult(
                        compatible=False,
                        capability=cr.capability,
                        ecm_name=cr.ecm_name,
                        version=cr.version,
                        reason="; ".join(extra),
                    )
                )
            elif extra and not cr.compatible:
                # Already incompatible (e.g. unregistered) — keep that primary
                # reason but note that 6-dim claims also conflicted.
                merged.append(
                    ContractCheckResult(
                        compatible=False,
                        capability=cr.capability,
                        ecm_name=cr.ecm_name,
                        version=cr.version,
                        reason=f"{cr.reason}; also: {'; '.join(extra)}",
                    )
                )
            else:
                merged.append(cr)
        contract_results = merged

        for cr in contract_results:
            trace.append(
                _trace(
                    stage="contract",
                    event_type="pass" if cr.compatible else "deny",
                    message=cr.reason,
                    metadata={
                        "capability": cr.capability,
                        "ecm": cr.ecm_name,
                        "compatible": str(cr.compatible),
                    },
                )
            )

        incompatible = [r for r in contract_results if not r.compatible]
        if incompatible:
            caps = ", ".join(r.capability for r in incompatible)
            reason = f"Incompatible capabilities: {caps}"
            logger.info("Gate 3 DENIED due to incompatible contracts: %s", caps)
            return (
                AEROSDecision(
                    intent_goal=self._intent_goal_str(intent),
                    admission=admission_result,
                    policy_decisions=policy_decisions,
                    contract_results=contract_results,
                    final_verdict="deny",
                    verdict_reason=reason,
                    trace=trace,
                    modifications=modifications,
                ),
                effective_intent,
            )

        # --- Gate 3.5: contract review signals --- (post-deny, pre-execute) ---
        # Hard contract failures already short-circuited above; if we reach
        # here all six dimensions are compatible. Soft review signals
        # (Ver.breaking_changes / resource_change / policy_change) escalate
        # the verdict to require_human_review without denying.
        if contract_review_signals:
            for skill_id, sig in contract_review_signals:
                trace.append(
                    _trace(
                        stage="contract",
                        event_type="warn",
                        message=sig,
                        metadata={"capability": skill_id},
                    )
                )
            sig_summary = "; ".join(
                f"{sid}: {s}" for sid, s in contract_review_signals
            )
            env = self._policy.env_policies.resolve_for_intent(effective_intent)
            human_review = HumanReviewRequest(
                authority_mode="approval_required",
                environment=env.name,
                triggered_by="contract_breaking_change",
                reason=sig_summary,
            )
            trace.append(
                _trace(
                    stage="override",
                    event_type="human_action",
                    message=(
                        f"Contract review signals require human approval "
                        f"(authority_mode={human_review.authority_mode}, "
                        f"trigger=contract_breaking_change)"
                    ),
                )
            )
            logger.info(
                "Gate 3.5: contract review signals -> require_human_review (%d signal(s))",
                len(contract_review_signals),
            )
            return (
                AEROSDecision(
                    intent_goal=self._intent_goal_str(intent),
                    admission=admission_result,
                    policy_decisions=policy_decisions,
                    contract_results=contract_results,
                    final_verdict="require_human_review",
                    verdict_reason=human_review.reason,
                    trace=trace,
                    modifications=modifications,
                    human_review=human_review,
                ),
                effective_intent,
            )

        # All gates passed; verdict reflects whether MODIFY clamped any skill.
        trace.append(
            _trace(
                stage="execution",
                event_type="pass",
                message="All gates passed; intent approved for execution",
            )
        )
        if modifications:
            verdict = "execute_modified"
            verdict_reason = (
                f"Approved with {len(modifications)} parameter clamp(s) "
                f"applied by PolicyGuard MODIFY"
            )
        else:
            verdict = "execute"
            verdict_reason = "All admission, policy, and contract checks passed"
        logger.info(
            "All gates PASSED for intent goal=%r verdict=%s",
            self._intent_goal_str(intent),
            verdict,
        )
        return (
            AEROSDecision(
                intent_goal=self._intent_goal_str(intent),
                admission=admission_result,
                policy_decisions=policy_decisions,
                contract_results=contract_results,
                final_verdict=verdict,  # type: ignore[arg-type]
                verdict_reason=verdict_reason,
                trace=trace,
                modifications=modifications,
                # review_only requests don't block; they ride along on the verdict
                # so post-hoc audit can still see the operator gate that was
                # in effect for this run.
                human_review=human_review,
            ),
            effective_intent,
        )

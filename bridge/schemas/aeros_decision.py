"""AEROSDecision — the structured result AEROS returns after evaluating a StructuredIntent.

Contains the admission result, every policy decision, contract compatibility results,
the final verdict, and a full execution trace for audit and debugging.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class AdmissionResult(BaseModel):
    """Result of the admission gate: does AEROS have the capabilities to attempt this intent?"""

    model_config = ConfigDict(extra="forbid")

    admitted: bool
    reason: str
    missing_capabilities: list[str] = Field(default_factory=list)


class PolicyDecision(BaseModel):
    """Result of evaluating a single governance policy rule against the intent."""

    model_config = ConfigDict(extra="forbid")

    action: Literal["allow", "deny", "require_review"]
    rule_name: str
    reason: str


class ContractCheckResult(BaseModel):
    """Result of checking one requested capability against its registered ECM contract."""

    model_config = ConfigDict(extra="forbid")

    compatible: bool
    capability: str
    ecm_name: str
    version: str
    reason: str


class ExecutionTraceEvent(BaseModel):
    """A single immutable audit event in the execution trace.

    Trace events are append-only. Never mutate an existing event.
    """

    model_config = ConfigDict(extra="forbid")

    timestamp: str  # ISO-8601 UTC string
    stage: Literal[
        "admission", "policy", "contract", "execution", "watcher", "recovery", "override"
    ]
    event_type: Literal[
        "check",
        "pass",
        "deny",
        "error",
        "warn",
        "info",
        "human_action",
        "modify",
        "human_override",
        "operator_override",
        "emergency_stop",
        "recovery_action",
        "perturbation_start",
        "perturbation_end",
        "drift_detected",
        "watcher_alert",
        "anomaly_detected",
        "execution_failure",
        "task_failure",
    ]
    message: str
    metadata: dict[str, str] = Field(default_factory=dict)


class SkillModification(BaseModel):
    """Records a single PolicyGuard MODIFY clamp applied to a proposed skill.

    Emitted when the planner-claimed value exceeds the env-scaled limit; the executor
    receives `clamped`, while `original` and `reason` are preserved for audit.
    """

    model_config = ConfigDict(extra="forbid")

    skill_id: str
    field: str = Field(description="Path of the modified field, e.g. 'parameters.max_force_n'")
    original: float
    clamped: float
    environment: str = Field(description="Environment whose multiplier produced the clamp")
    reason: str


# Authority modes for the HumanOverrideInterface.
# - APPROVAL_REQUIRED:        every action waits for explicit human approval
# - APPROVAL_ON_ESCALATION:   approval required only when risk is high or
#                             policy/contract escalated the verdict
# - INTERRUPT_ENABLED:        executes by default; human can interrupt mid-flight
# - TAKEOVER_ENABLED:         executor pauses and yields control on human signal
# - REVIEW_ONLY:              executes immediately; human reviews audit trace post-hoc
AuthorityMode = Literal[
    "approval_required",
    "approval_on_escalation",
    "interrupt_enabled",
    "takeover_enabled",
    "review_only",
]


class HumanReviewRequest(BaseModel):
    """A pending human-review record produced when the verdict is require_human_review.

    The bridge's recovery + override paths consult this to know which authority
    mode triggered the hold, what the operator can do (approve / abort / retry),
    and which environment scoping the request came from.
    """

    model_config = ConfigDict(extra="forbid")

    authority_mode: AuthorityMode
    environment: str = Field(description="Environment that scoped the override decision")
    triggered_by: Literal[
        "env_policy",
        "policy_rule",
        "high_risk_skill",
        "explicit_request",
        "contract_breaking_change",
    ]
    reason: str
    allowed_actions: list[Literal["approve", "abort", "retry"]] = Field(
        default_factory=lambda: ["approve", "abort", "retry"],  # type: ignore[arg-type]
    )


class AEROSDecision(BaseModel):
    """Top-level decision object returned by AEROS after processing a StructuredIntent.

    Consumers must inspect `final_verdict` first; the trace provides full auditability.
    The `modifications` list is non-empty iff `final_verdict == "execute_modified"`.
    """

    model_config = ConfigDict(extra="forbid")

    intent_goal: str
    admission: AdmissionResult
    policy_decisions: list[PolicyDecision]
    contract_results: list[ContractCheckResult]
    final_verdict: Literal["execute", "execute_modified", "deny", "require_human_review"]
    verdict_reason: str
    trace: list[ExecutionTraceEvent] = Field(default_factory=list)
    modifications: list[SkillModification] = Field(default_factory=list)
    human_review: HumanReviewRequest | None = Field(
        default=None,
        description="Set iff final_verdict == 'require_human_review'; carries authority mode + reason",
    )

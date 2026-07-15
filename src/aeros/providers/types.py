"""Pydantic v2 data models for the AEROS Provider SDK."""

from __future__ import annotations

import uuid
from datetime import UTC, datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from aeros.providers.contract import ContractAssertion


class GoalSpec(BaseModel):
    """Structured representation of a planner goal."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    description: str = Field(description="Structured goal description")
    natural_language: str = Field(description="Human-readable goal")
    priority: Literal["normal", "high", "urgent"] = "normal"


class ProposedSkill(BaseModel):
    """A skill proposed by the planner for execution."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    skill_id: str = Field(description="Skill identifier")
    ecm_id: str = Field(description="ECM that provides this skill")
    parameters: dict[str, str | int | float | bool] = Field(default_factory=dict)
    risk_hints: list[str] = Field(default_factory=list)
    estimated_duration_seconds: float | None = None
    contract: ContractAssertion | None = Field(
        default=None,
        description=(
            "Planner-side contract claim across the 6 contract dimensions "
            "(Sig, Beh, Res, Perm, Rec, Ver). Optional for now."
        ),
    )


class IntentContext(BaseModel):
    """Contextual metadata accompanying a structured intent."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    session_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    world_state_snapshot: dict[str, object] = Field(default_factory=dict)
    constraints: list[str] = Field(default_factory=list)


class StructuredIntent(BaseModel):
    """Full structured intent with GoalSpec and proposed skills."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    schema_version: str = "v1"
    intent_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    planner_id: str = Field(description="Provider that generated this intent")
    timestamp: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())
    goal: GoalSpec
    proposed_skills: list[ProposedSkill]
    context: IntentContext = Field(default_factory=IntentContext)


class DenialReason(BaseModel):
    """Reason a specific skill was denied."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    skill_id: str
    reason_code: str
    human_readable: str


class TraceSummary(BaseModel):
    """High-level summary of execution trace."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    steps_completed: int = 0
    steps_failed: int = 0
    duration_ms: int = 0
    audit_ref: str | None = None


class AEROSDecision(BaseModel):
    """AEROS governance decision on a structured intent."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    schema_version: str = "v1"
    decision_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    intent_id: str
    timestamp: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())
    verdict: Literal["allow", "deny", "review", "partial_allow"]
    allowed_skills: list[str] = Field(default_factory=list)
    denied_skills: list[str] = Field(default_factory=list)
    denial_reasons: list[DenialReason] = Field(default_factory=list)
    suggested_modifications: list[str] = Field(default_factory=list)
    trace_summary: TraceSummary | None = None
    next_action: Literal["await_completion", "replan", "escalate"] = "await_completion"


class TraceStep(BaseModel):
    """Individual step in an execution trace."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    step_index: int
    skill_id: str
    outcome: Literal["success", "failure", "skipped"]
    duration_ms: int = 0
    error_message: str | None = None


class TraceReport(BaseModel):
    """Full execution trace report sent back to the planner."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    schema_version: str = "v1"
    trace_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    intent_id: str
    outcome: Literal["success", "partial", "failure"]
    steps: list[TraceStep]
    governance_events: list[dict[str, object]] = Field(default_factory=list)
    final_world_state: dict[str, object] = Field(default_factory=dict)


class ProviderConfig(BaseModel):
    """Configuration for a planner provider connection."""

    model_config = ConfigDict(frozen=True)

    provider_id: str
    aeros_endpoint: str = "http://localhost:8000"
    protocol: Literal["rest", "grpc"] = "rest"
    auth_token: str | None = None
    timeout_seconds: float = 30.0
    extra: dict[str, object] = Field(default_factory=dict)

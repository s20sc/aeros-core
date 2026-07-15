"""Contract assertions: planner-side claims about a proposed skill invocation.

Distinct from `aeros.governance.contracts.model.ECMContract` (the ECM-declared contract).
A ContractAssertion is what the *planner* claims about a specific invocation
(parameters, expected resources, required permissions, recovery semantics, etc.).
AEROS validates these claims against the ECM's declared contract during admission
and policy checks; mismatches drive deny / modify / require_human_review verdicts.

Six dimensions (ECM Contracts):
    Sig  — functional signature (input/output schemas, frame, timeout)
    Beh  — behavioral assumptions (preconditions, postconditions, completion semantics)
    Res  — resource requirements (sensors, actuators, compute, exclusive locks)
    Perm — permission boundaries (physical motion, force, human proximity, network)
    Rec  — recovery semantics (failure modes, retry, rollback, escalation)
    Ver  — version compatibility (semver ranges, breaking changes)

For now, every dimension is optional. AEROS treats missing dimensions as
"no claim" — the ECM's own declared contract still applies. Field shapes match
the contract manifest YAML layout so
those manifests can be loaded directly into ContractAssertion in later phases.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class SigAssertion(BaseModel):
    """Sig dimension — functional signature."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    input_schema: dict[str, str] | None = Field(
        default=None,
        description="Field-name to type-name map (e.g., {'target_pose': 'Pose3D'})",
    )
    output_schema: dict[str, str] | None = None
    coordinate_frame: str | None = Field(
        default=None,
        description="Primary frame this skill operates in (e.g., 'base_link', 'map')",
    )
    timeout_ms: int | None = Field(default=None, ge=0)
    invocation_mode: Literal["blocking", "non_blocking", "streaming"] | None = None


class BehAssertion(BaseModel):
    """Beh dimension — behavioral assumptions."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    preconditions: list[str] = Field(default_factory=list)
    postconditions: list[str] = Field(default_factory=list)
    invariants: list[str] = Field(default_factory=list)
    assumptions: list[str] = Field(default_factory=list)
    completion_semantics: (
        Literal[
            "nominal_success",
            "persistent_hold",
            "approximate_arrival",
            "confirmed_handover",
        ]
        | None
    ) = None


class ComputeRequirement(BaseModel):
    """Compute requirement under the Res dimension."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    cpu_level: Literal["low", "medium", "high"] | None = None
    gpu_required: bool = False
    gpu_vram_mb: int | None = Field(default=None, ge=0)
    ctrl_hz: float | None = Field(default=None, ge=0)
    max_latency_ms: int | None = Field(default=None, ge=0)


class ResAssertion(BaseModel):
    """Res dimension — resource requirements."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    sensors: list[str] = Field(default_factory=list, description="Required sensor types")
    actuators: list[str] = Field(default_factory=list, description="Required actuator types")
    exclusive_locks: list[str] = Field(default_factory=list)
    compute: ComputeRequirement | None = None


class PhysicalPermission(BaseModel):
    """Physical-permission constraints under the Perm dimension."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    motion: list[str] = Field(default_factory=list)
    restricted_zones: list[str] = Field(default_factory=list)
    human_proximity_m: float | None = Field(default=None, ge=0)
    max_force_n: float | None = Field(default=None, ge=0)
    human_contact_allowed: bool = False


class PermAssertion(BaseModel):
    """Perm dimension — permission boundaries."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    risk_level: Literal["low", "medium", "high", "critical"] | None = None
    physical: PhysicalPermission | None = None
    network_access: bool = False
    audit_level: Literal["minimal", "standard", "enhanced"] | None = None


class FailureMode(BaseModel):
    """A named failure mode under the Rec dimension."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str
    severity: Literal["transient", "degraded", "critical"]


class EscalationStep(BaseModel):
    """A single escalation step under the Rec dimension."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    after_failures: int = Field(ge=1)
    action: Literal["emergency_stop", "human_takeover", "fleet_escalation", "abort"]


class RecAssertion(BaseModel):
    """Rec dimension — recovery semantics."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    failure_modes: list[FailureMode] = Field(default_factory=list)
    rollback_state: str | None = None
    retry_strategy: (
        Literal[
            "retry_same",
            "new_pose",
            "reposition",
            "increase_force",
            "abort",
        ]
        | None
    ) = None
    max_retries: int | None = Field(default=None, ge=0)
    safe_stop_actions: list[str] = Field(default_factory=list)
    escalation: list[EscalationStep] = Field(default_factory=list)


class VerAssertion(BaseModel):
    """Ver dimension — version compatibility."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    ecm_version_range: str | None = Field(
        default=None,
        description="Semver range, e.g. '>=2.0.0,<3.0.0'",
    )
    runtime_version_range: str | None = None
    breaking_changes: list[str] = Field(default_factory=list)
    resource_change: bool = False
    policy_change: bool = False


class ContractAssertion(BaseModel):
    """Per-invocation contract claim by the planner across all six contract dimensions.

    Every dimension is optional. A missing dimension means "no claim from the planner";
    AEROS falls back to the ECM's declared contract for that dimension. When a
    dimension is present, AEROS validates the claim against the ECM's declarations
    during admission and policy checks.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    sig: SigAssertion | None = None
    beh: BehAssertion | None = None
    res: ResAssertion | None = None
    perm: PermAssertion | None = None
    rec: RecAssertion | None = None
    ver: VerAssertion | None = None

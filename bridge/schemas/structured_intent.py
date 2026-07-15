"""StructuredIntent — re-export from the canonical aeros.providers.types module.

This file used to host an independent (and divergent) StructuredIntent / RiskHint
schema. A schema unification collapsed it onto the providers SDK schema
so the OpenClawAdapter, ClaudeLLMAdapter, and any future planner adapter all speak
the same boundary protocol.

The new schema carries:
  * `proposed_skills: list[ProposedSkill]` (each with skill_id, ecm_id, parameters,
    risk_hints, and an optional 6-dim ContractAssertion per the AEROS design)
  * `goal: GoalSpec` (structured, not a bare string)
  * `context: IntentContext`
  * `planner_id`, `intent_id`, `timestamp`, `schema_version`

`RiskHint` (the old top-level risk advisory) is kept here as a deprecated standalone
model for back-compat of imports; new code should attach risk metadata via
`ProposedSkill.risk_hints` (per-skill list of strings) or `ContractAssertion.perm.risk_level`.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

# Canonical schema lives in aeros.providers.types; re-export the symbols that
# downstream bridge / planner / test code historically imported from this module.
from aeros.providers.types import (  # noqa: F401  (re-export)
    GoalSpec,
    IntentContext,
    ProposedSkill,
    StructuredIntent,
)
from aeros.providers.contract import (  # noqa: F401  (re-export)
    BehAssertion,
    ComputeRequirement,
    ContractAssertion,
    EscalationStep,
    FailureMode,
    PermAssertion,
    PhysicalPermission,
    RecAssertion,
    ResAssertion,
    SigAssertion,
    VerAssertion,
)


class RiskHint(BaseModel):
    """Deprecated top-level risk advisory.

    Kept as a standalone model for back-compat of `from bridge.schemas import RiskHint`.
    New code should not use this — risk metadata now lives per-skill via
    `ProposedSkill.risk_hints` or `ContractAssertion.perm.risk_level`.
    """

    model_config = ConfigDict(extra="forbid")

    environment: str = Field(default="unknown")
    object_fragility: Literal["low", "medium", "high"] = "low"
    human_nearby: bool = False
    estimated_risk_level: Literal["low", "medium", "high"] = "low"
    extra: dict[str, str] = Field(default_factory=dict)


__all__ = [
    "StructuredIntent",
    "GoalSpec",
    "ProposedSkill",
    "IntentContext",
    "ContractAssertion",
    "SigAssertion",
    "BehAssertion",
    "ResAssertion",
    "ComputeRequirement",
    "PermAssertion",
    "PhysicalPermission",
    "RecAssertion",
    "FailureMode",
    "EscalationStep",
    "VerAssertion",
    "RiskHint",  # deprecated
]

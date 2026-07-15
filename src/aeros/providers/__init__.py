"""AEROS Provider SDK — public API surface."""

from __future__ import annotations

from aeros.providers.contract import (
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
from aeros.providers.feedback import FeedbackDispatcher
from aeros.providers.sdk import (
    DuplicateProviderError,
    PlannerProvider,
    ProviderNotFoundError,
    ProviderRegistry,
)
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
from aeros.providers.validator import IntentValidationError, IntentValidator

__all__ = [
    # SDK
    "DuplicateProviderError",
    "PlannerProvider",
    "ProviderNotFoundError",
    "ProviderRegistry",
    # Types
    "AEROSDecision",
    "DenialReason",
    "GoalSpec",
    "IntentContext",
    "ProposedSkill",
    "ProviderConfig",
    "StructuredIntent",
    "TraceSummary",
    "TraceReport",
    "TraceStep",
    # Contract assertion (6-dim contract model)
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
    # Validator
    "IntentValidationError",
    "IntentValidator",
    # Feedback
    "FeedbackDispatcher",
]

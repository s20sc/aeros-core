"""AEROS Evolution Engine — public API.

Exports all major classes and types needed by external consumers.
Internal implementation details remain private to each submodule.
"""

from __future__ import annotations

from aeros.evolution.cli import register_evolution_commands
from aeros.evolution.diff import DiffEngine
from aeros.evolution.gated import GatedPipeline, PipelineStage
from aeros.evolution.publisher import ECMPublisher
from aeros.evolution.registry import VersionRegistry
from aeros.evolution.rollback import (
    RollbackCondition,
    RollbackMonitor,
    RollbackOrchestrator,
)
from aeros.evolution.shadow import ShadowRunner, ShadowSession
from aeros.evolution.types import (
    BehavioralDiffReport,
    BehavioralDiffStatus,
    BehavioralRegression,
    ChangeType,
    ContractDiff,
    DeploymentContext,
    DeploymentMetrics,
    DeploymentResult,
    DeploymentStageResult,
    DeploymentStatus,
    FailureMode,
    InvalidStatusTransitionError,
    PipelineConfig,
    PolicyImpact,
    PublishResult,
    RollbackError,
    RollbackRecord,
    RollbackResult,
    RollbackTrigger,
    ShadowRunResult,
    ShadowSessionResult,
    StageStatus,
    VersionMetadata,
    VersionStatus,
)

__all__ = [
    # --- Engines & orchestrators ---
    "DiffEngine",
    "ECMPublisher",
    "GatedPipeline",
    "PipelineStage",
    "RollbackCondition",
    "RollbackMonitor",
    "RollbackOrchestrator",
    "ShadowRunner",
    "ShadowSession",
    "VersionRegistry",
    # --- CLI ---
    "register_evolution_commands",
    # --- Types: enums ---
    "BehavioralDiffStatus",
    "ChangeType",
    "DeploymentStatus",
    "FailureMode",
    "RollbackTrigger",
    "StageStatus",
    "VersionStatus",
    # --- Types: dataclasses ---
    "BehavioralDiffReport",
    "BehavioralRegression",
    "ContractDiff",
    "DeploymentContext",
    "DeploymentMetrics",
    "DeploymentResult",
    "DeploymentStageResult",
    "PipelineConfig",
    "PolicyImpact",
    "PublishResult",
    "RollbackRecord",
    "RollbackResult",
    "ShadowRunResult",
    "ShadowSessionResult",
    "VersionMetadata",
    # --- Exceptions ---
    "InvalidStatusTransitionError",
    "RollbackError",
]

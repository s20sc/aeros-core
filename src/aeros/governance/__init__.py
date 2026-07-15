"""Governance module: policy engine, audit log, runtime gateway, and supporting subsystems."""

from __future__ import annotations

# Audit submodule
from aeros.governance.audit import AuditExporter, AuditStore

# Legacy compatibility exports
from aeros.governance.audit.logger import AuditRecord, GovernanceAuditLog

# Contracts submodule
from aeros.governance.contracts import (
    BehavioralAssumption,
    CheckResult,
    CompatibilityChecker,
    CompatibilityIssue,
    ContractParser,
    ECMContract,
    FunctionalSignature,
    PermissionBoundary,
    RecoverySemantics,
    ResourceRequirement,
    SemverEngine,
    Version,
    VersionCompatibility,
)

# Policy submodule
from aeros.governance.policy import (
    AnalysisReport,
    PolicyAnalyzer,
    PolicyEvaluator,
    PolicyParser,
    PolicyRule,
    PolicySet,
)
from aeros.governance.policy.engine import PermissionResult, PolicyEngine, SystemPolicy

# Recovery submodule
from aeros.governance.recovery import RecoveryOrchestrator, RecoveryResult, RecoveryStrategy
from aeros.governance.runtime_gateway import RuntimeGateway

# Shared types
from aeros.governance.types import (
    AuditEntry,
    ContractCheckResult,
    EvalContext,
    FailureEvent,
    PolicyAction,
    PolicyDecision,
    RecoveryAction,
    RecoveryLevel,
    RuntimeState,
    Severity,
    WatcherAlert,
)

# Watcher submodule
from aeros.governance.watcher import (
    AlertHandler,
    ExecutionWatchMonitor,
    Watcher,
    WatcherEngine,
)

__all__ = [
    # Legacy compatibility
    "AuditRecord",
    "GovernanceAuditLog",
    "PermissionResult",
    "PolicyEngine",
    "RuntimeGateway",
    "SystemPolicy",
    # Shared types
    "AuditEntry",
    "ContractCheckResult",
    "EvalContext",
    "FailureEvent",
    "PolicyAction",
    "PolicyDecision",
    "RecoveryAction",
    "RecoveryLevel",
    "RuntimeState",
    "Severity",
    "WatcherAlert",
    # Policy submodule
    "AnalysisReport",
    "PolicyAnalyzer",
    "PolicyEvaluator",
    "PolicyParser",
    "PolicyRule",
    "PolicySet",
    # Contracts submodule
    "BehavioralAssumption",
    "CheckResult",
    "CompatibilityChecker",
    "CompatibilityIssue",
    "ContractParser",
    "ECMContract",
    "FunctionalSignature",
    "PermissionBoundary",
    "RecoverySemantics",
    "ResourceRequirement",
    "SemverEngine",
    "Version",
    "VersionCompatibility",
    # Watcher submodule
    "AlertHandler",
    "ExecutionWatchMonitor",
    "Watcher",
    "WatcherEngine",
    # Recovery submodule
    "RecoveryOrchestrator",
    "RecoveryResult",
    "RecoveryStrategy",
    # Audit submodule
    "AuditExporter",
    "AuditStore",
]

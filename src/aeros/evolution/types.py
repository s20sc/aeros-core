"""Shared data types for the AEROS evolution engine.

All types are frozen dataclasses or enums — no mutable state.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any

# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------


class VersionStatus(Enum):
    """Lifecycle state of a published ECM version."""

    DRAFT = "draft"
    PUBLISHED = "published"
    DEPRECATED = "deprecated"
    ARCHIVED = "archived"


class ChangeType(Enum):
    """Semantic severity of a contract change (semver-inspired)."""

    NONE = "none"
    PATCH = "patch"
    MINOR = "minor"
    MAJOR = "major"


class RollbackTrigger(Enum):
    """Who or what initiated a rollback."""

    MANUAL = "manual"
    AUTO_PERFORMANCE = "auto_performance"
    AUTO_POLICY = "auto_policy"
    AUTO_REGRESSION = "auto_regression"


class BehavioralDiffStatus(Enum):
    """Summary health status of a shadow-mode behavioral comparison."""

    CLEAN = "clean"
    DEGRADED = "degraded"
    CRITICAL = "critical"


class DeploymentStatus(Enum):
    """Overall state of a gated deployment run."""

    PENDING = "pending"
    IN_PROGRESS = "in_progress"
    PAUSED = "paused"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


class StageStatus(Enum):
    """Outcome of a single pipeline stage."""

    PENDING = "pending"
    RUNNING = "running"
    PASSED = "passed"
    FAILED = "failed"
    SKIPPED = "skipped"
    BLOCKED = "blocked"


class FailureMode(Enum):
    """Whether a stage failure blocks the pipeline or only emits a warning."""

    BLOCK = "block"
    WARN = "warn"


# ---------------------------------------------------------------------------
# Data types
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ContractDiff:
    """Structural differences between two ECM contract versions."""

    ecm_id: str
    old_version: str
    new_version: str
    change_type: ChangeType
    changed_dimensions: tuple[str, ...] = ()
    breaking_changes: tuple[str, ...] = ()
    additions: tuple[str, ...] = ()
    removals: tuple[str, ...] = ()


@dataclass(frozen=True)
class PolicyImpact:
    """How a contract change affects policy permissions and risk."""

    affected_policies: tuple[str, ...] = ()
    new_permissions_required: tuple[str, ...] = ()
    removed_permissions: tuple[str, ...] = ()
    risk_delta: float = 0.0


@dataclass(frozen=True)
class VersionMetadata:
    """Registry record describing one published ECM version."""

    ecm_id: str
    version: str
    status: VersionStatus
    published_at: str = ""
    changelog: str = ""
    contract_diff: ContractDiff | None = None
    policy_impact: PolicyImpact | None = None
    checksum: str = ""
    author: str = ""
    tags: tuple[str, ...] = ()


@dataclass(frozen=True)
class PublishResult:
    """Outcome of an ECMPublisher.publish() call."""

    success: bool
    ecm_id: str = ""
    version: str = ""
    contract_diff: ContractDiff | None = None
    policy_impact: PolicyImpact | None = None
    error: str | None = None


@dataclass(frozen=True)
class ShadowRunResult:
    """Raw output from one shadow-mode skill invocation pair."""

    run_id: str
    skill: str
    old_output: dict[str, Any] = field(default_factory=dict)
    new_output: dict[str, Any] = field(default_factory=dict)
    timestamp: str = ""


@dataclass(frozen=True)
class BehavioralRegression:
    """A single detected output divergence between old and new versions."""

    skill: str
    run_id: str
    regression_type: str  # "value_change" | "type_change" | "missing_field"
    field_path: str
    old_value: object = None
    new_value: object = None


@dataclass(frozen=True)
class BehavioralDiffReport:
    """Aggregated summary of behavioral regressions across shadow runs."""

    total_runs: int
    regression_count: int
    regression_rate: float
    regressions: tuple[BehavioralRegression, ...] = ()
    status: BehavioralDiffStatus = BehavioralDiffStatus.CLEAN


@dataclass(frozen=True)
class ShadowSessionResult:
    """Final result of a complete shadow-mode session."""

    ecm_id: str
    old_version: str
    new_version: str
    n_runs: int
    behavioral_diff: BehavioralDiffReport
    passed: bool
    summary: str = ""


@dataclass(frozen=True)
class DeploymentStageResult:
    """Outcome record for one stage of the gated pipeline."""

    stage: str
    status: StageStatus
    started_at: str = ""
    completed_at: str = ""
    details: str = ""
    issues: tuple[str, ...] = ()


@dataclass(frozen=True)
class DeploymentResult:
    """Final outcome of a complete gated deployment run."""

    deployment_id: str
    ecm_id: str
    old_version: str
    new_version: str
    final_status: DeploymentStatus
    stage_results: tuple[DeploymentStageResult, ...] = ()
    duration: float = 0.0


@dataclass(frozen=True)
class PipelineConfig:
    """Tunable parameters for the gated deployment pipeline."""

    shadow_mode_runs: int = 10
    shadow_regression_threshold: float = 0.1
    canary_percentage: float = 0.05
    canary_duration_minutes: int = 60
    old_version_retention_days: int = 7
    auto_rollback_on_failure: bool = True
    skip_shadow: bool = False
    skip_canary: bool = False
    require_manual_approval_before_full: bool = False


@dataclass(frozen=True)
class DeploymentContext:
    """Runtime context threaded through all pipeline stages."""

    deployment_id: str
    ecm_id: str
    old_version: str
    new_version: str
    old_contract: Any = None  # ECMContract from the governance layer
    new_contract: Any = None
    skill_samples: tuple[dict[str, Any], ...] = ()
    started_at: str = ""


@dataclass(frozen=True)
class RollbackRecord:
    """Audit log entry for a completed rollback operation."""

    id: str
    ecm_id: str
    from_version: str
    to_version: str
    reason: str = ""
    trigger: RollbackTrigger = RollbackTrigger.MANUAL
    timestamp: str = ""
    success: bool = True


@dataclass(frozen=True)
class RollbackResult:
    """Outcome of a rollback attempt."""

    success: bool
    ecm_id: str = ""
    from_version: str = ""
    to_version: str = ""
    duration: float = 0.0
    error: str | None = None


@dataclass(frozen=True)
class DeploymentMetrics:
    """Live runtime metrics used by RollbackMonitor to evaluate conditions."""

    ecm_id: str
    version: str
    success_rate: float = 1.0
    avg_latency_ms: float = 0.0
    policy_violation_count: int = 0


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class InvalidStatusTransitionError(Exception):
    """Raised when a VersionStatus transition is not permitted."""


class RollbackError(Exception):
    """Raised when a rollback operation cannot be completed."""


# ---------------------------------------------------------------------------
# Audit emission helper
# ---------------------------------------------------------------------------


async def emit_audit(
    logger: Any,
    event_type: str,
    source: str,
    action: str,
    decision: str = "ok",
    context: dict[str, Any] | None = None,
) -> None:
    """Emit an audit event using the best available method on *logger*.

    Priority:
    1. The governance AuditLogger — ``log_raw`` is a coroutine function →
       ``await logger.log_raw(...)``.
    2. Duck-typed ``.log()`` method — called synchronously.
    3. Plain callable — called with a formatted string.

    No-ops if *logger* is None, so callers do not need to guard.
    """
    import inspect  # noqa: PLC0415

    if logger is None:
        return
    log_raw = getattr(logger, "log_raw", None)
    if log_raw is not None and inspect.iscoroutinefunction(log_raw):
        await log_raw(event_type, source, action, decision, context)
    elif hasattr(logger, "log"):
        logger.log(
            {
                "event_type": event_type,
                "source": source,
                "action": action,
                "decision": decision,
                "context": context,
            }
        )
    elif callable(logger):
        logger(f"{event_type}: {action}")

"""Shared data types for the governance subsystem."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any

# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------


class PolicyAction(Enum):
    ALLOW = "allow"
    DENY = "deny"
    REQUIRE_REVIEW = "require_review"
    DEGRADE = "degrade"


class Severity(Enum):
    INFO = "info"
    WARNING = "warning"
    ERROR = "error"
    CRITICAL = "critical"


class RecoveryLevel(Enum):
    LOCAL_RETRY = 1
    PEER_RECOVERY = 2
    FLEET_ESCALATION = 3
    HUMAN_ESCALATION = 4


# ---------------------------------------------------------------------------
# Event / message protocol types
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PolicyDecision:
    """Result of evaluating a policy against a capability request."""

    action: PolicyAction
    rule_name: str
    capability: str
    reason: str | None = None
    timestamp: str = ""


@dataclass(frozen=True)
class WatcherAlert:
    """Alert emitted by a watcher when an anomaly is detected."""

    alert_id: str
    watcher_id: str
    severity: Severity
    message: str
    context: dict[str, Any] = field(default_factory=dict)
    timestamp: str = ""


@dataclass(frozen=True)
class RecoveryAction:
    """Record of a single recovery action taken by the orchestrator."""

    level: RecoveryLevel
    strategy: str
    target: str
    success: bool
    duration: float = 0.0
    timestamp: str = ""


@dataclass(frozen=True)
class ContractCheckResult:
    """Result of a contract compatibility check."""

    compatible: bool
    check_type: str  # "install" | "invoke" | "compose" | "upgrade"
    issues: tuple[str, ...] = ()
    suggestions: tuple[str, ...] = ()
    severity: Severity = Severity.INFO


@dataclass(frozen=True)
class AuditEntry:
    """Structured audit entry for the governance audit store."""

    id: str = ""
    timestamp: str = ""
    trace_id: str = ""
    event_type: str = ""
    source: str = ""
    action: str = ""
    decision: str = ""
    context: dict[str, Any] = field(default_factory=dict)
    severity: Severity = Severity.INFO


@dataclass(frozen=True)
class EvalContext:
    """Context passed to the policy evaluator during capability evaluation."""

    zone: str = ""
    risk_level: str = "low"
    payload_kg: float = 0.0
    time_hour: int = 0
    sensor_status: dict[str, bool] = field(default_factory=dict)
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class RuntimeState:
    """Snapshot of runtime state used by watchers to detect anomalies."""

    agent_state: str = "idle"
    world_state: dict[str, Any] = field(default_factory=dict)
    active_ecms: tuple[str, ...] = ()
    active_skills: tuple[str, ...] = ()
    resource_usage: dict[str, float] = field(default_factory=dict)
    timestamp: str = ""


@dataclass(frozen=True)
class FailureEvent:
    """Describes a failure that needs recovery."""

    skill_name: str
    ecm_id: str
    error: str
    attempt: int = 1
    context: dict[str, Any] = field(default_factory=dict)

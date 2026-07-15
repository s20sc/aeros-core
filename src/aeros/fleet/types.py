"""Shared data types for the fleet coordination layer.

All types are frozen dataclasses or enums — no mutation allowed.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any

# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------


class RobotStatus(Enum):
    """Lifecycle states a robot can be in from the fleet's perspective."""

    ONLINE = "online"
    OFFLINE = "offline"
    BUSY = "busy"
    DEGRADED = "degraded"
    UNREACHABLE = "unreachable"


class TrustLevel(Enum):
    """Delegation trust scope — higher value means broader authority."""

    CAPABILITY = 0  # single capability, single invocation
    TASK = 1  # multi-capability, single task
    SESSION = 2  # multi-capability, session duration
    PERSISTENT = 3  # long-term, explicit establishment


class DelegationStatus(Enum):
    """Lifecycle state of a delegation grant."""

    PENDING_APPROVAL = "pending_approval"
    ACTIVE = "active"
    REVOKING = "revoking"
    COMPLETED = "completed"
    DENIED = "denied"
    EXPIRED = "expired"


class FleetRecoveryLevel(Enum):
    """Monotone escalation ladder for fleet-level recovery.

    Levels must be traversed in order — skipping raises MonotoneViolationError.
    """

    LOCAL = 0  # L1/L2, handled by single-robot runtime
    PEER = 1  # L3, peer takeover
    FLEET = 2  # L3+, fleet reassignment
    HUMAN = 3  # L4, fleet-level human intervention


class FleetApprovalType(Enum):
    """Categories of decisions that may require human approval."""

    DELEGATION = "delegation"
    REASSIGNMENT = "reassignment"
    RECOVERY = "recovery"
    OVERRIDE = "override"


class AlertPriority(Enum):
    """Priority levels for fleet alerts sent to operators."""

    CRITICAL = "critical"
    HIGH = "high"
    NORMAL = "normal"
    LOW = "low"


# ---------------------------------------------------------------------------
# Data types
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RobotRecord:
    """Snapshot of a robot's registration state in the fleet registry."""

    robot_id: str
    address: str = ""
    port: int = 0
    capabilities: frozenset[str] = frozenset()
    status: RobotStatus = RobotStatus.ONLINE
    last_heartbeat: float = 0.0
    metadata: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class FleetSnapshot:
    """Point-in-time view of the entire fleet state."""

    robots: tuple[RobotRecord, ...] = ()
    active_delegations: tuple[str, ...] = ()  # delegation IDs
    timestamp: str = ""


@dataclass(frozen=True)
class CapabilityAd:
    """Advertisement broadcast by a robot to announce what it can do."""

    robot_id: str
    capabilities: frozenset[str] = frozenset()
    version_map: dict[str, str] = field(default_factory=dict)  # capability → version
    timestamp: str = ""


@dataclass(frozen=True)
class DelegationRequest:
    """Request from one robot to delegate a capability to another.

    requester_policy_passed is set to True by DelegationManager.request_capability()
    after the requester-side policy evaluation has passed.  Executors MUST reject
    requests where this flag is False to prevent policy-bypass via raw transport calls.
    """

    request_id: str
    requester_id: str
    executor_id: str
    capability: str
    trust_level: TrustLevel = TrustLevel.CAPABILITY
    context: dict[str, str] = field(default_factory=dict)
    ttl_seconds: float = 300.0
    timestamp: str = ""
    requester_policy_passed: bool = False


@dataclass(frozen=True)
class DelegationGrant:
    """Successful grant of a delegation request."""

    delegation_id: str
    request_id: str
    executor_id: str
    capability: str
    expires_at: float = 0.0


@dataclass(frozen=True)
class DelegationDenial:
    """Rejection of a delegation request with a reason."""

    request_id: str
    reason: str = ""


@dataclass(frozen=True)
class ActiveDelegation:
    """A currently active delegation tracked by DelegationManager."""

    delegation_id: str
    requester_id: str
    executor_id: str
    capability: str
    trust_level: TrustLevel = TrustLevel.CAPABILITY
    started_at: float = 0.0
    expires_at: float = 0.0
    status: DelegationStatus = DelegationStatus.ACTIVE


@dataclass(frozen=True)
class TrustRelation:
    """Established trust relationship between two robots."""

    relation_id: str
    requester_id: str
    executor_id: str
    level: TrustLevel
    allowed_capabilities: frozenset[str] = frozenset()
    established_at: float = 0.0
    expires_at: float | None = None
    is_revoked: bool = False


@dataclass(frozen=True)
class ComposedPolicyDecision:
    """Result of combining requester and executor trust policies."""

    allowed: bool
    requires_requester_approval: bool = False
    requires_executor_approval: bool = False
    deny_reason: str | None = None


@dataclass(frozen=True)
class PeerTakeoverRequest:
    """Ask a peer robot to take over a failed robot's capability."""

    failed_robot_id: str
    capability: str
    task_context: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class TakeoverResult:
    """Outcome of a peer takeover attempt."""

    success: bool
    peer_id: str = ""
    error: str | None = None


@dataclass(frozen=True)
class FleetRecoveryResult:
    """Final result after the fleet recovery orchestrator finishes."""

    success: bool
    level_reached: FleetRecoveryLevel = FleetRecoveryLevel.PEER
    actions: tuple[str, ...] = ()
    duration: float = 0.0
    error: str | None = None


@dataclass(frozen=True)
class FleetApprovalRequest:
    """Request for a human operator to approve a fleet-level action."""

    request_id: str
    request_type: FleetApprovalType
    priority: AlertPriority = AlertPriority.NORMAL
    requesting_robot_id: str = ""
    description: str = ""
    context: dict[str, str] = field(default_factory=dict)
    deadline: float = 0.0


@dataclass(frozen=True)
class FleetApprovalResponse:
    """Human operator's response to a fleet approval request."""

    request_id: str
    approved: bool
    human_id: str = ""
    reason: str = ""
    timestamp: str = ""


@dataclass(frozen=True)
class FleetAlert:
    """Alert emitted by fleet components and routed to operators."""

    alert_id: str
    robot_id: str
    priority: AlertPriority = AlertPriority.NORMAL
    message: str = ""
    timestamp: str = ""


@dataclass(frozen=True)
class FleetRecoveryConfig:
    """Tuning parameters for the fleet recovery orchestrator."""

    l3_timeout_seconds: float = 30.0
    l3_max_peer_attempts: int = 3
    l4_notification_timeout_seconds: float = 300.0
    total_budget_seconds: float = 600.0


@dataclass(frozen=True)
class ReassignmentPlan:
    """Plan produced by FleetReassignmentPlanner for redistributing tasks."""

    assignments: tuple[tuple[str, str], ...] = ()  # (task_id, target_robot_id)
    requires_approval: tuple[str, ...] = ()  # task_ids needing H_F approval


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class MonotoneViolationError(Exception):
    """Raised when recovery level escalation skips a level."""


class DelegationExpiredError(Exception):
    """Raised when an attempt is made to use an expired delegation."""

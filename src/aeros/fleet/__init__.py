"""Fleet coordination layer of AEROS.

Public API surface.  Import from here; do not import from sub-modules directly.

Quickstart::

    from aeros.fleet import FleetRegistry, DelegationManager, TrustLevel, InProcessTransport

    transport = InProcessTransport()
    registry = FleetRegistry()
    manager = DelegationManager(robot_id="robot-1", transport=transport)
"""

from __future__ import annotations

# --- Transport ---
from aeros.fleet.comms import InProcessTransport

# --- Dashboard ---
from aeros.fleet.dashboard import FleetDashboard

# --- Delegation ---
from aeros.fleet.delegation import DelegationHandle, DelegationManager

# --- Interfaces ---
from aeros.fleet.interfaces import (
    FleetTransport,
    IApprovalQueue,
    IFleetRegistry,
    ITrustStore,
)

# --- Recovery ---
from aeros.fleet.recovery import (
    FleetReassignmentPlanner,
    FleetRecoveryOrchestrator,
    PeerTakeoverCoordinator,
)

# --- Registry ---
from aeros.fleet.registry import CapabilityAdvertiser, FleetRegistry

# --- Supervision ---
from aeros.fleet.supervision import ApprovalQueue, EscalationRouter, FleetSupervisor

# --- Trust ---
from aeros.fleet.trust import InMemoryTrustStore, TrustPolicyComposer, TrustStore

# --- Types ---
from aeros.fleet.types import (
    ActiveDelegation,
    AlertPriority,
    CapabilityAd,
    ComposedPolicyDecision,
    DelegationDenial,
    DelegationExpiredError,
    DelegationGrant,
    DelegationRequest,
    DelegationStatus,
    FleetAlert,
    FleetApprovalRequest,
    FleetApprovalResponse,
    FleetApprovalType,
    FleetRecoveryConfig,
    FleetRecoveryLevel,
    FleetRecoveryResult,
    FleetSnapshot,
    MonotoneViolationError,
    PeerTakeoverRequest,
    ReassignmentPlan,
    RobotRecord,
    RobotStatus,
    TakeoverResult,
    TrustLevel,
    TrustRelation,
)

__all__ = [
    # types
    "ActiveDelegation",
    "AlertPriority",
    "CapabilityAd",
    "ComposedPolicyDecision",
    "DelegationDenial",
    "DelegationExpiredError",
    "DelegationGrant",
    "DelegationRequest",
    "DelegationStatus",
    "FleetAlert",
    "FleetApprovalRequest",
    "FleetApprovalResponse",
    "FleetApprovalType",
    "FleetRecoveryConfig",
    "FleetRecoveryLevel",
    "FleetRecoveryResult",
    "FleetSnapshot",
    "MonotoneViolationError",
    "PeerTakeoverRequest",
    "ReassignmentPlan",
    "RobotRecord",
    "RobotStatus",
    "TakeoverResult",
    "TrustLevel",
    "TrustRelation",
    # interfaces
    "FleetTransport",
    "IApprovalQueue",
    "IFleetRegistry",
    "ITrustStore",
    # transport
    "InProcessTransport",
    # registry
    "CapabilityAdvertiser",
    "FleetRegistry",
    # trust
    "InMemoryTrustStore",
    "TrustPolicyComposer",
    "TrustStore",
    # delegation
    "DelegationHandle",
    "DelegationManager",
    # recovery
    "FleetReassignmentPlanner",
    "FleetRecoveryOrchestrator",
    "PeerTakeoverCoordinator",
    # supervision
    "ApprovalQueue",
    "EscalationRouter",
    "FleetSupervisor",
    # dashboard
    "FleetDashboard",
]

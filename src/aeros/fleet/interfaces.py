"""Abstract interfaces for the fleet coordination layer.

Keeping all ABCs here avoids circular imports and lets concrete implementations
live in separate modules without pulling in each other.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from aeros.fleet.types import (
    CapabilityAd,
    DelegationDenial,
    DelegationGrant,
    DelegationRequest,
    FleetApprovalRequest,
    FleetApprovalResponse,
    FleetSnapshot,
    PeerTakeoverRequest,
    RobotRecord,
    TakeoverResult,
)


class FleetTransport(ABC):
    """Abstract transport layer.

    gRPC is one implementation; InProcessTransport (comms.py) is another.
    Core fleet logic depends only on this interface — never on a concrete transport.
    """

    @abstractmethod
    async def send_delegation_request(
        self,
        target_robot_id: str,
        request: DelegationRequest,
    ) -> DelegationGrant | DelegationDenial:
        """Send a delegation request to target_robot_id and await its decision."""
        ...

    @abstractmethod
    async def send_peer_takeover(
        self,
        target_robot_id: str,
        request: PeerTakeoverRequest,
    ) -> TakeoverResult:
        """Ask target_robot_id to take over a failed peer's capability."""
        ...

    @abstractmethod
    async def broadcast_capabilities(self, ad: CapabilityAd) -> None:
        """Broadcast this robot's capabilities to all fleet members."""
        ...

    @abstractmethod
    async def send_heartbeat(self, robot_id: str) -> None:
        """Send a liveness heartbeat on behalf of robot_id."""
        ...


class IFleetRegistry(ABC):
    """Read/write interface for the fleet robot registry."""

    @abstractmethod
    def register(self, record: RobotRecord) -> None:
        """Add or update a robot record."""
        ...

    @abstractmethod
    def deregister(self, robot_id: str) -> None:
        """Remove a robot from the registry."""
        ...

    @abstractmethod
    def get(self, robot_id: str) -> RobotRecord | None:
        """Return the record for robot_id, or None if unknown."""
        ...

    @abstractmethod
    def all_robots(self) -> tuple[RobotRecord, ...]:
        """Return an immutable snapshot of all registered robots."""
        ...

    @abstractmethod
    def robots_with_capability(self, capability: str) -> tuple[RobotRecord, ...]:
        """Return robots that advertise the given capability."""
        ...

    @abstractmethod
    def snapshot(self) -> FleetSnapshot:
        """Return a full point-in-time fleet snapshot."""
        ...


class ITrustStore(ABC):
    """Persistent storage interface for trust relations."""

    @abstractmethod
    def save(self, relation: Any) -> None:
        """Persist a TrustRelation."""
        ...

    @abstractmethod
    def load(self, relation_id: str) -> Any | None:
        """Load a TrustRelation by ID, or None if not found."""
        ...

    @abstractmethod
    def revoke(self, relation_id: str) -> None:
        """Mark a trust relation as revoked."""
        ...

    @abstractmethod
    def relations_for(self, robot_id: str) -> tuple[Any, ...]:
        """Return all non-revoked trust relations involving robot_id."""
        ...


class IApprovalQueue(ABC):
    """Interface for routing approval requests to human operators."""

    @abstractmethod
    async def submit(self, request: FleetApprovalRequest) -> FleetApprovalResponse:
        """Submit an approval request and await the human's response."""
        ...

    @abstractmethod
    def pending(self) -> tuple[FleetApprovalRequest, ...]:
        """Return all requests that are still awaiting a response."""
        ...

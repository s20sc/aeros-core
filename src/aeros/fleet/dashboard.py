"""Fleet dashboard: data-only fleet status for dashboard consumption.

Returns plain dicts — no HTTP, no gRPC.  Callers (CLI, web UI, monitoring)
are responsible for serialisation.
"""

from __future__ import annotations

import time
from typing import Any

from aeros.fleet.registry import FleetRegistry
from aeros.fleet.supervision import FleetSupervisor
from aeros.fleet.types import (
    ActiveDelegation,
    FleetAlert,
    FleetApprovalRequest,
    FleetApprovalResponse,
    FleetSnapshot,
    RobotRecord,
    RobotStatus,
)


class FleetDashboard:
    """Provides fleet status data for dashboard consumption. No HTTP server.

    All methods return plain Python dicts or lists for easy serialization.
    Uses FleetRegistry for robot state and FleetSupervisor for alerts/approvals.
    """

    def __init__(
        self,
        registry: FleetRegistry,
        supervisor: FleetSupervisor,
    ) -> None:
        self._registry = registry
        self._supervisor = supervisor

    async def get_snapshot(self) -> dict[str, Any]:
        """Return fleet snapshot as dict with robots and summary counts."""
        snapshot: FleetSnapshot = self._registry.snapshot()
        robots = snapshot.robots
        by_status: dict[str, int] = {}
        for r in robots:
            key = r.status.value
            by_status[key] = by_status.get(key, 0) + 1

        return {
            "timestamp": snapshot.timestamp,
            "total_robots": len(robots),
            "by_status": by_status,
            "robots": [self._record_to_dict(r) for r in robots],
        }

    async def get_alerts(self) -> list[dict[str, Any]]:
        """Return all fleet alerts as dicts, newest last."""
        alerts: list[FleetAlert] = self._supervisor.get_alerts()
        return [self._alert_to_dict(a) for a in alerts]

    async def get_pending_approvals(self) -> list[dict[str, Any]]:
        """Return pending approval requests as dicts, sorted by priority."""
        requests: list[FleetApprovalRequest] = await self._supervisor.pending_requests()
        return [self._approval_request_to_dict(r) for r in requests]

    async def approve(self, request_id: str, human_id: str = "") -> dict[str, Any] | None:
        """Approve a pending request; returns response dict or None if not found."""
        response: FleetApprovalResponse | None = await self._supervisor.approve(
            request_id, human_id=human_id
        )
        if response is None:
            return None
        return self._approval_response_to_dict(response)

    async def deny(self, request_id: str, human_id: str = "") -> dict[str, Any] | None:
        """Deny a pending request; returns response dict or None if not found."""
        response: FleetApprovalResponse | None = await self._supervisor.deny(
            request_id, human_id=human_id
        )
        if response is None:
            return None
        return self._approval_response_to_dict(response)

    # ------------------------------------------------------------------
    # Private serialisation helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _record_to_dict(record: RobotRecord) -> dict[str, Any]:
        """Serialise a RobotRecord to a plain dict."""
        return {
            "robot_id": record.robot_id,
            "address": record.address,
            "port": record.port,
            "capabilities": sorted(record.capabilities),
            "status": record.status.value,
            "last_heartbeat": record.last_heartbeat,
            "metadata": dict(record.metadata),
        }

    @staticmethod
    def _alert_to_dict(alert: FleetAlert) -> dict[str, Any]:
        """Serialise a FleetAlert to a plain dict."""
        return {
            "alert_id": alert.alert_id,
            "robot_id": alert.robot_id,
            "priority": alert.priority.value,
            "message": alert.message,
            "timestamp": alert.timestamp,
        }

    @staticmethod
    def _approval_request_to_dict(request: FleetApprovalRequest) -> dict[str, Any]:
        """Serialise a FleetApprovalRequest to a plain dict."""
        return {
            "request_id": request.request_id,
            "request_type": request.request_type.value,
            "priority": request.priority.value,
            "requesting_robot_id": request.requesting_robot_id,
            "description": request.description,
            "context": dict(request.context),
            "deadline": request.deadline,
        }

    @staticmethod
    def _approval_response_to_dict(response: FleetApprovalResponse) -> dict[str, Any]:
        """Serialise a FleetApprovalResponse to a plain dict."""
        return {
            "request_id": response.request_id,
            "approved": response.approved,
            "human_id": response.human_id,
            "reason": response.reason,
            "timestamp": response.timestamp,
        }

    # ------------------------------------------------------------------
    # Legacy compatibility helpers (kept from original implementation)
    # ------------------------------------------------------------------

    def fleet_status(self) -> dict[str, Any]:
        """Return a synchronous high-level fleet summary dict."""
        snapshot: FleetSnapshot = self._registry.snapshot()
        robots = snapshot.robots
        by_status: dict[str, int] = {}
        for r in robots:
            key = r.status.value
            by_status[key] = by_status.get(key, 0) + 1
        return {
            "timestamp": snapshot.timestamp,
            "total_robots": len(robots),
            "by_status": by_status,
        }

    def health(self) -> dict[str, Any]:
        """Return a simple health dict for readiness checks."""
        snapshot: FleetSnapshot = self._registry.snapshot()
        online_count = sum(1 for r in snapshot.robots if r.status == RobotStatus.ONLINE)
        return {
            "healthy": online_count > 0,
            "online_robots": online_count,
            "checked_at": str(time.time()),
        }

    def all_robots(self) -> list[dict[str, Any]]:
        """Return a list of dicts describing every registered robot (synchronous)."""
        robots: tuple[RobotRecord, ...] = self._registry.all_robots()
        return [self._record_to_dict(r) for r in robots]

    def robot_detail(self, robot_id: str) -> dict[str, Any] | None:
        """Return detailed info for a single robot, or None if not registered."""
        record: RobotRecord | None = self._registry.get(robot_id)
        if record is None:
            return None
        return self._record_to_dict(record)

    def active_delegations(self) -> list[dict[str, Any]]:
        """Return empty list — delegation manager not injected in this impl."""
        return []

    @staticmethod
    def _delegation_to_dict(delegation: ActiveDelegation) -> dict[str, Any]:
        """Serialise an ActiveDelegation to a plain dict."""
        return {
            "delegation_id": delegation.delegation_id,
            "requester_id": delegation.requester_id,
            "executor_id": delegation.executor_id,
            "capability": delegation.capability,
            "trust_level": delegation.trust_level.name,
            "status": delegation.status.value,
            "started_at": delegation.started_at,
            "expires_at": delegation.expires_at,
            "expired": time.time() > delegation.expires_at,
        }

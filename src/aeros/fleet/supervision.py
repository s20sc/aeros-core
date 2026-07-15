"""Fleet supervision: alert routing, escalation, and human approval queuing.

ApprovalQueue holds pending H_F approval requests and resolves Futures when
operators decide.  FleetSupervisor coordinates approvals and alert collection.
EscalationRouter routes fleet-level requests to H_F.
"""

from __future__ import annotations

import asyncio
import logging
import time
import uuid
from typing import Any

from aeros.fleet.types import (
    AlertPriority,
    FleetAlert,
    FleetApprovalRequest,
    FleetApprovalResponse,
    FleetApprovalType,
)

logger = logging.getLogger(__name__)

# Priority ordering for sorting (lower value = higher urgency)
_PRIORITY_ORDER: dict[AlertPriority, int] = {
    AlertPriority.CRITICAL: 0,
    AlertPriority.HIGH: 1,
    AlertPriority.NORMAL: 2,
    AlertPriority.LOW: 3,
}


class ApprovalQueue:
    """Priority queue for H_F approval requests with timeout auto-deny.

    Callers call submit() to enqueue a request and receive a Future.
    Operators call decide() to resolve the Future with an approval/denial.
    Requests with deadline > 0 are auto-denied when the deadline expires.
    """

    def __init__(self) -> None:
        # request_id → (FleetApprovalRequest, Future[FleetApprovalResponse])
        self._pending: dict[
            str, tuple[FleetApprovalRequest, asyncio.Future[FleetApprovalResponse]]
        ] = {}
        self._lock = asyncio.Lock()

    async def submit(self, request: FleetApprovalRequest) -> asyncio.Future[FleetApprovalResponse]:
        """Submit approval request. Returns Future that resolves when decided.

        Idempotent: if the same request_id is submitted again, returns the
        existing Future without creating a new one.
        """
        async with self._lock:
            if request.request_id in self._pending:
                # Idempotent — return the existing future
                return self._pending[request.request_id][1]

            loop = asyncio.get_event_loop()
            future: asyncio.Future[FleetApprovalResponse] = loop.create_future()
            self._pending[request.request_id] = (request, future)

        if request.deadline > 0:
            # Schedule auto-deny when deadline passes
            delay = max(0.0, request.deadline - time.time())
            asyncio.get_event_loop().call_later(delay, self._auto_deny, request.request_id)

        return future

    def _auto_deny(self, request_id: str) -> None:
        """Auto-deny a pending request whose deadline has expired."""
        entry = self._pending.pop(request_id, None)
        if entry is None:
            return
        _, future = entry
        if not future.done():
            response = FleetApprovalResponse(
                request_id=request_id,
                approved=False,
                reason="approval timed out",
                timestamp=str(time.time()),
            )
            future.set_result(response)
            logger.info("Auto-denied approval request %s (timeout)", request_id)

    async def decide(
        self,
        request_id: str,
        approved: bool,
        human_id: str = "",
        reason: str = "",
    ) -> FleetApprovalResponse | None:
        """Record a human decision. Returns response or None if already decided."""
        async with self._lock:
            entry = self._pending.pop(request_id, None)

        if entry is None:
            return None

        _, future = entry
        if future.done():
            return None

        response = FleetApprovalResponse(
            request_id=request_id,
            approved=approved,
            human_id=human_id,
            reason=reason,
            timestamp=str(time.time()),
        )
        future.set_result(response)
        return response

    async def pending_requests(self) -> list[FleetApprovalRequest]:
        """Return all pending (undecided) requests, sorted by priority (CRITICAL first)."""
        async with self._lock:
            requests = [req for req, _ in self._pending.values()]
        return sorted(requests, key=lambda r: _PRIORITY_ORDER.get(r.priority, 99))

    @property
    def pending_count(self) -> int:
        """Number of requests currently awaiting a decision."""
        return len(self._pending)


class FleetSupervisor:
    """Fleet-level human supervision (H_F).

    Wraps an ApprovalQueue for approval workflows and maintains an alert list
    for dashboard consumption.  Optionally logs to an audit logger.
    """

    def __init__(
        self,
        approval_queue: ApprovalQueue | None = None,
        audit_logger: Any = None,
    ) -> None:
        self._queue = approval_queue or ApprovalQueue()
        self._audit_logger = audit_logger
        self._alerts: list[FleetAlert] = []

    async def submit_approval(self, request: FleetApprovalRequest) -> FleetApprovalResponse:
        """Submit an approval request and wait for the decision.

        Logs the submission to the audit logger if one is configured.
        """
        if self._audit_logger is not None:
            self._audit_logger.log(
                f"approval_submitted: {request.request_id} type={request.request_type.value}"
            )

        future = await self._queue.submit(request)
        response: FleetApprovalResponse = await future

        if self._audit_logger is not None:
            outcome = "approved" if response.approved else "denied"
            self._audit_logger.log(
                f"approval_{outcome}: {request.request_id} by={response.human_id}"
            )

        return response

    async def approve(
        self,
        request_id: str,
        human_id: str = "",
        reason: str = "",
    ) -> FleetApprovalResponse | None:
        """Approve a pending request by ID."""
        return await self._queue.decide(request_id, approved=True, human_id=human_id, reason=reason)

    async def deny(
        self,
        request_id: str,
        human_id: str = "",
        reason: str = "",
    ) -> FleetApprovalResponse | None:
        """Deny a pending request by ID."""
        return await self._queue.decide(
            request_id, approved=False, human_id=human_id, reason=reason
        )

    async def pending_requests(self) -> list[FleetApprovalRequest]:
        """Return all undecided approval requests, sorted by priority."""
        return await self._queue.pending_requests()

    def add_alert(self, alert: FleetAlert) -> None:
        """Add alert for dashboard consumption."""
        self._alerts.append(alert)
        logger.info(
            "Fleet alert [%s] robot=%s: %s",
            alert.priority.value,
            alert.robot_id,
            alert.message,
        )

    def get_alerts(self) -> list[FleetAlert]:
        """Return all recorded fleet alerts (most recently added last)."""
        return list(self._alerts)


class EscalationRouter:
    """Routes approval requests to local Hᵢ or fleet H_F based on scope.

    In this implementation all fleet-level requests go to H_F.
    """

    async def route(
        self,
        request: FleetApprovalRequest,
        fleet_supervisor: FleetSupervisor,
    ) -> FleetApprovalResponse:
        """Route a request to H_F (fleet supervisor) and await the decision."""
        return await fleet_supervisor.submit_approval(request)


def _make_approval_request(
    request_type: FleetApprovalType = FleetApprovalType.OVERRIDE,
    priority: AlertPriority = AlertPriority.NORMAL,
    requesting_robot_id: str = "",
    description: str = "",
    context: dict[str, str] | None = None,
    ttl_seconds: float = 300.0,
) -> FleetApprovalRequest:
    """Factory helper to create a FleetApprovalRequest with a fresh UUID."""
    return FleetApprovalRequest(
        request_id=str(uuid.uuid4()),
        request_type=request_type,
        priority=priority,
        requesting_robot_id=requesting_robot_id,
        description=description,
        context=context or {},
        deadline=time.time() + ttl_seconds if ttl_seconds > 0 else 0.0,
    )

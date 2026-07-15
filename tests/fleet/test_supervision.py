"""Tests for fleet supervision: ApprovalQueue, FleetSupervisor, EscalationRouter, FleetDashboard.

Covers: submit/decide futures, priority sorting, timeout auto-deny, idempotent
submit, approve/deny helpers, alert collection, audit logging, escalation
routing, and dashboard data methods.
"""

from __future__ import annotations

import asyncio
import time
from unittest.mock import MagicMock

import pytest

from aeros.fleet.dashboard import FleetDashboard
from aeros.fleet.registry import FleetRegistry
from aeros.fleet.supervision import ApprovalQueue, EscalationRouter, FleetSupervisor
from aeros.fleet.types import (
    AlertPriority,
    FleetAlert,
    FleetApprovalRequest,
    FleetApprovalType,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def make_request(
    request_id: str = "req-1",
    priority: AlertPriority = AlertPriority.NORMAL,
    request_type: FleetApprovalType = FleetApprovalType.OVERRIDE,
    deadline: float = 0.0,
) -> FleetApprovalRequest:
    """Build a FleetApprovalRequest with sensible defaults."""
    return FleetApprovalRequest(
        request_id=request_id,
        request_type=request_type,
        priority=priority,
        requesting_robot_id="robot-1",
        description="test request",
        context={},
        deadline=deadline,
    )


def make_alert(
    alert_id: str = "alert-1",
    robot_id: str = "robot-1",
    priority: AlertPriority = AlertPriority.NORMAL,
    message: str = "test alert",
) -> FleetAlert:
    """Build a FleetAlert with sensible defaults."""
    return FleetAlert(
        alert_id=alert_id,
        robot_id=robot_id,
        priority=priority,
        message=message,
        timestamp=str(time.time()),
    )


# ---------------------------------------------------------------------------
# ApprovalQueue — submit and decide
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_queue_submit_returns_future() -> None:
    """submit() returns an asyncio.Future for the approval request."""
    queue = ApprovalQueue()
    request = make_request()
    future = await queue.submit(request)
    assert isinstance(future, asyncio.Future)
    assert not future.done()


@pytest.mark.asyncio
async def test_queue_decide_approve_resolves_future_approved() -> None:
    """decide(approved=True) resolves the Future with approved=True."""
    queue = ApprovalQueue()
    request = make_request()
    future = await queue.submit(request)

    response = await queue.decide(request.request_id, approved=True, human_id="op-1")

    assert response is not None
    assert response.approved is True
    assert response.request_id == request.request_id
    assert response.human_id == "op-1"
    assert future.done()
    assert future.result().approved is True


@pytest.mark.asyncio
async def test_queue_decide_deny_resolves_future_denied() -> None:
    """decide(approved=False) resolves the Future with approved=False."""
    queue = ApprovalQueue()
    request = make_request()
    future = await queue.submit(request)

    response = await queue.decide(request.request_id, approved=False, reason="not safe")

    assert response is not None
    assert response.approved is False
    assert response.reason == "not safe"
    assert future.done()
    assert future.result().approved is False


@pytest.mark.asyncio
async def test_queue_submit_duplicate_is_idempotent() -> None:
    """Submitting the same request_id twice returns the same Future."""
    queue = ApprovalQueue()
    request = make_request()
    future1 = await queue.submit(request)
    future2 = await queue.submit(request)

    assert future1 is future2
    assert queue.pending_count == 1


@pytest.mark.asyncio
async def test_queue_pending_requests_sorted_by_priority() -> None:
    """pending_requests() returns requests sorted CRITICAL first."""
    queue = ApprovalQueue()
    low_req = make_request("req-low", AlertPriority.LOW)
    normal_req = make_request("req-normal", AlertPriority.NORMAL)
    critical_req = make_request("req-critical", AlertPriority.CRITICAL)
    high_req = make_request("req-high", AlertPriority.HIGH)

    await queue.submit(low_req)
    await queue.submit(normal_req)
    await queue.submit(critical_req)
    await queue.submit(high_req)

    pending = await queue.pending_requests()
    assert len(pending) == 4
    priorities = [r.priority for r in pending]
    assert priorities == [
        AlertPriority.CRITICAL,
        AlertPriority.HIGH,
        AlertPriority.NORMAL,
        AlertPriority.LOW,
    ]


@pytest.mark.asyncio
async def test_queue_pending_count_is_correct() -> None:
    """pending_count reflects the number of undecided requests."""
    queue = ApprovalQueue()
    assert queue.pending_count == 0

    await queue.submit(make_request("r1"))
    await queue.submit(make_request("r2"))
    assert queue.pending_count == 2

    await queue.decide("r1", approved=True)
    assert queue.pending_count == 1


@pytest.mark.asyncio
async def test_queue_decide_nonexistent_returns_none() -> None:
    """decide() on an unknown request_id returns None without raising."""
    queue = ApprovalQueue()
    result = await queue.decide("ghost-id", approved=True)
    assert result is None


@pytest.mark.asyncio
async def test_queue_timeout_auto_deny() -> None:
    """A request with a very short deadline is auto-denied after expiry."""
    queue = ApprovalQueue()
    request = make_request("req-timeout", deadline=time.time() + 0.05)
    future = await queue.submit(request)

    # Wait past the deadline
    await asyncio.sleep(0.15)

    assert future.done()
    assert future.result().approved is False
    assert "timed out" in future.result().reason


# ---------------------------------------------------------------------------
# FleetSupervisor — approvals
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_supervisor_submit_and_approve() -> None:
    """submit_approval() + approve() resolves with approved=True."""
    supervisor = FleetSupervisor()
    request = make_request()

    # Run submit_approval concurrently with approve
    async def approve_after_submit() -> None:
        await asyncio.sleep(0.01)
        await supervisor.approve(request.request_id, human_id="op-1")

    task = asyncio.create_task(approve_after_submit())
    response = await supervisor.submit_approval(request)
    await task

    assert response.approved is True
    assert response.human_id == "op-1"


@pytest.mark.asyncio
async def test_supervisor_submit_and_deny() -> None:
    """submit_approval() + deny() resolves with approved=False."""
    supervisor = FleetSupervisor()
    request = make_request()

    async def deny_after_submit() -> None:
        await asyncio.sleep(0.01)
        await supervisor.deny(request.request_id, human_id="op-2", reason="rejected")

    task = asyncio.create_task(deny_after_submit())
    response = await supervisor.submit_approval(request)
    await task

    assert response.approved is False
    assert response.reason == "rejected"


@pytest.mark.asyncio
async def test_supervisor_pending_requests_returns_undecided() -> None:
    """pending_requests() returns only requests that haven't been decided."""
    supervisor = FleetSupervisor()
    req1 = make_request("r1")
    req2 = make_request("r2")

    # Submit req1 and decide it; req2 stays pending
    fut1 = await supervisor._queue.submit(req1)
    await supervisor._queue.submit(req2)
    await supervisor.approve("r1")
    await fut1  # consume the resolved future

    pending = await supervisor.pending_requests()
    pending_ids = [r.request_id for r in pending]
    assert "r2" in pending_ids
    assert "r1" not in pending_ids


@pytest.mark.asyncio
async def test_supervisor_alerts_recorded() -> None:
    """add_alert() stores alerts; get_alerts() returns them in order."""
    supervisor = FleetSupervisor()
    a1 = make_alert("a1", priority=AlertPriority.CRITICAL)
    a2 = make_alert("a2", priority=AlertPriority.LOW)

    supervisor.add_alert(a1)
    supervisor.add_alert(a2)

    alerts = supervisor.get_alerts()
    assert len(alerts) == 2
    assert alerts[0].alert_id == "a1"
    assert alerts[1].alert_id == "a2"


@pytest.mark.asyncio
async def test_supervisor_audit_logger_called() -> None:
    """Audit logger is called on submit and on decision."""
    mock_logger = MagicMock()
    supervisor = FleetSupervisor(audit_logger=mock_logger)
    request = make_request()

    async def approve_soon() -> None:
        await asyncio.sleep(0.01)
        await supervisor.approve(request.request_id)

    task = asyncio.create_task(approve_soon())
    await supervisor.submit_approval(request)
    await task

    # At least two calls: one for submit, one for decision
    assert mock_logger.log.call_count >= 2


# ---------------------------------------------------------------------------
# EscalationRouter
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_escalation_router_routes_to_fleet_supervisor() -> None:
    """EscalationRouter.route() submits to H_F and returns the decision."""
    router = EscalationRouter()
    supervisor = FleetSupervisor()
    request = make_request(priority=AlertPriority.CRITICAL)

    async def approve_soon() -> None:
        await asyncio.sleep(0.01)
        await supervisor.approve(request.request_id, human_id="fleet-op")

    task = asyncio.create_task(approve_soon())
    response = await router.route(request, supervisor)
    await task

    assert response.approved is True
    assert response.human_id == "fleet-op"


# ---------------------------------------------------------------------------
# FleetDashboard
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_dashboard_get_snapshot_contains_robots() -> None:
    """get_snapshot() returns a dict with robot list and counts."""
    registry = FleetRegistry()
    await registry.async_register("r1", capabilities=frozenset({"navigate"}))
    await registry.async_register("r2", capabilities=frozenset({"pick"}))
    supervisor = FleetSupervisor()
    dashboard = FleetDashboard(registry, supervisor)

    snapshot = await dashboard.get_snapshot()

    assert snapshot["total_robots"] == 2
    robot_ids = {r["robot_id"] for r in snapshot["robots"]}
    assert robot_ids == {"r1", "r2"}


@pytest.mark.asyncio
async def test_dashboard_get_alerts_returns_added_alerts() -> None:
    """get_alerts() returns alerts that were added to the supervisor."""
    registry = FleetRegistry()
    supervisor = FleetSupervisor()
    dashboard = FleetDashboard(registry, supervisor)

    supervisor.add_alert(make_alert("a1", message="critical failure"))
    alerts = await dashboard.get_alerts()

    assert len(alerts) == 1
    assert alerts[0]["alert_id"] == "a1"
    assert alerts[0]["message"] == "critical failure"


@pytest.mark.asyncio
async def test_dashboard_get_pending_approvals() -> None:
    """get_pending_approvals() returns pending requests as dicts."""
    registry = FleetRegistry()
    supervisor = FleetSupervisor()
    dashboard = FleetDashboard(registry, supervisor)

    request = make_request("req-x", AlertPriority.HIGH)
    await supervisor._queue.submit(request)

    approvals = await dashboard.get_pending_approvals()
    assert len(approvals) == 1
    assert approvals[0]["request_id"] == "req-x"
    assert approvals[0]["priority"] == "high"


@pytest.mark.asyncio
async def test_dashboard_approve_delegates_to_supervisor() -> None:
    """dashboard.approve() resolves the pending request via supervisor."""
    registry = FleetRegistry()
    supervisor = FleetSupervisor()
    dashboard = FleetDashboard(registry, supervisor)

    request = make_request("req-y")
    future = await supervisor._queue.submit(request)

    result = await dashboard.approve("req-y", human_id="dashboard-op")

    assert result is not None
    assert result["approved"] is True
    assert result["human_id"] == "dashboard-op"
    assert future.done()


@pytest.mark.asyncio
async def test_dashboard_deny_delegates_to_supervisor() -> None:
    """dashboard.deny() denies the pending request via supervisor."""
    registry = FleetRegistry()
    supervisor = FleetSupervisor()
    dashboard = FleetDashboard(registry, supervisor)

    request = make_request("req-z")
    future = await supervisor._queue.submit(request)

    result = await dashboard.deny("req-z", human_id="dashboard-op")

    assert result is not None
    assert result["approved"] is False
    assert future.done()
    assert future.result().approved is False


@pytest.mark.asyncio
async def test_dashboard_approve_nonexistent_returns_none() -> None:
    """dashboard.approve() returns None for an unknown request_id."""
    registry = FleetRegistry()
    supervisor = FleetSupervisor()
    dashboard = FleetDashboard(registry, supervisor)

    result = await dashboard.approve("ghost-req")
    assert result is None

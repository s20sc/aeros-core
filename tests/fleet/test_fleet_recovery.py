"""Tests for fleet-level recovery: PeerTakeoverCoordinator,
FleetReassignmentPlanner, and FleetRecoveryOrchestrator.
"""

from __future__ import annotations

from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest

from aeros.fleet.recovery import (
    FleetReassignmentPlanner,
    FleetRecoveryOrchestrator,
    PeerTakeoverCoordinator,
)
from aeros.fleet.types import (
    FleetApprovalResponse,
    FleetRecoveryConfig,
    FleetRecoveryLevel,
    MonotoneViolationError,
    PeerTakeoverRequest,
    RobotRecord,
    RobotStatus,
    TakeoverResult,
)

# ---------------------------------------------------------------------------
# Helpers / Fixtures
# ---------------------------------------------------------------------------


def _make_robot(
    robot_id: str,
    capabilities: frozenset[str],
    status: RobotStatus = RobotStatus.ONLINE,
) -> RobotRecord:
    """Convenience factory for RobotRecord in tests."""
    return RobotRecord(robot_id=robot_id, capabilities=capabilities, status=status)


def _make_registry(robots: list[RobotRecord]) -> MagicMock:
    """Return a mock IFleetRegistry with robots_with_capability pre-configured."""
    registry = MagicMock()

    def robots_with_capability(cap: str) -> tuple[RobotRecord, ...]:
        return tuple(
            r
            for r in robots
            if cap in r.capabilities
            and r.status not in (RobotStatus.OFFLINE, RobotStatus.UNREACHABLE)
        )

    registry.robots_with_capability.side_effect = robots_with_capability
    return registry


def _make_transport(
    results: dict[str, TakeoverResult] | None = None,
) -> MagicMock:
    """Return a mock FleetTransport with send_peer_takeover configured."""
    transport = MagicMock()
    default = TakeoverResult(success=False, error="not configured")

    async def send_peer_takeover(peer_id: str, req: PeerTakeoverRequest) -> TakeoverResult:
        if results:
            return results.get(peer_id, default)
        return default

    transport.send_peer_takeover = send_peer_takeover
    return transport


def _make_coordinator(
    robots: list[RobotRecord],
    takeover_results: dict[str, TakeoverResult] | None = None,
) -> PeerTakeoverCoordinator:
    """Build a PeerTakeoverCoordinator backed by mock registry + transport."""
    registry = _make_registry(robots)
    transport = _make_transport(takeover_results)
    return PeerTakeoverCoordinator(registry=registry, transport=transport)


def _make_planner(robots: list[RobotRecord]) -> FleetReassignmentPlanner:
    """Build a FleetReassignmentPlanner backed by a mock registry."""
    registry = _make_registry(robots)
    return FleetReassignmentPlanner(registry=registry)


def _make_orchestrator(
    robots: list[RobotRecord] | None = None,
    takeover_results: dict[str, TakeoverResult] | None = None,
    supervisor: Any = None,
    config: FleetRecoveryConfig | None = None,
    audit_logger: Any = None,
    planner_robots: list[RobotRecord] | None = None,
) -> FleetRecoveryOrchestrator:
    """Build a fully wired FleetRecoveryOrchestrator.

    planner_robots lets tests use a separate robot list for the reassignment
    planner (defaults to same as robots when omitted).
    """
    robot_list = robots or []
    # Reassignment planner uses planner_robots if provided, else same as coordinator
    plan_robots = planner_robots if planner_robots is not None else robot_list
    coordinator = _make_coordinator(robot_list, takeover_results)
    planner = _make_planner(plan_robots)
    return FleetRecoveryOrchestrator(
        peer_coordinator=coordinator,
        reassignment_planner=planner,
        supervisor=supervisor,
        config=config,
        audit_logger=audit_logger,
    )


# ---------------------------------------------------------------------------
# PeerTakeoverCoordinator — find_peer
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_find_peer_returns_capable_online_robot() -> None:
    """find_peer returns first ONLINE robot with the required capability."""
    robot_a = _make_robot("robot-a", frozenset(["nav"]))
    coordinator = _make_coordinator([robot_a])

    peer = await coordinator.find_peer("nav")

    assert peer is not None
    assert peer.robot_id == "robot-a"


@pytest.mark.asyncio
async def test_find_peer_returns_none_when_no_capable_peer() -> None:
    """find_peer returns None when no robot has the required capability."""
    robot_a = _make_robot("robot-a", frozenset(["vision"]))
    coordinator = _make_coordinator([robot_a])

    peer = await coordinator.find_peer("nav")

    assert peer is None


@pytest.mark.asyncio
async def test_find_peer_with_exclude_skips_excluded_robots() -> None:
    """find_peer excludes robots whose IDs are in exclude_ids."""
    robot_a = _make_robot("robot-a", frozenset(["nav"]))
    robot_b = _make_robot("robot-b", frozenset(["nav"]))
    coordinator = _make_coordinator([robot_a, robot_b])

    peer = await coordinator.find_peer("nav", exclude_ids={"robot-a"})

    assert peer is not None
    assert peer.robot_id == "robot-b"


@pytest.mark.asyncio
async def test_find_peer_ignores_offline_robots() -> None:
    """find_peer never returns OFFLINE or UNREACHABLE robots."""
    robot_offline = _make_robot("robot-x", frozenset(["nav"]), RobotStatus.OFFLINE)
    robot_unreachable = _make_robot("robot-y", frozenset(["nav"]), RobotStatus.UNREACHABLE)
    coordinator = _make_coordinator([robot_offline, robot_unreachable])

    peer = await coordinator.find_peer("nav")

    assert peer is None


# ---------------------------------------------------------------------------
# PeerTakeoverCoordinator — initiate_takeover
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_initiate_takeover_success() -> None:
    """initiate_takeover returns success when peer accepts."""
    robots = [_make_robot("peer-1", frozenset(["arm"]))]
    results = {"peer-1": TakeoverResult(success=True, peer_id="peer-1")}
    coordinator = _make_coordinator(robots, results)

    request = PeerTakeoverRequest(failed_robot_id="failed-bot", capability="arm")
    result = await coordinator.initiate_takeover("peer-1", request)

    assert result.success is True
    assert result.peer_id == "peer-1"


@pytest.mark.asyncio
async def test_initiate_takeover_failure_when_peer_rejects() -> None:
    """initiate_takeover propagates failure when peer returns success=False."""
    robots = [_make_robot("peer-1", frozenset(["arm"]))]
    results = {"peer-1": TakeoverResult(success=False, error="overloaded")}
    coordinator = _make_coordinator(robots, results)

    request = PeerTakeoverRequest(failed_robot_id="failed-bot", capability="arm")
    result = await coordinator.initiate_takeover("peer-1", request)

    assert result.success is False
    assert "overloaded" in (result.error or "")


# ---------------------------------------------------------------------------
# FleetReassignmentPlanner
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_plan_reassignment_all_assigned_when_peers_available() -> None:
    """All tasks get assigned when capable ONLINE peers exist."""
    robot_a = _make_robot("robot-a", frozenset(["weld"]))
    planner = _make_planner([robot_a])

    tasks = [
        {"task_id": "t1", "capability": "weld"},
        {"task_id": "t2", "capability": "weld"},
    ]
    plan = await planner.plan_reassignment("failed-bot", tasks)

    assert len(plan.assignments) == 2
    assert len(plan.requires_approval) == 0
    # All assigned to robot-a
    for _task_id, target in plan.assignments:
        assert target == "robot-a"


@pytest.mark.asyncio
async def test_plan_reassignment_partial_when_some_tasks_unassignable() -> None:
    """Tasks without a capable peer go into requires_approval."""
    robot_a = _make_robot("robot-a", frozenset(["weld"]))
    planner = _make_planner([robot_a])

    tasks = [
        {"task_id": "t1", "capability": "weld"},
        {"task_id": "t2", "capability": "paint"},  # no peer for "paint"
    ]
    plan = await planner.plan_reassignment("failed-bot", tasks)

    assigned_task_ids = {task_id for task_id, _ in plan.assignments}
    assert "t1" in assigned_task_ids
    assert "t2" in plan.requires_approval


@pytest.mark.asyncio
async def test_plan_reassignment_all_need_approval_when_no_peers() -> None:
    """All tasks go into requires_approval when no peers are available."""
    planner = _make_planner([])  # empty fleet

    tasks = [
        {"task_id": "t1", "capability": "weld"},
        {"task_id": "t2", "capability": "nav"},
    ]
    plan = await planner.plan_reassignment("failed-bot", tasks)

    assert len(plan.assignments) == 0
    assert set(plan.requires_approval) == {"t1", "t2"}


# ---------------------------------------------------------------------------
# FleetRecoveryOrchestrator — L3 success
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_l2_exhausted_l3_success() -> None:
    """When a peer accepts the takeover, result is success at PEER level."""
    robots = [_make_robot("peer-1", frozenset(["nav"]))]
    results = {"peer-1": TakeoverResult(success=True, peer_id="peer-1")}
    orchestrator = _make_orchestrator(
        robots=robots,
        takeover_results=results,
    )

    result = await orchestrator.handle_l2_exhausted("failed-bot", "nav")

    assert result.success is True
    assert result.level_reached == FleetRecoveryLevel.PEER
    assert any("success" in a.lower() for a in result.actions)


# ---------------------------------------------------------------------------
# FleetRecoveryOrchestrator — L3 fails, L4 triggered
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_l2_exhausted_l3_fails_l4_triggered() -> None:
    """All peers fail → FLEET reassignment also fails → escalate to HUMAN."""
    robots = [_make_robot("peer-1", frozenset(["nav"]))]
    results = {"peer-1": TakeoverResult(success=False, error="busy")}

    # Supervisor that immediately approves
    supervisor = MagicMock()
    supervisor.request_human_approval = AsyncMock(
        return_value=FleetApprovalResponse(request_id="req-1", approved=True, human_id="h1")
    )

    orchestrator = _make_orchestrator(
        robots=robots,
        takeover_results=results,
        supervisor=supervisor,
        # Empty planner registry: no capable peers for reassignment → forces L4
        planner_robots=[],
    )

    result = await orchestrator.handle_l2_exhausted("failed-bot", "nav")

    assert result.level_reached == FleetRecoveryLevel.HUMAN
    supervisor.request_human_approval.assert_called_once()


@pytest.mark.asyncio
async def test_l3_max_peer_attempts_exhausted_triggers_l4() -> None:
    """After max_peer_attempts tries, orchestrator escalates to L4."""
    peers = [
        _make_robot("peer-1", frozenset(["nav"])),
        _make_robot("peer-2", frozenset(["nav"])),
        _make_robot("peer-3", frozenset(["nav"])),
    ]
    results = {
        "peer-1": TakeoverResult(success=False, error="reject"),
        "peer-2": TakeoverResult(success=False, error="reject"),
        "peer-3": TakeoverResult(success=False, error="reject"),
    }

    supervisor = MagicMock()
    supervisor.request_human_approval = AsyncMock(
        return_value=FleetApprovalResponse(request_id="req-x", approved=False, reason="no capacity")
    )

    config = FleetRecoveryConfig(l3_max_peer_attempts=3)
    orchestrator = _make_orchestrator(
        robots=peers,
        takeover_results=results,
        supervisor=supervisor,
        config=config,
        # Empty planner registry: no capable peers for reassignment → forces L4
        planner_robots=[],
    )

    result = await orchestrator.handle_l2_exhausted("failed-bot", "nav")

    assert result.level_reached == FleetRecoveryLevel.HUMAN
    assert result.success is False
    # Verify we attempted exactly max_peer_attempts times (count "asking peer" entries)
    attempt_actions = [a for a in result.actions if "asking peer" in a.lower()]
    assert len(attempt_actions) == 3


# ---------------------------------------------------------------------------
# FleetRecoveryOrchestrator — Monotone violation
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_monotone_violation_raises_on_skipping_levels() -> None:
    """_escalate raises MonotoneViolationError when skipping a level."""
    orchestrator = _make_orchestrator()

    with pytest.raises(MonotoneViolationError):
        await orchestrator._escalate(FleetRecoveryLevel.PEER, FleetRecoveryLevel.HUMAN)


@pytest.mark.asyncio
async def test_monotone_valid_peer_to_fleet_does_not_raise() -> None:
    """_escalate does NOT raise for adjacent PEER → FLEET transition."""
    orchestrator = _make_orchestrator()
    # Should not raise
    await orchestrator._escalate(FleetRecoveryLevel.PEER, FleetRecoveryLevel.FLEET)


# ---------------------------------------------------------------------------
# FleetRecoveryOrchestrator — Budget timeout
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_recovery_budget_timeout_stops_l3_early() -> None:
    """If total_budget_seconds is 0, L3 exits immediately for budget exhaustion."""
    robots = [_make_robot("peer-1", frozenset(["nav"]))]

    # Zero-second budget — will be exceeded immediately
    config = FleetRecoveryConfig(total_budget_seconds=0.0, l3_max_peer_attempts=5)

    supervisor = MagicMock()
    supervisor.request_human_approval = AsyncMock(
        return_value=FleetApprovalResponse(request_id="req-z", approved=False, reason="timeout")
    )

    orchestrator = _make_orchestrator(
        robots=robots,
        config=config,
        supervisor=supervisor,
        # Empty planner registry: no capable peers for reassignment → forces L4
        planner_robots=[],
    )

    result = await orchestrator.handle_l2_exhausted("failed-bot", "nav")

    # Should still complete (reach L4) without hanging
    assert result.level_reached == FleetRecoveryLevel.HUMAN
    assert any("budget" in a.lower() for a in result.actions)


# ---------------------------------------------------------------------------
# FleetRecoveryOrchestrator — Audit logging
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_audit_logger_called_on_l3_success() -> None:
    """Audit logger is invoked at least once on a successful L3 recovery."""
    robots = [_make_robot("peer-1", frozenset(["nav"]))]
    results = {"peer-1": TakeoverResult(success=True, peer_id="peer-1")}

    audit_logger = MagicMock()
    audit_logger.log = MagicMock()

    orchestrator = _make_orchestrator(
        robots=robots,
        takeover_results=results,
        audit_logger=audit_logger,
    )

    await orchestrator.handle_l2_exhausted("failed-bot", "nav")

    assert audit_logger.log.call_count >= 1


@pytest.mark.asyncio
async def test_audit_logger_called_on_l4_escalation() -> None:
    """Audit logger records the L4 escalation event."""
    robots = [_make_robot("peer-1", frozenset(["nav"]))]
    results = {"peer-1": TakeoverResult(success=False, error="reject")}

    supervisor = MagicMock()
    supervisor.request_human_approval = AsyncMock(
        return_value=FleetApprovalResponse(request_id="rq", approved=True, human_id="h1")
    )

    audit_logger = MagicMock()
    audit_logger.log = MagicMock()

    orchestrator = _make_orchestrator(
        robots=robots,
        takeover_results=results,
        supervisor=supervisor,
        audit_logger=audit_logger,
        # Empty planner registry: no capable peers for reassignment → forces L4
        planner_robots=[],
    )

    await orchestrator.handle_l2_exhausted("failed-bot", "nav")

    logged_events = [call.args[0] for call in audit_logger.log.call_args_list]
    assert "l4_human" in logged_events


# ---------------------------------------------------------------------------
# FleetRecoveryResult — actions recorded
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_fleet_recovery_result_records_actions() -> None:
    """FleetRecoveryResult.actions contains meaningful entries."""
    robots = [_make_robot("peer-1", frozenset(["nav"]))]
    results = {"peer-1": TakeoverResult(success=True, peer_id="peer-1")}

    orchestrator = _make_orchestrator(robots=robots, takeover_results=results)

    result = await orchestrator.handle_l2_exhausted("failed-bot", "nav")

    assert len(result.actions) > 0
    # Duration should be non-negative
    assert result.duration >= 0.0


# ---------------------------------------------------------------------------
# FleetRecoveryOrchestrator — Config override
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_config_override_max_peer_attempts() -> None:
    """Config override limits l3_max_peer_attempts to 1."""
    peers = [
        _make_robot("peer-1", frozenset(["nav"])),
        _make_robot("peer-2", frozenset(["nav"])),
    ]
    results = {
        "peer-1": TakeoverResult(success=False, error="reject"),
        "peer-2": TakeoverResult(success=False, error="reject"),
    }

    supervisor = MagicMock()
    supervisor.request_human_approval = AsyncMock(
        return_value=FleetApprovalResponse(request_id="req", approved=True, human_id="h2")
    )

    # Limit to 1 attempt
    config = FleetRecoveryConfig(l3_max_peer_attempts=1)
    orchestrator = _make_orchestrator(
        robots=peers,
        takeover_results=results,
        supervisor=supervisor,
        config=config,
        # Empty planner registry: no capable peers for reassignment → forces L4
        planner_robots=[],
    )

    result = await orchestrator.handle_l2_exhausted("failed-bot", "nav")

    # Only 1 peer should have been attempted (count "asking peer" entries)
    attempt_actions = [a for a in result.actions if "asking peer" in a.lower()]
    assert len(attempt_actions) == 1
    assert result.level_reached == FleetRecoveryLevel.HUMAN


# ---------------------------------------------------------------------------
# Regression tests — FleetReassignmentPlanner must be called
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_fleet_stage_calls_reassignment_planner_after_l3_exhausted() -> None:
    """After L3 fails, the FLEET stage must invoke plan_reassignment().

    When reassignment succeeds (capable peers available), result is FLEET success.
    """
    robots = [_make_robot("peer-1", frozenset(["nav"]))]
    results = {"peer-1": TakeoverResult(success=False, error="busy")}

    orchestrator = _make_orchestrator(
        robots=robots,
        takeover_results=results,
        # planner sees peer-1 as available → reassignment succeeds
        planner_robots=robots,
    )

    result = await orchestrator.handle_l2_exhausted("failed-bot", "nav")

    # L3 failed but FLEET reassignment found a peer → FLEET success
    assert result.success is True
    assert result.level_reached == FleetRecoveryLevel.FLEET
    assert any("reassignment" in a.lower() for a in result.actions)


@pytest.mark.asyncio
async def test_fleet_stage_reassignment_fails_escalates_to_human() -> None:
    """When FLEET reassignment finds no peers, escalation continues to L4 HUMAN."""
    robots = [_make_robot("peer-1", frozenset(["nav"]))]
    results = {"peer-1": TakeoverResult(success=False, error="busy")}

    supervisor = MagicMock()
    supervisor.request_human_approval = AsyncMock(
        return_value=FleetApprovalResponse(request_id="req", approved=True, human_id="h1")
    )

    orchestrator = _make_orchestrator(
        robots=robots,
        takeover_results=results,
        supervisor=supervisor,
        # Empty planner → reassignment fails → escalates to HUMAN
        planner_robots=[],
    )

    result = await orchestrator.handle_l2_exhausted("failed-bot", "nav")

    assert result.success is True
    assert result.level_reached == FleetRecoveryLevel.HUMAN
    assert any("reassignment" in a.lower() for a in result.actions)
    supervisor.request_human_approval.assert_called_once()


@pytest.mark.asyncio
async def test_fleet_stage_unassignable_tasks_reach_human() -> None:
    """Tasks that cannot be reassigned (requires_approval) cause L4 escalation."""
    # No peers at all → all tasks unassignable
    orchestrator = _make_orchestrator(
        robots=[],
        supervisor=MagicMock(
            request_human_approval=AsyncMock(
                return_value=FleetApprovalResponse(
                    request_id="rq", approved=False, reason="no capacity"
                )
            )
        ),
        planner_robots=[],
    )

    result = await orchestrator.handle_l2_exhausted("failed-bot", "nav")

    assert result.level_reached == FleetRecoveryLevel.HUMAN
    # Both FLEET and HUMAN stages should be in actions
    assert any("reassignment" in a.lower() for a in result.actions)
    assert any("L4" in a for a in result.actions)


# ---------------------------------------------------------------------------
# Regression tests — l3_timeout_seconds must be enforced per peer
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_l3_timeout_seconds_enforced_per_peer_attempt() -> None:
    """Each peer takeover attempt must be bounded by l3_timeout_seconds."""
    import asyncio as _asyncio

    # Create a transport whose send_peer_takeover never resolves (hangs forever)
    registry = _make_registry([_make_robot("slow-peer", frozenset(["nav"]))])
    transport = MagicMock()

    async def _hanging_takeover(peer_id: str, req: Any) -> TakeoverResult:
        await _asyncio.sleep(9999.0)
        return TakeoverResult(success=True)  # pragma: no cover

    transport.send_peer_takeover = _hanging_takeover

    coordinator = PeerTakeoverCoordinator(registry=registry, transport=transport)
    planner = _make_planner([])  # empty → forces L4 if L3 times out

    supervisor = MagicMock()
    supervisor.request_human_approval = AsyncMock(
        return_value=FleetApprovalResponse(request_id="rq", approved=False, reason="timeout")
    )

    config = FleetRecoveryConfig(
        l3_timeout_seconds=0.05,  # 50ms timeout per peer
        l3_max_peer_attempts=1,
        total_budget_seconds=10.0,
    )
    orchestrator = FleetRecoveryOrchestrator(
        peer_coordinator=coordinator,
        reassignment_planner=planner,
        supervisor=supervisor,
        config=config,
    )

    result = await orchestrator.handle_l2_exhausted("failed-bot", "nav")

    # Despite the peer hanging, we should complete quickly (via timeout)
    assert any("timed out" in a.lower() for a in result.actions)
    assert result.level_reached == FleetRecoveryLevel.HUMAN

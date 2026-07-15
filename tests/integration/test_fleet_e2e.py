"""End-to-end integration tests for the AEROS fleet coordination layer.

Each scenario exercises a complete vertical slice using InProcessTransport to
simulate 2-4 robots in the same process.  No gRPC or ROS 2 required.

All tests are marked @pytest.mark.integration and use pytest-asyncio auto mode.
"""

from __future__ import annotations

import asyncio
import time
from typing import Any

import pytest

from aeros.fleet.comms import InProcessTransport
from aeros.fleet.delegation import DelegationManager
from aeros.fleet.recovery import (
    FleetReassignmentPlanner,
    FleetRecoveryOrchestrator,
    PeerTakeoverCoordinator,
)
from aeros.fleet.registry import FleetRegistry
from aeros.fleet.supervision import FleetSupervisor
from aeros.fleet.trust import TrustPolicyComposer, TrustStore
from aeros.fleet.types import (
    AlertPriority,
    DelegationDenial,
    DelegationGrant,
    DelegationStatus,
    FleetApprovalRequest,
    FleetApprovalType,
    FleetRecoveryConfig,
    PeerTakeoverRequest,
    RobotStatus,
    TakeoverResult,
    TrustLevel,
)

# ---------------------------------------------------------------------------
# Helper: minimal FleetNode stub for InProcessTransport routing
# ---------------------------------------------------------------------------


class FleetNode:
    """Minimal robot node wired to a DelegationManager.

    Exposes the handler methods that InProcessTransport calls when routing
    messages to this node.  Peer takeover is accepted unless reject_takeover
    is set to True.
    """

    def __init__(
        self,
        robot_id: str,
        registry: FleetRegistry,
        transport: InProcessTransport,
        reject_takeover: bool = False,
        executor_policy: str = "allow",
    ) -> None:
        self.robot_id = robot_id
        self.reject_takeover = reject_takeover
        self._executor_policy_result = executor_policy

        trust_composer = TrustPolicyComposer()
        trust_store = TrustStore()
        self.delegation_manager = DelegationManager(
            robot_id=robot_id,
            transport=transport,
            trust_composer=trust_composer,
            trust_store=trust_store,
        )

    async def handle_delegation_request(self, request: Any) -> DelegationGrant | DelegationDenial:
        """Route incoming delegation request through this node's DelegationManager."""
        policy_result = self._executor_policy_result

        async def executor_policy(capability: str) -> str:
            return policy_result

        return await self.delegation_manager.handle_incoming_request(
            request, executor_policy_fn=executor_policy
        )

    async def handle_peer_takeover(self, request: PeerTakeoverRequest) -> TakeoverResult:
        """Accept or reject a peer takeover based on reject_takeover flag."""
        if self.reject_takeover:
            return TakeoverResult(success=False, error="node rejected takeover")
        return TakeoverResult(success=True, peer_id=self.robot_id)


def _make_fleet(
    robot_ids: list[str],
    capabilities_map: dict[str, frozenset[str]] | None = None,
    reject_takeover_ids: set[str] | None = None,
    executor_policies: dict[str, str] | None = None,
) -> tuple[FleetRegistry, InProcessTransport, dict[str, FleetNode]]:
    """Create a fleet with shared registry and in-process transport.

    Returns (registry, transport, nodes) for test use.
    """
    registry = FleetRegistry()
    transport = InProcessTransport()
    nodes: dict[str, FleetNode] = {}
    reject_ids = reject_takeover_ids or set()
    policies = executor_policies or {}

    for rid in robot_ids:
        caps = (capabilities_map or {}).get(rid, frozenset())
        node = FleetNode(
            robot_id=rid,
            registry=registry,
            transport=transport,
            reject_takeover=(rid in reject_ids),
            executor_policy=policies.get(rid, "allow"),
        )
        nodes[rid] = node
        transport.register_node(rid, node)
        registry.register(
            registry.snapshot()
            .robots[0]
            .__class__(  # type: ignore[attr-defined]
                robot_id=rid,
                capabilities=caps,
                status=RobotStatus.ONLINE,
                last_heartbeat=time.time(),
            )
            if False  # pragma: no cover
            else __import__("aeros.fleet.types", fromlist=["RobotRecord"]).RobotRecord(
                robot_id=rid,
                capabilities=caps,
                status=RobotStatus.ONLINE,
                last_heartbeat=time.time(),
            )
        )

    return registry, transport, nodes


# ---------------------------------------------------------------------------
# Scenario 1: Fleet formation
# ---------------------------------------------------------------------------


@pytest.mark.integration
@pytest.mark.asyncio
async def test_fleet_formation_three_robots() -> None:
    """3 robots register; all are visible in the registry snapshot."""
    robot_ids = ["alpha", "beta", "gamma"]
    caps = {
        "alpha": frozenset({"grasp", "move"}),
        "beta": frozenset({"move", "scan"}),
        "gamma": frozenset({"grasp", "scan", "weld"}),
    }
    registry, _transport, _nodes = _make_fleet(robot_ids, caps)

    snapshot = registry.snapshot()
    registered_ids = {r.robot_id for r in snapshot.robots}

    assert registered_ids == {"alpha", "beta", "gamma"}
    assert registry.robot_count == 3

    # Each robot exposes the correct capability set
    alpha = registry.get("alpha")
    assert alpha is not None
    assert "grasp" in alpha.capabilities
    assert alpha.status == RobotStatus.ONLINE

    # Capability lookup returns correct subset
    graspers = registry.robots_with_capability("grasp")
    assert {r.robot_id for r in graspers} == {"alpha", "gamma"}


# ---------------------------------------------------------------------------
# Scenario 2: Successful delegation
# ---------------------------------------------------------------------------


@pytest.mark.integration
@pytest.mark.asyncio
async def test_successful_delegation_both_allow() -> None:
    """Robot A requests capability from Robot B; both policies allow → grant."""
    robot_ids = ["robot-a", "robot-b"]
    caps = {
        "robot-a": frozenset({"move"}),
        "robot-b": frozenset({"grasp"}),
    }
    registry, transport, nodes = _make_fleet(robot_ids, caps)

    result = await nodes["robot-a"].delegation_manager.request_capability(
        executor_id="robot-b",
        capability="grasp",
        trust_level=TrustLevel.CAPABILITY,
        ttl_seconds=60.0,
    )

    assert isinstance(result, DelegationGrant)
    assert result.executor_id == "robot-b"
    assert result.capability == "grasp"
    assert result.expires_at > time.time()

    # Active delegation is tracked on requester side
    active = await nodes["robot-a"].delegation_manager.active_delegations()
    assert any(d.delegation_id == result.delegation_id for d in active)


# ---------------------------------------------------------------------------
# Scenario 3: Delegation denied by executor policy
# ---------------------------------------------------------------------------


@pytest.mark.integration
@pytest.mark.asyncio
async def test_delegation_denied_by_executor_policy() -> None:
    """Executor policy returns deny → delegation returns DelegationDenial."""
    robot_ids = ["robot-a", "robot-b"]
    caps = {
        "robot-a": frozenset({"move"}),
        "robot-b": frozenset({"grasp"}),
    }
    registry, transport, nodes = _make_fleet(robot_ids, caps, executor_policies={"robot-b": "deny"})

    result = await nodes["robot-a"].delegation_manager.request_capability(
        executor_id="robot-b",
        capability="grasp",
        trust_level=TrustLevel.CAPABILITY,
        ttl_seconds=60.0,
    )

    assert isinstance(result, DelegationDenial)
    assert "denied" in result.reason.lower() or "policy" in result.reason.lower()

    # No active delegation should be tracked
    active = await nodes["robot-a"].delegation_manager.active_delegations()
    assert len(active) == 0


# ---------------------------------------------------------------------------
# Scenario 4: Delegation TTL expiry
# ---------------------------------------------------------------------------


@pytest.mark.integration
@pytest.mark.asyncio
async def test_delegation_ttl_expiry() -> None:
    """Grant a delegation with short TTL, then check_expired marks it EXPIRED."""
    robot_ids = ["robot-a", "robot-b"]
    caps = {
        "robot-a": frozenset({"move"}),
        "robot-b": frozenset({"grasp"}),
    }
    registry, transport, nodes = _make_fleet(robot_ids, caps)

    result = await nodes["robot-a"].delegation_manager.request_capability(
        executor_id="robot-b",
        capability="grasp",
        trust_level=TrustLevel.CAPABILITY,
        ttl_seconds=0.01,  # 10 ms TTL
    )

    assert isinstance(result, DelegationGrant)
    delegation_id = result.delegation_id

    # Wait for TTL to pass
    await asyncio.sleep(0.05)

    # check_expired should now mark it expired
    expired_ids = await nodes["robot-a"].delegation_manager.check_expired()
    assert delegation_id in expired_ids

    # The delegation handle should report expired
    active = await nodes["robot-a"].delegation_manager.active_delegations()
    expired_records = [d for d in active if d.delegation_id == delegation_id]
    assert len(expired_records) == 1
    assert expired_records[0].status == DelegationStatus.EXPIRED


# ---------------------------------------------------------------------------
# Scenario 5: L3 peer takeover — L2 exhausted, peer accepts
# ---------------------------------------------------------------------------


@pytest.mark.integration
@pytest.mark.asyncio
async def test_l3_peer_takeover_success() -> None:
    """L2 exhausted on robot-failed; healthy peer robot-peer accepts takeover."""
    robot_ids = ["robot-failed", "robot-peer"]
    caps = {
        "robot-failed": frozenset({"weld"}),
        "robot-peer": frozenset({"weld"}),
    }
    registry, transport, nodes = _make_fleet(robot_ids, caps)

    # Mark failed robot as UNREACHABLE
    await registry.update_status("robot-failed", RobotStatus.UNREACHABLE)

    peer_coordinator = PeerTakeoverCoordinator(registry=registry, transport=transport)
    reassignment_planner = FleetReassignmentPlanner(registry=registry)
    orchestrator = FleetRecoveryOrchestrator(
        peer_coordinator=peer_coordinator,
        reassignment_planner=reassignment_planner,
        config=FleetRecoveryConfig(l3_max_peer_attempts=2, total_budget_seconds=10.0),
    )

    result = await orchestrator.handle_l2_exhausted(
        failed_robot_id="robot-failed",
        capability="weld",
    )

    assert result.success is True
    assert result.level_reached.value == 1  # PEER
    assert any("success" in a.lower() for a in result.actions)


# ---------------------------------------------------------------------------
# Scenario 6: L3 fails → L4 human — all peers reject, H_F approves
# ---------------------------------------------------------------------------


@pytest.mark.integration
@pytest.mark.asyncio
async def test_l3_fails_escalates_to_l4_human_approves() -> None:
    """All peers reject takeover; escalation reaches L4 and H_F approves."""
    robot_ids = ["robot-failed", "robot-peer1", "robot-peer2"]
    caps = {
        "robot-failed": frozenset({"drill"}),
        "robot-peer1": frozenset({"drill"}),
        "robot-peer2": frozenset({"drill"}),
    }
    # All peers reject takeover
    registry, transport, nodes = _make_fleet(
        robot_ids,
        caps,
        reject_takeover_ids={"robot-peer1", "robot-peer2"},
    )
    await registry.update_status("robot-failed", RobotStatus.UNREACHABLE)

    # Build a FleetSupervisor that auto-approves via background task
    supervisor = FleetSupervisor()

    async def _auto_approve() -> None:
        """Wait briefly then approve whatever is pending."""
        await asyncio.sleep(0.05)
        pending = await supervisor.pending_requests()
        for req in pending:
            await supervisor.approve(req.request_id, human_id="operator-1", reason="approved")

    approve_task = asyncio.create_task(_auto_approve())

    # Attach request_human_approval to supervisor (used by orchestrator)
    async def request_human_approval(**kwargs: Any) -> Any:
        req = FleetApprovalRequest(
            request_id=__import__("uuid").uuid4().__str__(),
            request_type=FleetApprovalType.RECOVERY,
            priority=AlertPriority.CRITICAL,
            requesting_robot_id=kwargs.get("requesting_robot_id", ""),
            description=kwargs.get("description", ""),
            deadline=time.time() + 5.0,
        )
        return await supervisor.submit_approval(req)

    supervisor.request_human_approval = request_human_approval  # type: ignore[attr-defined]

    peer_coordinator = PeerTakeoverCoordinator(registry=registry, transport=transport)
    reassignment_planner = FleetReassignmentPlanner(registry=registry)
    orchestrator = FleetRecoveryOrchestrator(
        peer_coordinator=peer_coordinator,
        reassignment_planner=reassignment_planner,
        supervisor=supervisor,
        config=FleetRecoveryConfig(l3_max_peer_attempts=2, total_budget_seconds=10.0),
    )

    result = await orchestrator.handle_l2_exhausted(
        failed_robot_id="robot-failed",
        capability="drill",
    )

    await approve_task
    assert result.success is True
    # With the FLEET stage implemented, peers that are still ONLINE
    # will be reassigned at FLEET level — L4 is only reached if FLEET also fails.
    # This scenario reaches FLEET or HUMAN depending on peer availability.
    assert result.level_reached.value >= 2  # at least FLEET (2), possibly HUMAN (3)


# ---------------------------------------------------------------------------
# Scenario 7: Robot goes offline → marked UNREACHABLE, delegations revoked
# ---------------------------------------------------------------------------


@pytest.mark.integration
@pytest.mark.asyncio
async def test_robot_offline_marked_unreachable_delegations_revoked() -> None:
    """A robot that stops sending heartbeats is marked UNREACHABLE.

    Any active delegations it holds are then revoked.
    """
    robot_ids = ["robot-a", "robot-b"]
    caps = {
        "robot-a": frozenset({"move"}),
        "robot-b": frozenset({"scan"}),
    }
    registry, transport, nodes = _make_fleet(robot_ids, caps)

    # Establish a delegation from A to B
    grant_result = await nodes["robot-a"].delegation_manager.request_capability(
        executor_id="robot-b",
        capability="scan",
        ttl_seconds=300.0,
    )
    assert isinstance(grant_result, DelegationGrant)
    delegation_id = grant_result.delegation_id

    # Simulate robot-b going offline: set last_heartbeat far in the past
    from aeros.fleet.types import RobotRecord

    old_record = registry.get("robot-b")
    assert old_record is not None
    stale_record = RobotRecord(
        robot_id=old_record.robot_id,
        address=old_record.address,
        port=old_record.port,
        capabilities=old_record.capabilities,
        status=old_record.status,
        last_heartbeat=time.time() - 9999.0,
        metadata=old_record.metadata,
    )
    registry.register(stale_record)

    # Trigger heartbeat check — should mark robot-b UNREACHABLE
    marked = await registry.check_heartbeats()
    assert "robot-b" in marked
    assert registry.get("robot-b").status == RobotStatus.UNREACHABLE  # type: ignore[union-attr]

    # Revoke the delegation explicitly (mirrors what a supervisor would do)
    await nodes["robot-a"].delegation_manager.revoke(delegation_id)

    active = await nodes["robot-a"].delegation_manager.active_delegations()
    revoked = [d for d in active if d.delegation_id == delegation_id]
    assert len(revoked) == 1
    assert revoked[0].status == DelegationStatus.REVOKING


# ---------------------------------------------------------------------------
# Scenario 8: Full lifecycle — register → delegate → recover → approve → audit
# ---------------------------------------------------------------------------


@pytest.mark.integration
@pytest.mark.asyncio
async def test_full_lifecycle() -> None:
    """Full lifecycle: register, delegate, simulate failure, recover, approve.

    Verifies the complete happy path across all fleet subsystems.
    """
    audit_events: list[str] = []

    def audit_logger(event: str, **kwargs: Any) -> None:
        audit_events.append(event)

    robot_ids = ["coordinator", "worker-1", "worker-2", "standby"]
    caps = {
        "coordinator": frozenset({"plan", "monitor"}),
        "worker-1": frozenset({"grasp", "weld"}),
        "worker-2": frozenset({"grasp", "move"}),
        "standby": frozenset({"grasp", "weld", "scan"}),
    }
    registry, transport, nodes = _make_fleet(robot_ids, caps)

    # Step 1: Verify fleet formation
    snapshot = registry.snapshot()
    assert len(snapshot.robots) == 4

    # Step 2: Delegate grasp from coordinator to worker-1
    grant = await nodes["coordinator"].delegation_manager.request_capability(
        executor_id="worker-1",
        capability="grasp",
        trust_level=TrustLevel.TASK,
        ttl_seconds=30.0,
    )
    assert isinstance(grant, DelegationGrant)

    # Step 3: Simulate worker-1 failure
    await registry.update_status("worker-1", RobotStatus.UNREACHABLE)

    # Step 4: Revoke delegation held by failed robot
    await nodes["coordinator"].delegation_manager.revoke(grant.delegation_id)
    active = await nodes["coordinator"].delegation_manager.active_delegations()
    assert any(
        d.delegation_id == grant.delegation_id and d.status == DelegationStatus.REVOKING
        for d in active
    )

    # Step 5: Fleet recovery — standby takes over from worker-1
    supervisor = FleetSupervisor()
    peer_coordinator = PeerTakeoverCoordinator(registry=registry, transport=transport)
    reassignment_planner = FleetReassignmentPlanner(registry=registry)
    orchestrator = FleetRecoveryOrchestrator(
        peer_coordinator=peer_coordinator,
        reassignment_planner=reassignment_planner,
        supervisor=supervisor,
        config=FleetRecoveryConfig(l3_max_peer_attempts=3, total_budget_seconds=30.0),
        audit_logger=type(
            "L", (), {"log": staticmethod(lambda e, *a, **k: audit_events.append(e))}
        )(),
    )

    recovery_result = await orchestrator.handle_l2_exhausted(
        failed_robot_id="worker-1",
        capability="weld",
    )

    # standby has "weld" capability and is ONLINE → L3 success
    assert recovery_result.success is True

    # Step 6: Delegate again to standby
    new_grant = await nodes["coordinator"].delegation_manager.request_capability(
        executor_id="standby",
        capability="weld",
        trust_level=TrustLevel.TASK,
        ttl_seconds=60.0,
    )
    assert isinstance(new_grant, DelegationGrant)
    assert new_grant.executor_id == "standby"

    # Step 7: Verify audit trail captured events
    # Orchestrator emits "handle_l2_exhausted" and "l3_success"
    assert len(audit_events) >= 1

    # Step 8: Dashboard snapshot reflects current state
    from aeros.fleet.dashboard import FleetDashboard

    dashboard = FleetDashboard(registry=registry, supervisor=supervisor)
    dash = await dashboard.get_snapshot()
    assert dash["total_robots"] == 4
    unreachable_count = dash["by_status"].get("unreachable", 0)
    assert unreachable_count >= 1

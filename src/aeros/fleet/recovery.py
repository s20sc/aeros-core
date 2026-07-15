"""Fleet-level recovery orchestration.

Recovery escalates monotonically: LOCAL → PEER → FLEET → HUMAN.
Skipping a level raises MonotoneViolationError.

Components:
- PeerTakeoverCoordinator: L3 — finds a healthy peer and coordinates capability handoff.
- FleetReassignmentPlanner: L3+ — builds a ReassignmentPlan for fleet-wide task redistribution.
- FleetRecoveryOrchestrator: drives escalation from L3 peer takeover through L4 human.
"""

from __future__ import annotations

import asyncio
import time
import uuid
from typing import Any

from aeros.fleet.interfaces import FleetTransport, IFleetRegistry
from aeros.fleet.types import (
    AlertPriority,
    FleetApprovalType,
    FleetRecoveryConfig,
    FleetRecoveryLevel,
    FleetRecoveryResult,
    MonotoneViolationError,
    PeerTakeoverRequest,
    ReassignmentPlan,
    RobotRecord,
    RobotStatus,
    TakeoverResult,
)


class PeerTakeoverCoordinator:
    """L3: Find a healthy peer and coordinate capability handoff.

    Uses the registry to discover candidates and the transport to ask the
    chosen peer to take over the failed robot's capability.
    """

    def __init__(self, registry: IFleetRegistry, transport: FleetTransport) -> None:
        self._registry = registry
        self._transport = transport

    async def find_peer(
        self,
        capability: str,
        exclude_ids: set[str] | None = None,
    ) -> RobotRecord | None:
        """Find an ONLINE peer with the required capability.

        Returns the first eligible robot or None if none found.
        """
        exclude = exclude_ids or set()
        # robots_with_capability filters out OFFLINE/UNREACHABLE but may include BUSY/DEGRADED
        candidates = self._registry.robots_with_capability(capability)
        for robot in candidates:
            if robot.robot_id in exclude:
                continue
            if robot.status == RobotStatus.ONLINE:
                return robot
        return None

    async def initiate_takeover(
        self,
        peer_id: str,
        request: PeerTakeoverRequest,
    ) -> TakeoverResult:
        """Ask peer to take over. Returns TakeoverResult.

        Delegates to the transport layer which routes the message to the peer node.
        """
        result: TakeoverResult = await self._transport.send_peer_takeover(peer_id, request)
        return result


class FleetReassignmentPlanner:
    """Plan task reassignment when a robot fails completely.

    Looks up capable peers for each task via the registry.  Tasks without
    any capable peer are flagged as requiring human (H_F) approval.
    """

    def __init__(self, registry: IFleetRegistry) -> None:
        self._registry = registry

    async def plan_reassignment(
        self,
        failed_robot_id: str,
        pending_tasks: list[dict[str, Any]],
    ) -> ReassignmentPlan:
        """For each task, find a capable peer.

        Tasks without peers go into requires_approval.  Each task dict must
        have at least a 'task_id' key; 'capability' is optional (defaults to "").
        """
        if not pending_tasks:
            return ReassignmentPlan(assignments=(), requires_approval=())

        assignments: list[tuple[str, str]] = []
        requires_approval: list[str] = []

        for task in pending_tasks:
            task_id: str = task.get("task_id", str(uuid.uuid4()))
            capability: str = task.get("capability", "")

            # Find any capable ONLINE robot that isn't the failed one
            peer = await self._find_capable_peer(capability, exclude=failed_robot_id)
            if peer is not None:
                assignments.append((task_id, peer.robot_id))
            else:
                requires_approval.append(task_id)

        return ReassignmentPlan(
            assignments=tuple(assignments),
            requires_approval=tuple(requires_approval),
        )

    async def _find_capable_peer(self, capability: str, exclude: str) -> RobotRecord | None:
        """Return any ONLINE robot with the capability, excluding the given ID."""
        candidates = self._registry.robots_with_capability(capability)
        for robot in candidates:
            if robot.robot_id != exclude and robot.status == RobotStatus.ONLINE:
                return robot
        return None


class FleetRecoveryOrchestrator:
    """Fleet-level recovery: L3 peer takeover → L4 fleet human.

    Only handles L3 and L4.  L1/L2 are handled by the single-robot
    RecoveryOrchestrator in the governance layer.

    Strictly monotone: PEER → FLEET → HUMAN.  Skipping levels raises
    MonotoneViolationError.
    """

    def __init__(
        self,
        peer_coordinator: PeerTakeoverCoordinator,
        reassignment_planner: FleetReassignmentPlanner,
        supervisor: Any = None,  # FleetSupervisor for L4 notifications
        config: FleetRecoveryConfig | None = None,
        audit_logger: Any = None,
    ) -> None:
        self._peer_coordinator = peer_coordinator
        self._reassignment_planner = reassignment_planner
        self._supervisor = supervisor
        self._config = config or FleetRecoveryConfig()
        self._audit_logger = audit_logger

    async def handle_l2_exhausted(
        self,
        failed_robot_id: str,
        capability: str,
        task_context: dict[str, Any] | None = None,
    ) -> FleetRecoveryResult:
        """Entry point: L2 exhausted on single robot, start L3 peer takeover.

        Sequence:
        1. Try L3: find peer + initiate takeover (up to max_peer_attempts).
        2. All peers fail → escalate to L4 and notify H_F supervisor.
        3. Record all actions and audit if logger provided.
        """
        started_at = time.time()
        actions: list[str] = []
        current_level = FleetRecoveryLevel.PEER

        self._audit("handle_l2_exhausted", failed_robot_id, capability)

        # --- Budget guard ---
        def _budget_exceeded() -> bool:
            return (time.time() - started_at) >= self._config.total_budget_seconds

        # ------------------------------------------------------------------
        # L3 — PEER takeover
        # ------------------------------------------------------------------
        actions.append(f"L3 peer takeover started for capability='{capability}'")
        takeover_result: TakeoverResult | None = None
        exclude_ids: set[str] = {failed_robot_id}
        attempts = 0

        while attempts < self._config.l3_max_peer_attempts:
            if _budget_exceeded():
                actions.append("recovery budget exhausted during L3")
                break

            peer = await self._peer_coordinator.find_peer(capability, exclude_ids=exclude_ids)
            if peer is None:
                actions.append("no more peer candidates available")
                break

            attempts += 1
            actions.append(f"L3 attempt {attempts}: asking peer '{peer.robot_id}'")

            request = PeerTakeoverRequest(
                failed_robot_id=failed_robot_id,
                capability=capability,
                task_context=dict(task_context) if task_context else {},
            )
            # Regression 4: enforce l3_timeout_seconds per peer takeover attempt
            try:
                takeover_result = await asyncio.wait_for(
                    self._peer_coordinator.initiate_takeover(peer.robot_id, request),
                    timeout=self._config.l3_timeout_seconds,
                )
            except TimeoutError:
                actions.append(
                    f"L3 attempt {attempts} timed out after {self._config.l3_timeout_seconds}s"
                )
                exclude_ids = exclude_ids | {peer.robot_id}
                continue

            if takeover_result.success:
                actions.append(f"L3 success: peer '{peer.robot_id}' took over")
                self._audit("l3_success", failed_robot_id, capability, peer_id=peer.robot_id)
                return FleetRecoveryResult(
                    success=True,
                    level_reached=FleetRecoveryLevel.PEER,
                    actions=tuple(actions),
                    duration=time.time() - started_at,
                )

            # Exclude this peer from the next attempt
            actions.append(f"L3 attempt {attempts} failed: {takeover_result.error}")
            exclude_ids = exclude_ids | {peer.robot_id}

        # All L3 peers exhausted — escalate through FLEET then to HUMAN
        # Monotone rule: PEER(1) → FLEET(2) → HUMAN(3), no skipping
        actions.append("L3 exhausted, escalating to FLEET then HUMAN")
        await self._escalate(current_level, FleetRecoveryLevel.FLEET)
        current_level = FleetRecoveryLevel.FLEET

        # ------------------------------------------------------------------
        # Regression 3: FLEET stage — run reassignment planner before human escalation
        # ------------------------------------------------------------------
        pending_tasks: list[dict[str, Any]] = [{"task_id": "pending", "capability": capability}]
        if task_context:
            pending_tasks = [
                {"task_id": task_context.get("task_id", "pending"), "capability": capability}
            ]

        reassignment_plan = await self._reassignment_planner.plan_reassignment(
            failed_robot_id, pending_tasks
        )
        actions.append(
            f"FLEET reassignment plan: {len(reassignment_plan.assignments)} assigned, "
            f"{len(reassignment_plan.requires_approval)} need approval"
        )
        self._audit("fleet_reassignment", failed_robot_id, capability, plan=reassignment_plan)

        # If all tasks were reassigned successfully, no need for human escalation
        if reassignment_plan.assignments and not reassignment_plan.requires_approval:
            actions.append("FLEET reassignment succeeded; no human escalation needed")
            return FleetRecoveryResult(
                success=True,
                level_reached=FleetRecoveryLevel.FLEET,
                actions=tuple(actions),
                duration=time.time() - started_at,
            )

        await self._escalate(current_level, FleetRecoveryLevel.HUMAN)
        current_level = FleetRecoveryLevel.HUMAN

        # ------------------------------------------------------------------
        # L4 — HUMAN (Fleet Supervisor notification)
        # ------------------------------------------------------------------
        actions.append("L4 human notification initiated")
        approved = await self._notify_human(failed_robot_id, capability, actions)

        self._audit("l4_human", failed_robot_id, capability, approved=approved)

        if approved:
            return FleetRecoveryResult(
                success=True,
                level_reached=FleetRecoveryLevel.HUMAN,
                actions=tuple(actions),
                duration=time.time() - started_at,
            )

        return FleetRecoveryResult(
            success=False,
            level_reached=FleetRecoveryLevel.HUMAN,
            actions=tuple(actions),
            duration=time.time() - started_at,
            error="human intervention did not resolve failure",
        )

    # ------------------------------------------------------------------
    # Monotone guard
    # ------------------------------------------------------------------

    async def _escalate(
        self,
        from_level: FleetRecoveryLevel,
        to_level: FleetRecoveryLevel,
    ) -> None:
        """Enforce strict monotone escalation — no skipping allowed."""
        if to_level.value > from_level.value + 1:
            raise MonotoneViolationError(f"Cannot skip from {from_level} to {to_level}")

    # ------------------------------------------------------------------
    # L4 helper
    # ------------------------------------------------------------------

    async def _notify_human(
        self,
        failed_robot_id: str,
        capability: str,
        actions: list[str],
    ) -> bool:
        """Notify the fleet supervisor (H_F) about the unresolved failure.

        Returns True if the supervisor approved resolution, False otherwise.
        """
        if self._supervisor is None:
            actions.append("no fleet supervisor configured — L4 unresolved")
            return False

        # If supervisor exposes request_human_approval, use it
        if hasattr(self._supervisor, "request_human_approval"):
            try:
                response = await self._supervisor.request_human_approval(
                    description=(
                        f"Robot '{failed_robot_id}' failed. "
                        f"Capability '{capability}' unresolvable by peers."
                    ),
                    request_type=FleetApprovalType.RECOVERY,
                    priority=AlertPriority.CRITICAL,
                    requesting_robot_id=failed_robot_id,
                    ttl_seconds=self._config.l4_notification_timeout_seconds,
                )
                if response.approved:
                    actions.append(f"L4 approved by human '{response.human_id}'")
                else:
                    actions.append(f"L4 denied or timed out: {response.reason}")
                return bool(response.approved)
            except Exception as exc:  # noqa: BLE001
                actions.append(f"L4 supervisor error: {exc}")
                return False

        actions.append("supervisor has no approval interface — L4 unresolved")
        return False

    # ------------------------------------------------------------------
    # Audit helper
    # ------------------------------------------------------------------

    def _audit(self, event: str, *args: Any, **kwargs: Any) -> None:
        """Log an audit event if an audit_logger is configured."""
        if self._audit_logger is None:
            return
        if hasattr(self._audit_logger, "log"):
            self._audit_logger.log(event, *args, **kwargs)

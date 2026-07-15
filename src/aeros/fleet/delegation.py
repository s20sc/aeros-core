"""Delegation management for fleet coordination.

DelegationManager handles the full lifecycle of a delegation:
  request → policy check → grant/deny → expiry/revoke.

DelegationHandle is the requester-side token for an active delegation.
"""

from __future__ import annotations

import asyncio
import time
import uuid
from collections.abc import AsyncGenerator, Callable, Coroutine
from contextlib import asynccontextmanager
from typing import Any

from aeros.fleet.interfaces import FleetTransport
from aeros.fleet.trust import TrustPolicyComposer, TrustStore
from aeros.fleet.types import (
    ActiveDelegation,
    AlertPriority,
    DelegationDenial,
    DelegationExpiredError,
    DelegationGrant,
    DelegationRequest,
    DelegationStatus,
    FleetApprovalRequest,
    FleetApprovalType,
    TrustLevel,
    TrustRelation,
)

# Policy callable: async (capability: str) -> "allow" | "deny" | "require_review"
PolicyFn = Callable[[str], Coroutine[Any, Any, str]]


class DelegationHandle:
    """Requester-side handle for an active delegation.

    Provides invoke() to execute the delegated capability and revoke()
    to cancel it early. Raises DelegationExpiredError on stale use.
    """

    def __init__(self, grant: DelegationGrant, manager: DelegationManager) -> None:
        self._grant = grant
        self._manager = manager

    @property
    def delegation_id(self) -> str:
        """Unique ID for this delegation grant."""
        return self._grant.delegation_id

    @property
    def executor_id(self) -> str:
        """Robot ID that executes the delegated capability."""
        return self._grant.executor_id

    @property
    def capability(self) -> str:
        """The capability that was delegated."""
        return self._grant.capability

    @property
    def is_expired(self) -> bool:
        """Return True if the TTL has passed."""
        return time.time() >= self._grant.expires_at

    async def invoke(self, args: dict[str, Any]) -> dict[str, Any]:
        """Invoke the delegated capability with the given args.

        Raises DelegationExpiredError if the grant TTL has passed.
        Returns a result dict echoing the args (transport-level invocation
        is out of scope for this manager; callers add transport logic).
        """
        if self.is_expired:
            raise DelegationExpiredError(f"delegation {self.delegation_id} is expired")
        # Lightweight confirmation — real capability dispatch is caller responsibility
        return {"delegation_id": self.delegation_id, "capability": self.capability, **args}

    async def revoke(self) -> None:
        """Explicitly revoke this delegation before it expires."""
        await self._manager.revoke(self.delegation_id)


class DelegationManager:
    """Manages the full lifecycle of inter-robot delegations.

    Responsibilities:
    - Evaluate dual trust policy (requester + executor) before granting.
    - Track active delegations and enforce TTLs.
    - Handle incoming delegation requests from peers.
    - Persist TrustRelations on successful grant.
    - Log audit events when audit_logger is provided.
    """

    def __init__(
        self,
        robot_id: str,
        transport: FleetTransport,
        trust_composer: TrustPolicyComposer,
        trust_store: TrustStore,
        audit_logger: Any = None,
        supervisor: Any = None,
    ) -> None:
        self._robot_id = robot_id
        self._transport = transport
        self._trust_composer = trust_composer
        self._trust_store = trust_store
        self._audit_logger = audit_logger
        # Optional FleetSupervisor for approval-required delegations
        self._supervisor = supervisor
        # delegation_id → ActiveDelegation
        self._active: dict[str, ActiveDelegation] = {}
        self._lock = asyncio.Lock()

    # ------------------------------------------------------------------
    # Outbound: this robot requests a capability from a peer
    # ------------------------------------------------------------------

    async def request_capability(
        self,
        executor_id: str,
        capability: str,
        trust_level: TrustLevel = TrustLevel.CAPABILITY,
        context: dict[str, str] | None = None,
        ttl_seconds: float = 300.0,
        requester_policy_fn: PolicyFn | None = None,
        executor_policy_fn: PolicyFn | None = None,
    ) -> DelegationGrant | DelegationDenial:
        """Request delegation from executor. Evaluates both policies.

        Returns DelegationGrant on success or DelegationDenial on rejection.
        """
        request_id = str(uuid.uuid4())

        # Evaluate composed dual policy before sending to peer
        decision = await self._trust_composer.evaluate(
            capability,
            requester_policy_fn=requester_policy_fn,
            executor_policy_fn=executor_policy_fn,
        )
        if not decision.allowed:
            denial = DelegationDenial(
                request_id=request_id,
                reason=decision.deny_reason or "policy denied",
            )
            self._audit("request_denied", request_id=request_id, reason=denial.reason)
            return denial

        # Regression 1: if requester policy requires review, seek supervisor approval first
        if decision.requires_requester_approval:
            approved = await self._seek_approval(
                request_id=request_id,
                capability=capability,
                side="requester",
            )
            if not approved:
                denial = DelegationDenial(
                    request_id=request_id,
                    reason="requester approval required but denied or no supervisor configured",
                )
                self._audit("request_denied", request_id=request_id, reason=denial.reason)
                return denial

        # Regression 2: mark that requester-side policy has been evaluated and passed.
        # Executors check this flag to reject raw transport calls that bypass policy.
        request = DelegationRequest(
            request_id=request_id,
            requester_id=self._robot_id,
            executor_id=executor_id,
            capability=capability,
            trust_level=trust_level,
            context=context or {},
            ttl_seconds=ttl_seconds,
            timestamp=str(time.time()),
            requester_policy_passed=True,
        )

        result: DelegationGrant | DelegationDenial = await self._transport.send_delegation_request(
            executor_id, request
        )

        if isinstance(result, DelegationGrant):
            async with self._lock:
                self._active[result.delegation_id] = ActiveDelegation(
                    delegation_id=result.delegation_id,
                    requester_id=self._robot_id,
                    executor_id=result.executor_id,
                    capability=result.capability,
                    trust_level=trust_level,
                    started_at=time.time(),
                    expires_at=result.expires_at,
                )
            self._audit("grant", delegation_id=result.delegation_id, capability=capability)
        else:
            self._audit("denied_by_peer", request_id=request_id, reason=result.reason)

        return result

    @asynccontextmanager
    async def delegate(
        self,
        executor_id: str,
        capability: str,
        trust_level: TrustLevel = TrustLevel.CAPABILITY,
        ttl_seconds: float = 300.0,
        context: dict[str, str] | None = None,
        requester_policy_fn: PolicyFn | None = None,
        executor_policy_fn: PolicyFn | None = None,
    ) -> AsyncGenerator[DelegationHandle, None]:
        """Context manager that requests a delegation and auto-revokes on exit."""
        result = await self.request_capability(
            executor_id=executor_id,
            capability=capability,
            trust_level=trust_level,
            context=context,
            ttl_seconds=ttl_seconds,
            requester_policy_fn=requester_policy_fn,
            executor_policy_fn=executor_policy_fn,
        )
        if isinstance(result, DelegationDenial):
            raise PermissionError(f"delegation denied: {result.reason}")
        handle = DelegationHandle(grant=result, manager=self)
        try:
            yield handle
        finally:
            await handle.revoke()

    # ------------------------------------------------------------------
    # Inbound: peer asks this robot to execute a capability
    # ------------------------------------------------------------------

    async def handle_incoming_request(
        self,
        request: DelegationRequest,
        executor_policy_fn: PolicyFn | None = None,
    ) -> DelegationGrant | DelegationDenial:
        """Handle incoming delegation request (as executor).

        1. Compose policies (requester + executor sides).
        2. If denied → DelegationDenial.
        3. If allowed → create ActiveDelegation, store TrustRelation.
        4. Return DelegationGrant.
        """
        # Regression 2: reject requests that did not pass requester-side policy evaluation.
        # This prevents attackers from bypassing requester policy via raw transport calls.
        if not request.requester_policy_passed:
            denial = DelegationDenial(
                request_id=request.request_id,
                reason="requester policy was not evaluated; request rejected",
            )
            self._audit("incoming_denied", request_id=request.request_id, reason=denial.reason)
            return denial

        decision = await self._trust_composer.evaluate(
            request.capability,
            executor_policy_fn=executor_policy_fn,
        )
        if not decision.allowed:
            denial = DelegationDenial(
                request_id=request.request_id,
                reason=decision.deny_reason or "executor policy denied",
            )
            self._audit("incoming_denied", request_id=request.request_id, reason=denial.reason)
            return denial

        # Regression 1: if executor policy requires review, seek supervisor approval first
        if decision.requires_executor_approval:
            approved = await self._seek_approval(
                request_id=request.request_id,
                capability=request.capability,
                side="executor",
            )
            if not approved:
                denial = DelegationDenial(
                    request_id=request.request_id,
                    reason="executor approval required but denied or no supervisor configured",
                )
                self._audit("incoming_denied", request_id=request.request_id, reason=denial.reason)
                return denial

        delegation_id = str(uuid.uuid4())
        now = time.time()
        expires_at = now + request.ttl_seconds

        grant = DelegationGrant(
            delegation_id=delegation_id,
            request_id=request.request_id,
            executor_id=self._robot_id,
            capability=request.capability,
            expires_at=expires_at,
        )

        inbound = ActiveDelegation(
            delegation_id=delegation_id,
            requester_id=request.requester_id,
            executor_id=self._robot_id,
            capability=request.capability,
            trust_level=request.trust_level,
            started_at=now,
            expires_at=expires_at,
        )

        # Persist trust relation for the granted delegation
        relation = TrustRelation(
            relation_id=str(uuid.uuid4()),
            requester_id=request.requester_id,
            executor_id=self._robot_id,
            level=request.trust_level,
            allowed_capabilities=frozenset({request.capability}),
            established_at=now,
            expires_at=expires_at,
        )

        async with self._lock:
            self._active[delegation_id] = inbound
        await self._trust_store.add(relation)

        self._audit("incoming_granted", delegation_id=delegation_id, capability=request.capability)
        return grant

    # ------------------------------------------------------------------
    # Lifecycle helpers
    # ------------------------------------------------------------------

    async def revoke(self, delegation_id: str) -> None:
        """Revoke an active delegation (outbound or inbound)."""
        async with self._lock:
            existing = self._active.get(delegation_id)
            if existing is None:
                return
            revoked = ActiveDelegation(
                delegation_id=existing.delegation_id,
                requester_id=existing.requester_id,
                executor_id=existing.executor_id,
                capability=existing.capability,
                trust_level=existing.trust_level,
                started_at=existing.started_at,
                expires_at=existing.expires_at,
                status=DelegationStatus.REVOKING,
            )
            self._active[delegation_id] = revoked
        self._audit("revoked", delegation_id=delegation_id)

    async def active_delegations(self) -> list[ActiveDelegation]:
        """Return a snapshot of all tracked delegations."""
        async with self._lock:
            return list(self._active.values())

    async def check_expired(self) -> list[str]:
        """Check and expire stale delegations. Returns list of expired IDs."""
        now = time.time()
        expired: list[str] = []
        async with self._lock:
            for did, delegation in list(self._active.items()):
                if delegation.expires_at < now:
                    expired_record = ActiveDelegation(
                        delegation_id=delegation.delegation_id,
                        requester_id=delegation.requester_id,
                        executor_id=delegation.executor_id,
                        capability=delegation.capability,
                        trust_level=delegation.trust_level,
                        started_at=delegation.started_at,
                        expires_at=delegation.expires_at,
                        status=DelegationStatus.EXPIRED,
                    )
                    self._active[did] = expired_record
                    expired.append(did)
        if expired:
            self._audit("expired", delegation_ids=expired)
        return expired

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    async def _seek_approval(self, request_id: str, capability: str, side: str) -> bool:
        """Request supervisor approval for a review-required delegation.

        Returns True if approved, False if denied or no supervisor configured.
        If no supervisor is set, the delegation is denied (approval required but unconfigured).
        """
        if self._supervisor is None:
            return False

        if not hasattr(self._supervisor, "submit_approval"):
            return False

        approval_request = FleetApprovalRequest(
            request_id=str(uuid.uuid4()),
            request_type=FleetApprovalType.DELEGATION,
            priority=AlertPriority.NORMAL,
            requesting_robot_id=self._robot_id,
            description=(
                f"Delegation approval required ({side}-side) "
                f"for capability '{capability}' (request_id={request_id})"
            ),
        )
        try:
            response = await self._supervisor.submit_approval(approval_request)
            return bool(response.approved)
        except Exception:  # noqa: BLE001
            return False

    def _audit(self, event: str, **kwargs: Any) -> None:
        """Emit an audit log entry if a logger is configured."""
        if self._audit_logger is not None:
            self._audit_logger(event, **kwargs)

"""Tests for DelegationManager and DelegationHandle.

15+ test cases covering:
- request_capability → grant / denial (requester deny / executor deny)
- handle_incoming_request → grant + TrustRelation / denial + reason
- revoke → delegation removed / status updated
- active_delegations → list snapshot
- check_expired → expired delegations cleaned up
- DelegationHandle.invoke → result
- DelegationHandle.is_expired
- DelegationHandle.revoke
- concurrent requests → no race conditions
- audit logging
- TTL enforcement
- ActiveDelegation frozen (immutability)
"""

from __future__ import annotations

import asyncio
import time
from typing import Any
from unittest.mock import MagicMock

import pytest

from aeros.fleet.comms import InProcessTransport
from aeros.fleet.delegation import DelegationHandle, DelegationManager
from aeros.fleet.trust import TrustPolicyComposer, TrustStore
from aeros.fleet.types import (
    ActiveDelegation,
    DelegationDenial,
    DelegationExpiredError,
    DelegationGrant,
    DelegationRequest,
    DelegationStatus,
    TrustLevel,
)

# ---------------------------------------------------------------------------
# Helper to create DelegationRequest with requester_policy_passed=True
# (simulates a request that went through the normal policy evaluation path)
# ---------------------------------------------------------------------------


def _make_request(
    request_id: str,
    requester_id: str = "robot-a",
    executor_id: str = "robot-b",
    capability: str = "grasp",
    ttl_seconds: float = 300.0,
    requester_policy_passed: bool = True,
) -> DelegationRequest:
    """Factory for DelegationRequest with sensible defaults for executor-side tests."""
    return DelegationRequest(
        request_id=request_id,
        requester_id=requester_id,
        executor_id=executor_id,
        capability=capability,
        ttl_seconds=ttl_seconds,
        timestamp=str(time.time()),
        requester_policy_passed=requester_policy_passed,
    )


# ---------------------------------------------------------------------------
# Policy helpers
# ---------------------------------------------------------------------------


async def allow_policy(cap: str) -> str:  # noqa: ARG001
    """Always allow."""
    return "allow"


async def deny_policy(cap: str) -> str:  # noqa: ARG001
    """Always deny."""
    return "deny"


async def review_policy(cap: str) -> str:  # noqa: ARG001
    """Require review."""
    return "require_review"


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture()
def transport() -> InProcessTransport:
    """Shared in-process transport for all tests."""
    return InProcessTransport()


@pytest.fixture()
def trust_composer() -> TrustPolicyComposer:
    """Default trust policy composer."""
    return TrustPolicyComposer()


@pytest.fixture()
def trust_store() -> TrustStore:
    """Async in-memory trust store."""
    return TrustStore()


def _make_manager(
    robot_id: str,
    transport: InProcessTransport,
    trust_composer: TrustPolicyComposer,
    trust_store: TrustStore,
    audit_logger: Any = None,
) -> DelegationManager:
    """Factory for DelegationManager with standard defaults."""
    return DelegationManager(
        robot_id=robot_id,
        transport=transport,
        trust_composer=trust_composer,
        trust_store=trust_store,
        audit_logger=audit_logger,
    )


class _FakeNode:
    """Stub node for InProcessTransport that routes to a DelegationManager."""

    def __init__(self, manager: DelegationManager) -> None:
        self._manager = manager
        self._executor_policy = allow_policy

    def set_executor_policy(self, policy: Any) -> None:
        self._executor_policy = policy

    async def handle_delegation_request(
        self, request: DelegationRequest
    ) -> DelegationGrant | DelegationDenial:
        return await self._manager.handle_incoming_request(
            request, executor_policy_fn=self._executor_policy
        )


# ---------------------------------------------------------------------------
# Test: request_capability → DelegationGrant (both allow)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_request_capability_grant(
    transport: InProcessTransport,
    trust_composer: TrustPolicyComposer,
    trust_store: TrustStore,
) -> None:
    """When both requester and executor policies allow, a grant is returned."""
    requester = _make_manager("robot-a", transport, trust_composer, trust_store)
    executor_mgr = _make_manager("robot-b", transport, trust_composer, trust_store)
    node = _FakeNode(executor_mgr)
    transport.register_node("robot-b", node)

    result = await requester.request_capability(
        executor_id="robot-b",
        capability="grasp",
        requester_policy_fn=allow_policy,
        executor_policy_fn=allow_policy,
    )

    assert isinstance(result, DelegationGrant)
    assert result.capability == "grasp"
    assert result.executor_id == "robot-b"


# ---------------------------------------------------------------------------
# Test: request_capability → DelegationDenial (requester deny)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_request_capability_requester_deny(
    transport: InProcessTransport,
    trust_composer: TrustPolicyComposer,
    trust_store: TrustStore,
) -> None:
    """When the requester policy denies, return DelegationDenial before sending."""
    requester = _make_manager("robot-a", transport, trust_composer, trust_store)

    result = await requester.request_capability(
        executor_id="robot-b",
        capability="move",
        requester_policy_fn=deny_policy,
        executor_policy_fn=allow_policy,
    )

    assert isinstance(result, DelegationDenial)
    assert "denied" in result.reason


# ---------------------------------------------------------------------------
# Test: request_capability → DelegationDenial (executor deny)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_request_capability_executor_deny(
    transport: InProcessTransport,
    trust_composer: TrustPolicyComposer,
    trust_store: TrustStore,
) -> None:
    """When the executor policy denies, the composed decision returns denial."""
    requester = _make_manager("robot-a", transport, trust_composer, trust_store)

    result = await requester.request_capability(
        executor_id="robot-b",
        capability="move",
        requester_policy_fn=allow_policy,
        executor_policy_fn=deny_policy,
    )

    assert isinstance(result, DelegationDenial)
    assert "denied" in result.reason


# ---------------------------------------------------------------------------
# Test: handle_incoming_request → grant + TrustRelation stored
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_handle_incoming_request_grant_stores_trust_relation(
    transport: InProcessTransport,
    trust_composer: TrustPolicyComposer,
    trust_store: TrustStore,
) -> None:
    """On grant, a TrustRelation is persisted in the TrustStore."""
    executor_mgr = _make_manager("robot-b", transport, trust_composer, trust_store)
    request = DelegationRequest(
        request_id="req-1",
        requester_id="robot-a",
        executor_id="robot-b",
        capability="sense",
        trust_level=TrustLevel.TASK,
        ttl_seconds=60.0,
        timestamp=str(time.time()),
        requester_policy_passed=True,
    )

    result = await executor_mgr.handle_incoming_request(request, executor_policy_fn=allow_policy)

    assert isinstance(result, DelegationGrant)
    assert result.capability == "sense"

    # TrustRelation should be stored
    all_relations = await trust_store.list_all()
    assert len(all_relations) == 1
    rel = all_relations[0]
    assert rel.requester_id == "robot-a"
    assert rel.executor_id == "robot-b"
    assert "sense" in rel.allowed_capabilities


# ---------------------------------------------------------------------------
# Test: handle_incoming_request → denial + reason
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_handle_incoming_request_denial_with_reason(
    transport: InProcessTransport,
    trust_composer: TrustPolicyComposer,
    trust_store: TrustStore,
) -> None:
    """When executor policy denies, DelegationDenial is returned with a reason."""
    executor_mgr = _make_manager("robot-b", transport, trust_composer, trust_store)
    request = DelegationRequest(
        request_id="req-2",
        requester_id="robot-a",
        executor_id="robot-b",
        capability="restricted_op",
        ttl_seconds=60.0,
        timestamp=str(time.time()),
        requester_policy_passed=True,
    )

    result = await executor_mgr.handle_incoming_request(request, executor_policy_fn=deny_policy)

    assert isinstance(result, DelegationDenial)
    assert result.request_id == "req-2"
    assert result.reason  # non-empty reason

    # No TrustRelation should be stored on denial
    all_relations = await trust_store.list_all()
    assert len(all_relations) == 0


# ---------------------------------------------------------------------------
# Test: revoke → delegation status updated
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_revoke_updates_delegation_status(
    transport: InProcessTransport,
    trust_composer: TrustPolicyComposer,
    trust_store: TrustStore,
) -> None:
    """After revoke(), the delegation status is REVOKING."""
    executor_mgr = _make_manager("robot-b", transport, trust_composer, trust_store)
    request = DelegationRequest(
        request_id="req-3",
        requester_id="robot-a",
        executor_id="robot-b",
        capability="grasp",
        ttl_seconds=300.0,
        timestamp=str(time.time()),
        requester_policy_passed=True,
    )
    grant = await executor_mgr.handle_incoming_request(request, executor_policy_fn=allow_policy)
    assert isinstance(grant, DelegationGrant)

    await executor_mgr.revoke(grant.delegation_id)

    delegations = await executor_mgr.active_delegations()
    assert any(
        d.delegation_id == grant.delegation_id and d.status == DelegationStatus.REVOKING
        for d in delegations
    )


# ---------------------------------------------------------------------------
# Test: revoke on unknown id → no error
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_revoke_unknown_id_is_noop(
    transport: InProcessTransport,
    trust_composer: TrustPolicyComposer,
    trust_store: TrustStore,
) -> None:
    """Revoking an unknown delegation_id should not raise."""
    mgr = _make_manager("robot-a", transport, trust_composer, trust_store)
    await mgr.revoke("nonexistent-id")  # should not raise


# ---------------------------------------------------------------------------
# Test: active_delegations → list
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_active_delegations_returns_list(
    transport: InProcessTransport,
    trust_composer: TrustPolicyComposer,
    trust_store: TrustStore,
) -> None:
    """active_delegations() returns all tracked delegations."""
    executor_mgr = _make_manager("robot-b", transport, trust_composer, trust_store)

    # Initially empty
    assert await executor_mgr.active_delegations() == []

    for i in range(3):
        request = DelegationRequest(
            request_id=f"req-{i}",
            requester_id="robot-a",
            executor_id="robot-b",
            capability=f"cap-{i}",
            ttl_seconds=300.0,
            timestamp=str(time.time()),
            requester_policy_passed=True,
        )
        await executor_mgr.handle_incoming_request(request, executor_policy_fn=allow_policy)

    delegations = await executor_mgr.active_delegations()
    assert len(delegations) == 3


# ---------------------------------------------------------------------------
# Test: check_expired → expired delegations cleaned
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_check_expired_marks_stale_delegations(
    transport: InProcessTransport,
    trust_composer: TrustPolicyComposer,
    trust_store: TrustStore,
) -> None:
    """check_expired() marks TTL-exceeded delegations as EXPIRED and returns their IDs."""
    executor_mgr = _make_manager("robot-b", transport, trust_composer, trust_store)

    # Create a delegation that expires immediately
    request = DelegationRequest(
        request_id="req-exp",
        requester_id="robot-a",
        executor_id="robot-b",
        capability="old_cap",
        ttl_seconds=0.001,  # near-zero TTL
        timestamp=str(time.time()),
        requester_policy_passed=True,
    )
    grant = await executor_mgr.handle_incoming_request(request, executor_policy_fn=allow_policy)
    assert isinstance(grant, DelegationGrant)

    # Brief pause to let TTL expire
    await asyncio.sleep(0.01)

    expired_ids = await executor_mgr.check_expired()
    assert grant.delegation_id in expired_ids

    # Delegation should now have EXPIRED status
    delegations = await executor_mgr.active_delegations()
    expired_d = next(d for d in delegations if d.delegation_id == grant.delegation_id)
    assert expired_d.status == DelegationStatus.EXPIRED


# ---------------------------------------------------------------------------
# Test: check_expired → non-expired delegations untouched
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_check_expired_leaves_active_delegations(
    transport: InProcessTransport,
    trust_composer: TrustPolicyComposer,
    trust_store: TrustStore,
) -> None:
    """check_expired() does not mark active delegations."""
    executor_mgr = _make_manager("robot-b", transport, trust_composer, trust_store)
    request = DelegationRequest(
        request_id="req-fresh",
        requester_id="robot-a",
        executor_id="robot-b",
        capability="fresh_cap",
        ttl_seconds=300.0,
        timestamp=str(time.time()),
        requester_policy_passed=True,
    )
    await executor_mgr.handle_incoming_request(request, executor_policy_fn=allow_policy)

    expired_ids = await executor_mgr.check_expired()
    assert expired_ids == []


# ---------------------------------------------------------------------------
# Test: DelegationHandle.invoke → result
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_delegation_handle_invoke_returns_result(
    transport: InProcessTransport,
    trust_composer: TrustPolicyComposer,
    trust_store: TrustStore,
) -> None:
    """DelegationHandle.invoke returns a dict containing the args."""
    mgr = _make_manager("robot-a", transport, trust_composer, trust_store)
    grant = DelegationGrant(
        delegation_id="del-1",
        request_id="req-1",
        executor_id="robot-b",
        capability="grasp",
        expires_at=time.time() + 300.0,
    )
    handle = DelegationHandle(grant=grant, manager=mgr)

    result = await handle.invoke({"force": "0.5N"})

    assert "delegation_id" in result
    assert result["capability"] == "grasp"
    assert result["force"] == "0.5N"


# ---------------------------------------------------------------------------
# Test: DelegationHandle.is_expired
# ---------------------------------------------------------------------------


def test_delegation_handle_is_expired_after_ttl() -> None:
    """is_expired returns True when expires_at is in the past."""
    grant = DelegationGrant(
        delegation_id="del-2",
        request_id="req-2",
        executor_id="robot-b",
        capability="move",
        expires_at=time.time() - 1.0,  # already expired
    )
    mgr_mock = MagicMock()
    handle = DelegationHandle(grant=grant, manager=mgr_mock)
    assert handle.is_expired is True


def test_delegation_handle_is_not_expired_within_ttl() -> None:
    """is_expired returns False when expires_at is in the future."""
    grant = DelegationGrant(
        delegation_id="del-3",
        request_id="req-3",
        executor_id="robot-b",
        capability="sense",
        expires_at=time.time() + 300.0,
    )
    mgr_mock = MagicMock()
    handle = DelegationHandle(grant=grant, manager=mgr_mock)
    assert handle.is_expired is False


# ---------------------------------------------------------------------------
# Test: DelegationHandle expired → DelegationExpiredError
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_delegation_handle_invoke_raises_on_expired() -> None:
    """invoke() raises DelegationExpiredError when the grant has expired."""
    grant = DelegationGrant(
        delegation_id="del-4",
        request_id="req-4",
        executor_id="robot-b",
        capability="lift",
        expires_at=time.time() - 1.0,
    )
    mgr_mock = MagicMock()
    handle = DelegationHandle(grant=grant, manager=mgr_mock)

    with pytest.raises(DelegationExpiredError):
        await handle.invoke({})


# ---------------------------------------------------------------------------
# Test: DelegationHandle.revoke → delegation revoked
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_delegation_handle_revoke_calls_manager(
    transport: InProcessTransport,
    trust_composer: TrustPolicyComposer,
    trust_store: TrustStore,
) -> None:
    """DelegationHandle.revoke() delegates to DelegationManager.revoke()."""
    executor_mgr = _make_manager("robot-b", transport, trust_composer, trust_store)
    request = DelegationRequest(
        request_id="req-rev",
        requester_id="robot-a",
        executor_id="robot-b",
        capability="pour",
        ttl_seconds=300.0,
        timestamp=str(time.time()),
        requester_policy_passed=True,
    )
    grant = await executor_mgr.handle_incoming_request(request, executor_policy_fn=allow_policy)
    assert isinstance(grant, DelegationGrant)

    handle = DelegationHandle(grant=grant, manager=executor_mgr)
    await handle.revoke()

    delegations = await executor_mgr.active_delegations()
    assert any(
        d.delegation_id == grant.delegation_id and d.status == DelegationStatus.REVOKING
        for d in delegations
    )


# ---------------------------------------------------------------------------
# Test: concurrent requests → no race
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_concurrent_requests_no_race(
    transport: InProcessTransport,
    trust_composer: TrustPolicyComposer,
    trust_store: TrustStore,
) -> None:
    """Multiple concurrent handle_incoming_request calls produce distinct grants."""
    executor_mgr = _make_manager("robot-b", transport, trust_composer, trust_store)

    async def _request(n: int) -> DelegationGrant | DelegationDenial:
        req = DelegationRequest(
            request_id=f"req-concurrent-{n}",
            requester_id="robot-a",
            executor_id="robot-b",
            capability=f"cap-{n}",
            ttl_seconds=300.0,
            timestamp=str(time.time()),
            requester_policy_passed=True,
        )
        return await executor_mgr.handle_incoming_request(req, executor_policy_fn=allow_policy)

    results = await asyncio.gather(*[_request(i) for i in range(10)])

    grants = [r for r in results if isinstance(r, DelegationGrant)]
    assert len(grants) == 10

    # All delegation IDs should be unique
    ids = {g.delegation_id for g in grants}
    assert len(ids) == 10

    delegations = await executor_mgr.active_delegations()
    assert len(delegations) == 10


# ---------------------------------------------------------------------------
# Test: audit logged
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_audit_logger_called_on_grant(
    transport: InProcessTransport,
    trust_composer: TrustPolicyComposer,
    trust_store: TrustStore,
) -> None:
    """Audit logger is invoked when a request is handled (granted)."""
    audit_calls: list[tuple[str, dict[str, Any]]] = []

    def _logger(event: str, **kwargs: Any) -> None:
        audit_calls.append((event, kwargs))

    executor_mgr = _make_manager("robot-b", transport, trust_composer, trust_store, _logger)
    request = DelegationRequest(
        request_id="req-audit",
        requester_id="robot-a",
        executor_id="robot-b",
        capability="audit_cap",
        ttl_seconds=60.0,
        timestamp=str(time.time()),
        requester_policy_passed=True,
    )

    await executor_mgr.handle_incoming_request(request, executor_policy_fn=allow_policy)

    events = [e for e, _ in audit_calls]
    assert "incoming_granted" in events


@pytest.mark.asyncio
async def test_audit_logger_called_on_denial(
    transport: InProcessTransport,
    trust_composer: TrustPolicyComposer,
    trust_store: TrustStore,
) -> None:
    """Audit logger is invoked when a request is denied."""
    audit_calls: list[tuple[str, dict[str, Any]]] = []

    def _logger(event: str, **kwargs: Any) -> None:
        audit_calls.append((event, kwargs))

    executor_mgr = _make_manager("robot-b", transport, trust_composer, trust_store, _logger)
    request = DelegationRequest(
        request_id="req-audit-deny",
        requester_id="robot-a",
        executor_id="robot-b",
        capability="deny_cap",
        ttl_seconds=60.0,
        timestamp=str(time.time()),
        requester_policy_passed=True,
    )

    await executor_mgr.handle_incoming_request(request, executor_policy_fn=deny_policy)

    events = [e for e, _ in audit_calls]
    assert "incoming_denied" in events


# ---------------------------------------------------------------------------
# Test: TTL enforcement — grant expires at correct time
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_ttl_enforcement_grant_expires_at_correct_time(
    transport: InProcessTransport,
    trust_composer: TrustPolicyComposer,
    trust_store: TrustStore,
) -> None:
    """The grant's expires_at reflects the requested TTL accurately."""
    executor_mgr = _make_manager("robot-b", transport, trust_composer, trust_store)
    ttl = 120.0
    before = time.time()
    request = DelegationRequest(
        request_id="req-ttl",
        requester_id="robot-a",
        executor_id="robot-b",
        capability="timed_cap",
        ttl_seconds=ttl,
        timestamp=str(before),
        requester_policy_passed=True,
    )

    grant = await executor_mgr.handle_incoming_request(request, executor_policy_fn=allow_policy)
    after = time.time()

    assert isinstance(grant, DelegationGrant)
    # expires_at should be within [before+ttl, after+ttl]
    assert before + ttl <= grant.expires_at <= after + ttl


# ---------------------------------------------------------------------------
# Test: ActiveDelegation is frozen (immutable)
# ---------------------------------------------------------------------------


def test_active_delegation_is_frozen() -> None:
    """ActiveDelegation is a frozen dataclass — mutation raises FrozenInstanceError."""
    delegation = ActiveDelegation(
        delegation_id="del-frozen",
        requester_id="robot-a",
        executor_id="robot-b",
        capability="op",
        started_at=time.time(),
        expires_at=time.time() + 300.0,
    )

    with pytest.raises(AttributeError):
        delegation.capability = "mutated"  # type: ignore[misc]


# ---------------------------------------------------------------------------
# Regression tests — require_review must block immediate grant
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_require_review_requester_side_blocks_grant_without_supervisor(
    transport: InProcessTransport,
    trust_composer: TrustPolicyComposer,
    trust_store: TrustStore,
) -> None:
    """When requester policy returns require_review and no supervisor, grant is denied."""
    requester = _make_manager("robot-a", transport, trust_composer, trust_store)
    executor_mgr = _make_manager("robot-b", transport, trust_composer, trust_store)
    node = _FakeNode(executor_mgr)
    transport.register_node("robot-b", node)

    # Both allow at executor, but requester requires review; no supervisor → denied
    result = await requester.request_capability(
        executor_id="robot-b",
        capability="critical_op",
        requester_policy_fn=review_policy,
        executor_policy_fn=allow_policy,
    )

    assert isinstance(result, DelegationDenial)
    assert "approval" in result.reason.lower()


@pytest.mark.asyncio
async def test_require_review_executor_side_blocks_grant_without_supervisor(
    transport: InProcessTransport,
    trust_composer: TrustPolicyComposer,
    trust_store: TrustStore,
) -> None:
    """When executor policy requires review and no supervisor, incoming grant is denied."""
    executor_mgr = _make_manager("robot-b", transport, trust_composer, trust_store)
    request = DelegationRequest(
        request_id="req-review-exec",
        requester_id="robot-a",
        executor_id="robot-b",
        capability="restricted_cap",
        ttl_seconds=60.0,
        timestamp=str(time.time()),
        requester_policy_passed=True,
    )

    # Executor policy requires review but no supervisor → denied
    result = await executor_mgr.handle_incoming_request(request, executor_policy_fn=review_policy)

    assert isinstance(result, DelegationDenial)
    assert "approval" in result.reason.lower()


@pytest.mark.asyncio
async def test_require_review_requester_side_grants_with_supervisor_approval(
    transport: InProcessTransport,
    trust_composer: TrustPolicyComposer,
    trust_store: TrustStore,
) -> None:
    """When supervisor approves a require_review request, the delegation is granted."""
    from aeros.fleet.supervision import ApprovalQueue, FleetSupervisor

    queue = ApprovalQueue()
    supervisor = FleetSupervisor(approval_queue=queue)

    # Create requester with supervisor configured
    requester = DelegationManager(
        robot_id="robot-a",
        transport=transport,
        trust_composer=trust_composer,
        trust_store=trust_store,
        supervisor=supervisor,
    )
    executor_mgr = _make_manager("robot-b", transport, trust_composer, trust_store)
    node = _FakeNode(executor_mgr)
    transport.register_node("robot-b", node)

    async def auto_approve() -> None:
        """Wait then approve the pending request."""
        await asyncio.sleep(0.02)
        pending = await supervisor.pending_requests()
        for req in pending:
            await supervisor.approve(req.request_id, human_id="h1")

    approve_task = asyncio.create_task(auto_approve())

    result = await requester.request_capability(
        executor_id="robot-b",
        capability="sensitive_op",
        requester_policy_fn=review_policy,
        executor_policy_fn=allow_policy,
    )

    await approve_task
    assert isinstance(result, DelegationGrant)
    assert result.capability == "sensitive_op"


# ---------------------------------------------------------------------------
# Regression test — requester_policy_passed=False must be rejected
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_raw_transport_bypass_rejected_when_policy_not_passed(
    transport: InProcessTransport,
    trust_composer: TrustPolicyComposer,
    trust_store: TrustStore,
) -> None:
    """A DelegationRequest without requester_policy_passed=True is rejected by the executor.

    This prevents policy bypass via direct transport calls that skip request_capability().
    """
    executor_mgr = _make_manager("robot-b", transport, trust_composer, trust_store)

    # Craft a request as an attacker would: missing requester_policy_passed=True
    raw_request = DelegationRequest(
        request_id="bypass-attempt",
        requester_id="attacker",
        executor_id="robot-b",
        capability="restricted_op",
        ttl_seconds=300.0,
        timestamp=str(time.time()),
        # requester_policy_passed defaults to False — simulates bypass attempt
    )

    result = await executor_mgr.handle_incoming_request(
        raw_request, executor_policy_fn=allow_policy
    )

    assert isinstance(result, DelegationDenial)
    assert "requester policy" in result.reason.lower()

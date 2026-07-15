"""Trust management for fleet-level delegation.

TrustPolicyComposer evaluates whether a delegation is allowed by combining
the requester's outbound policy and the executor's inbound policy (dual
approval).  TrustStore persists TrustRelations in memory with async access.
"""

from __future__ import annotations

import asyncio
import time
import uuid
from collections.abc import Callable, Coroutine
from typing import Any

from aeros.fleet.interfaces import ITrustStore
from aeros.fleet.types import (
    ComposedPolicyDecision,
    DelegationRequest,
    TrustLevel,
    TrustRelation,
)

# A policy callable: async (capability: str) -> str  ("allow" | "deny" | "require_review")
PolicyFn = Callable[[str], Coroutine[Any, Any, str]]

# A synchronous policy callable: (request) → ComposedPolicyDecision
TrustPolicy = Callable[[DelegationRequest], ComposedPolicyDecision]

# Valid policy outcomes
_ALLOW = "allow"
_DENY = "deny"
_REQUIRE_REVIEW = "require_review"


class TrustPolicyComposer:
    """Evaluates both requester and executor policies for delegation.

    Both sides must allow for delegation to proceed.
    If either requires review, the corresponding approval flag is set.
    """

    async def evaluate(
        self,
        capability: str,
        requester_policy_fn: PolicyFn | None = None,
        executor_policy_fn: PolicyFn | None = None,
    ) -> ComposedPolicyDecision:
        """Compose two policy decisions.

        policy_fn signature: async (capability: str) -> str  ("allow" | "deny" | "require_review")
        If policy_fn is None, defaults to "allow".
        """
        # Evaluate requester policy; None means open/allow
        req_result = (
            await requester_policy_fn(capability) if requester_policy_fn is not None else _ALLOW
        )
        exec_result = (
            await executor_policy_fn(capability) if executor_policy_fn is not None else _ALLOW
        )

        # Either side denying is an immediate rejection
        if req_result == _DENY and exec_result == _DENY:
            return ComposedPolicyDecision(
                allowed=False,
                deny_reason="requester denied and executor denied",
            )
        if req_result == _DENY:
            return ComposedPolicyDecision(
                allowed=False,
                deny_reason="requester denied",
            )
        if exec_result == _DENY:
            return ComposedPolicyDecision(
                allowed=False,
                deny_reason="executor denied",
            )

        # Both allow (possibly with review requirements)
        return ComposedPolicyDecision(
            allowed=True,
            requires_requester_approval=(req_result == _REQUIRE_REVIEW),
            requires_executor_approval=(exec_result == _REQUIRE_REVIEW),
        )


class TrustStore:
    """In-memory store for TrustRelation records."""

    def __init__(self) -> None:
        self._relations: dict[str, TrustRelation] = {}
        self._lock = asyncio.Lock()

    async def add(self, relation: TrustRelation) -> None:
        """Persist (upsert) a TrustRelation by relation_id."""
        async with self._lock:
            self._relations[relation.relation_id] = relation

    async def get(self, relation_id: str) -> TrustRelation | None:
        """Return TrustRelation by ID, or None if not found."""
        async with self._lock:
            return self._relations.get(relation_id)

    async def revoke(self, relation_id: str) -> TrustRelation | None:
        """Mark a trust relation as revoked; return the updated record or None."""
        async with self._lock:
            existing = self._relations.get(relation_id)
            if existing is None:
                return None
            # Immutable update — produce a new frozen record
            revoked = TrustRelation(
                relation_id=existing.relation_id,
                requester_id=existing.requester_id,
                executor_id=existing.executor_id,
                level=existing.level,
                allowed_capabilities=existing.allowed_capabilities,
                established_at=existing.established_at,
                expires_at=existing.expires_at,
                is_revoked=True,
            )
            self._relations[relation_id] = revoked
            return revoked

    async def find_active(
        self,
        requester_id: str,
        executor_id: str,
    ) -> list[TrustRelation]:
        """Find non-revoked, non-expired relations between two robots."""
        now = time.time()
        async with self._lock:
            return [
                r
                for r in self._relations.values()
                if r.requester_id == requester_id
                and r.executor_id == executor_id
                and not r.is_revoked
                and (r.expires_at is None or r.expires_at > now)
            ]

    async def purge_expired(self) -> int:
        """Remove expired relations and return the count removed."""
        now = time.time()
        async with self._lock:
            expired_ids = [
                rid
                for rid, r in self._relations.items()
                if r.expires_at is not None and r.expires_at <= now
            ]
            for rid in expired_ids:
                del self._relations[rid]
            return len(expired_ids)

    async def list_all(self) -> list[TrustRelation]:
        """Return all relations regardless of state."""
        async with self._lock:
            return list(self._relations.values())


# ---------------------------------------------------------------------------
# Legacy synchronous components (retained for backward compatibility)
# ---------------------------------------------------------------------------


class TrustPolicyComposerSync:
    """Synchronous composer for backward compatibility.

    Combines requester and executor trust policies into a single decision.
    """

    def __init__(
        self,
        requester_policy: TrustPolicy | None = None,
        executor_policy: TrustPolicy | None = None,
    ) -> None:
        self._requester_policy = requester_policy
        self._executor_policy = executor_policy

    def evaluate(self, request: DelegationRequest) -> ComposedPolicyDecision:
        """Compose requester and executor policies for the given request."""
        req_decision = (
            self._requester_policy(request)
            if self._requester_policy is not None
            else ComposedPolicyDecision(allowed=True)
        )
        if not req_decision.allowed:
            return req_decision

        exec_decision = (
            self._executor_policy(request)
            if self._executor_policy is not None
            else ComposedPolicyDecision(allowed=True)
        )
        if not exec_decision.allowed:
            return exec_decision

        return ComposedPolicyDecision(
            allowed=True,
            requires_requester_approval=(
                req_decision.requires_requester_approval
                or exec_decision.requires_requester_approval
            ),
            requires_executor_approval=(
                req_decision.requires_executor_approval or exec_decision.requires_executor_approval
            ),
        )

    def with_requester_policy(self, policy: TrustPolicy) -> TrustPolicyComposerSync:
        """Return a new composer with the requester policy replaced."""
        return TrustPolicyComposerSync(
            requester_policy=policy,
            executor_policy=self._executor_policy,
        )

    def with_executor_policy(self, policy: TrustPolicy) -> TrustPolicyComposerSync:
        """Return a new composer with the executor policy replaced."""
        return TrustPolicyComposerSync(
            requester_policy=self._requester_policy,
            executor_policy=policy,
        )


class InMemoryTrustStore(ITrustStore):
    """In-memory TrustStore for development and testing.

    Production deployments should swap in a persistent store (e.g., SQLite).
    """

    def __init__(self) -> None:
        self._relations: dict[str, TrustRelation] = {}

    def save(self, relation: TrustRelation) -> None:
        """Persist (upsert) a TrustRelation."""
        self._relations[relation.relation_id] = relation

    def load(self, relation_id: str) -> TrustRelation | None:
        """Load a TrustRelation by ID, or None if not found."""
        return self._relations.get(relation_id)

    def revoke(self, relation_id: str) -> None:
        """Mark a trust relation as revoked by replacing it with is_revoked=True."""
        existing = self._relations.get(relation_id)
        if existing is None:
            return
        revoked = TrustRelation(
            relation_id=existing.relation_id,
            requester_id=existing.requester_id,
            executor_id=existing.executor_id,
            level=existing.level,
            allowed_capabilities=existing.allowed_capabilities,
            established_at=existing.established_at,
            expires_at=existing.expires_at,
            is_revoked=True,
        )
        self._relations[relation_id] = revoked

    def relations_for(self, robot_id: str) -> tuple[TrustRelation, ...]:
        """Return all non-revoked trust relations where robot_id is requester or executor."""
        return tuple(
            r
            for r in self._relations.values()
            if not r.is_revoked and (r.requester_id == robot_id or r.executor_id == robot_id)
        )


class TrustStoreFacade:
    """High-level façade over ITrustStore with convenience methods.

    Wraps an ITrustStore backend and adds relation creation and expiry checks.
    """

    def __init__(self, backend: ITrustStore | None = None) -> None:
        self._backend: ITrustStore = backend if backend is not None else InMemoryTrustStore()

    def establish(
        self,
        requester_id: str,
        executor_id: str,
        level: TrustLevel,
        allowed_capabilities: frozenset[str] = frozenset(),
        ttl_seconds: float | None = None,
    ) -> TrustRelation:
        """Create and persist a new TrustRelation between two robots."""
        now = time.time()
        expires_at = (now + ttl_seconds) if ttl_seconds is not None else None
        relation = TrustRelation(
            relation_id=str(uuid.uuid4()),
            requester_id=requester_id,
            executor_id=executor_id,
            level=level,
            allowed_capabilities=allowed_capabilities,
            established_at=now,
            expires_at=expires_at,
        )
        self._backend.save(relation)
        return relation

    def revoke(self, relation_id: str) -> None:
        """Revoke a trust relation by ID."""
        self._backend.revoke(relation_id)

    def is_valid(self, relation: TrustRelation) -> bool:
        """Return True if the relation is active and not expired."""
        if relation.is_revoked:
            return False
        if relation.expires_at is not None and time.time() > relation.expires_at:
            return False
        return True

    def relations_for(self, robot_id: str) -> tuple[TrustRelation, ...]:
        """Return all valid (non-revoked) relations involving robot_id."""
        return self._backend.relations_for(robot_id)

"""Tests for TrustPolicyComposer, TrustStore, and TrustLevel.

Covers 18+ test cases spanning:
- TrustPolicyComposer async evaluate logic
- TrustStore async CRUD and concurrency
- TrustLevel ordering
- TrustRelation immutability
"""

from __future__ import annotations

import asyncio
import dataclasses
import time

import pytest

from aeros.fleet.trust import TrustPolicyComposer, TrustStore
from aeros.fleet.types import TrustLevel, TrustRelation

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_relation(
    relation_id: str = "r1",
    requester_id: str = "robot-a",
    executor_id: str = "robot-b",
    level: TrustLevel = TrustLevel.CAPABILITY,
    expires_at: float | None = None,
    is_revoked: bool = False,
) -> TrustRelation:
    """Factory for TrustRelation with sensible defaults."""
    return TrustRelation(
        relation_id=relation_id,
        requester_id=requester_id,
        executor_id=executor_id,
        level=level,
        established_at=time.time(),
        expires_at=expires_at,
        is_revoked=is_revoked,
    )


async def _allow(capability: str) -> str:  # noqa: ARG001
    return "allow"


async def _deny(capability: str) -> str:  # noqa: ARG001
    return "deny"


async def _require_review(capability: str) -> str:  # noqa: ARG001
    return "require_review"


# ---------------------------------------------------------------------------
# TrustPolicyComposer tests
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_both_allow_returns_allowed() -> None:
    """Both policies allowing should yield allowed=True with no approval flags."""
    composer = TrustPolicyComposer()
    result = await composer.evaluate("move", _allow, _allow)
    assert result.allowed is True
    assert result.requires_requester_approval is False
    assert result.requires_executor_approval is False
    assert result.deny_reason is None


@pytest.mark.asyncio
async def test_requester_deny_returns_not_allowed() -> None:
    """Requester denying should yield allowed=False with 'requester' in deny_reason."""
    composer = TrustPolicyComposer()
    result = await composer.evaluate("move", _deny, _allow)
    assert result.allowed is False
    assert result.deny_reason is not None
    assert "requester" in result.deny_reason


@pytest.mark.asyncio
async def test_executor_deny_returns_not_allowed() -> None:
    """Executor denying should yield allowed=False with 'executor' in deny_reason."""
    composer = TrustPolicyComposer()
    result = await composer.evaluate("move", _allow, _deny)
    assert result.allowed is False
    assert result.deny_reason is not None
    assert "executor" in result.deny_reason


@pytest.mark.asyncio
async def test_requester_require_review_sets_flag() -> None:
    """Requester requiring review should set requires_requester_approval=True."""
    composer = TrustPolicyComposer()
    result = await composer.evaluate("move", _require_review, _allow)
    assert result.allowed is True
    assert result.requires_requester_approval is True
    assert result.requires_executor_approval is False


@pytest.mark.asyncio
async def test_executor_require_review_sets_flag() -> None:
    """Executor requiring review should set requires_executor_approval=True."""
    composer = TrustPolicyComposer()
    result = await composer.evaluate("move", _allow, _require_review)
    assert result.allowed is True
    assert result.requires_requester_approval is False
    assert result.requires_executor_approval is True


@pytest.mark.asyncio
async def test_both_require_review_sets_both_flags() -> None:
    """Both sides requiring review should set both approval flags."""
    composer = TrustPolicyComposer()
    result = await composer.evaluate("move", _require_review, _require_review)
    assert result.allowed is True
    assert result.requires_requester_approval is True
    assert result.requires_executor_approval is True


@pytest.mark.asyncio
async def test_both_deny_returns_not_allowed() -> None:
    """Both sides denying should yield allowed=False."""
    composer = TrustPolicyComposer()
    result = await composer.evaluate("move", _deny, _deny)
    assert result.allowed is False
    assert result.deny_reason is not None


@pytest.mark.asyncio
async def test_none_policy_defaults_to_allow() -> None:
    """None policy_fn should default to allow on both sides."""
    composer = TrustPolicyComposer()
    result = await composer.evaluate("move", None, None)
    assert result.allowed is True
    assert result.requires_requester_approval is False
    assert result.requires_executor_approval is False


@pytest.mark.asyncio
async def test_none_requester_with_executor_deny() -> None:
    """None requester + executor deny should yield denied."""
    composer = TrustPolicyComposer()
    result = await composer.evaluate("move", None, _deny)
    assert result.allowed is False


@pytest.mark.asyncio
async def test_capability_string_passed_to_policy() -> None:
    """The capability string must be forwarded to the policy function."""
    received: list[str] = []

    async def capture_policy(cap: str) -> str:
        received.append(cap)
        return "allow"

    composer = TrustPolicyComposer()
    await composer.evaluate("navigate", capture_policy, None)
    assert received == ["navigate"]


# ---------------------------------------------------------------------------
# TrustStore tests
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_store_add_and_get() -> None:
    """Adding a relation and getting it back by ID should return the same record."""
    store = TrustStore()
    rel = _make_relation()
    await store.add(rel)
    result = await store.get(rel.relation_id)
    assert result == rel


@pytest.mark.asyncio
async def test_store_get_nonexistent_returns_none() -> None:
    """Getting a non-existent ID should return None."""
    store = TrustStore()
    assert await store.get("no-such-id") is None


@pytest.mark.asyncio
async def test_store_revoke_sets_is_revoked() -> None:
    """Revoking a relation should return a record with is_revoked=True."""
    store = TrustStore()
    rel = _make_relation()
    await store.add(rel)
    revoked = await store.revoke(rel.relation_id)
    assert revoked is not None
    assert revoked.is_revoked is True
    # Verify the store returns the updated record
    stored = await store.get(rel.relation_id)
    assert stored is not None
    assert stored.is_revoked is True


@pytest.mark.asyncio
async def test_store_revoke_nonexistent_returns_none() -> None:
    """Revoking a non-existent ID should return None."""
    store = TrustStore()
    result = await store.revoke("ghost-id")
    assert result is None


@pytest.mark.asyncio
async def test_find_active_excludes_revoked() -> None:
    """find_active should not return revoked relations."""
    store = TrustStore()
    rel = _make_relation()
    await store.add(rel)
    await store.revoke(rel.relation_id)
    active = await store.find_active("robot-a", "robot-b")
    assert len(active) == 0


@pytest.mark.asyncio
async def test_find_active_excludes_expired() -> None:
    """find_active should not return relations past their expires_at."""
    store = TrustStore()
    expired_rel = _make_relation(expires_at=time.time() - 1.0)  # already expired
    await store.add(expired_rel)
    active = await store.find_active("robot-a", "robot-b")
    assert len(active) == 0


@pytest.mark.asyncio
async def test_find_active_returns_valid_relations() -> None:
    """find_active should return non-revoked, non-expired relations."""
    store = TrustStore()
    valid_rel = _make_relation(expires_at=time.time() + 3600.0)
    await store.add(valid_rel)
    active = await store.find_active("robot-a", "robot-b")
    assert len(active) == 1
    assert active[0] == valid_rel


@pytest.mark.asyncio
async def test_purge_expired_removes_and_returns_count() -> None:
    """purge_expired should remove expired entries and return the correct count."""
    store = TrustStore()
    expired = _make_relation(relation_id="exp", expires_at=time.time() - 1.0)
    active = _make_relation(relation_id="act", expires_at=time.time() + 3600.0)
    await store.add(expired)
    await store.add(active)

    count = await store.purge_expired()

    assert count == 1
    assert await store.get("exp") is None
    assert await store.get("act") is not None


@pytest.mark.asyncio
async def test_list_all_returns_all_relations() -> None:
    """list_all should return every stored relation regardless of state."""
    store = TrustStore()
    rel1 = _make_relation(relation_id="r1")
    rel2 = _make_relation(relation_id="r2", is_revoked=True)
    await store.add(rel1)
    await store.add(rel2)
    # manually revoke r2 to have actual revoked record
    await store.revoke("r2")

    all_rels = await store.list_all()
    ids = {r.relation_id for r in all_rels}
    assert "r1" in ids
    assert "r2" in ids


@pytest.mark.asyncio
async def test_concurrent_add_no_race_condition() -> None:
    """Concurrent adds should all persist without data loss."""
    store = TrustStore()

    async def add_relation(idx: int) -> None:
        rel = _make_relation(relation_id=f"rel-{idx}")
        await store.add(rel)

    await asyncio.gather(*[add_relation(i) for i in range(50)])

    all_rels = await store.list_all()
    assert len(all_rels) == 50


# ---------------------------------------------------------------------------
# TrustRelation immutability test
# ---------------------------------------------------------------------------


def test_trust_relation_is_frozen() -> None:
    """TrustRelation must be a frozen dataclass — mutation should raise FrozenInstanceError."""
    rel = _make_relation()
    with pytest.raises((dataclasses.FrozenInstanceError, AttributeError)):
        rel.is_revoked = True  # type: ignore[misc]


# ---------------------------------------------------------------------------
# TrustLevel ordering test
# ---------------------------------------------------------------------------


def test_trust_level_ordering() -> None:
    """CAPABILITY < TASK < SESSION < PERSISTENT by enum value."""
    assert TrustLevel.CAPABILITY.value < TrustLevel.TASK.value
    assert TrustLevel.TASK.value < TrustLevel.SESSION.value
    assert TrustLevel.SESSION.value < TrustLevel.PERSISTENT.value

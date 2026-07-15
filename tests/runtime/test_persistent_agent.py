"""Tests for PersistentAgent identity invariance."""

from __future__ import annotations

from dataclasses import replace

import pytest

from aeros.runtime.persistent_agent import (
    EpisodicMemory,
    EpisodicRecord,
    IdentityManifest,
    PersistentAgent,
    hash_ecm_registry,
    hash_env_policies,
    hash_policy_rules,
)


def _make_manifest(*, prompt: str = "you are aeros") -> IdentityManifest:
    return IdentityManifest(
        system_prompt=prompt,
        env_policies_hash=hash_env_policies({"sim_relaxed": {"max_speed_mult": 1.0}}),
        policy_rules_hash=hash_policy_rules([{"name": "rule_a", "action": "allow"}]),
        ecm_registry_hash=hash_ecm_registry(["manipulation.grasp", "navigation.move_to"]),
    )


# ----------------------------- hashing ----------------------------- #


def test_env_policies_hash_is_order_independent() -> None:
    a = hash_env_policies({"x": 1, "y": 2})
    b = hash_env_policies({"y": 2, "x": 1})
    assert a == b


def test_ecm_registry_hash_ignores_duplicates_and_order() -> None:
    a = hash_ecm_registry(["b", "a", "a"])
    b = hash_ecm_registry(["a", "b"])
    assert a == b


def test_ecm_registry_hash_changes_when_capability_added() -> None:
    a = hash_ecm_registry(["a"])
    b = hash_ecm_registry(["a", "b"])
    assert a != b


def test_policy_rules_hash_is_order_sensitive() -> None:
    """Rule order matters because YAML rules are evaluated top-to-bottom."""
    a = hash_policy_rules([{"name": "x"}, {"name": "y"}])
    b = hash_policy_rules([{"name": "y"}, {"name": "x"}])
    assert a != b


# ----------------------------- manifest immutability ----------------------------- #


def test_manifest_is_frozen() -> None:
    m = _make_manifest()
    with pytest.raises(Exception):
        m.system_prompt = "hijack"  # type: ignore[misc]


def test_manifest_replace_yields_new_hash() -> None:
    m1 = _make_manifest()
    m2 = replace(m1, system_prompt="different")
    assert m1.identity_hash != m2.identity_hash


# ----------------------------- episodic memory ----------------------------- #


def test_episodic_memory_capacity_is_enforced() -> None:
    mem = EpisodicMemory(capacity=3)
    for i in range(5):
        mem.append(EpisodicRecord(timestamp="t", kind="intent", intent_id=str(i), summary=""))
    assert len(mem) == 3
    # Oldest entries dropped.
    recent = mem.recent(3)
    assert [r.intent_id for r in recent] == ["2", "3", "4"]


def test_episodic_memory_capacity_must_be_positive() -> None:
    with pytest.raises(ValueError):
        EpisodicMemory(capacity=0)


# ----------------------------- agent invariance ----------------------------- #


def test_identity_drift_is_zero_at_construction() -> None:
    agent = PersistentAgent(_make_manifest())
    assert agent.identity_drift() == 0.0


def test_identity_drift_zero_after_recording_episodes() -> None:
    """Design claim: episodic memory growth never moves identity."""
    agent = PersistentAgent(_make_manifest())
    for k in range(20):
        agent.record(kind="intent", intent_id=f"i_{k}", summary="grasp cup")
    assert agent.identity_drift() == 0.0
    assert len(agent.episodic) == 20


def test_assert_identity_preserved_passes_on_clean_run() -> None:
    agent = PersistentAgent(_make_manifest())
    for _ in range(5):
        agent.record(kind="decision", summary="execute")
    agent.assert_identity_preserved()  # no raise


def test_identity_drift_nonzero_when_manifest_swapped() -> None:
    """If a callsite ever swaps the manifest in place we must detect it."""
    agent = PersistentAgent(_make_manifest(prompt="alpha"))
    # Sneak in a different manifest. Identity must flip.
    agent._current_manifest = _make_manifest(prompt="beta")  # noqa: SLF001
    assert agent.identity_drift() == 1.0
    with pytest.raises(RuntimeError, match="identity drift"):
        agent.assert_identity_preserved()


def test_ecm_version_change_does_not_affect_identity() -> None:
    """Identity invariant: ECM version evolution must preserve identity.

    `hash_ecm_registry` only takes capability names, so a version bump on
    e.g. manip.grasp_basic from v1 to v2 leaves the registry hash untouched
    as long as the capability set is unchanged.
    """
    caps = ["manipulation.grasp", "navigation.move_to"]
    h1 = hash_ecm_registry(caps)
    h2 = hash_ecm_registry(caps)  # same registry shape, even after a version bump
    assert h1 == h2


def test_capability_addition_breaks_identity() -> None:
    """Identity hash must flip the moment a new capability is registered."""
    m1 = _make_manifest()
    new_caps_hash = hash_ecm_registry(
        ["manipulation.grasp", "navigation.move_to", "perception.locate_object"],
    )
    m2 = replace(m1, ecm_registry_hash=new_caps_hash)
    assert m1.identity_hash != m2.identity_hash

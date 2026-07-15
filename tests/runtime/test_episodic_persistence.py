"""SQLite-backed EpisodicMemory regression tests (memory Layer 1, the AEROS design).

These tests pin the Layer 1 invariants:

  * append + close + reopen recovers records (no more bridge-restart amnesia).
  * capacity is enforced even when row count overshoots, by FIFO pruning.
  * multiple identity_hash partitions in one DB never see each other's rows.
  * the default ~/.aeros/episodic.db path auto-creates its parent directory.
  * identity_hash is byte-equal across a restart-shaped lifecycle, AND the
    most recent records survive that restart in order.
  * db_path=None preserves the historical in-process list behaviour.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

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


def _record(i: int) -> EpisodicRecord:
    return EpisodicRecord(
        timestamp=f"2026-05-01T00:00:{i:02d}+00:00",
        kind="intent",
        intent_id=f"i_{i}",
        summary=f"event {i}",
        payload={"i": i},
    )


# ---------------------------------------------------------------------- #
# 1. append → close → reopen recovers the same records (the demo claim). #
# ---------------------------------------------------------------------- #


def test_append_close_reopen_recovers_records(tmp_path: Path) -> None:
    db_path = tmp_path / "episodic.db"
    identity = "robot-a-hash"

    mem = EpisodicMemory(capacity=100, db_path=db_path, identity_hash=identity)
    try:
        for i in range(10):
            mem.append(_record(i))
        assert len(mem) == 10
    finally:
        mem.close()

    reopened = EpisodicMemory(capacity=100, db_path=db_path, identity_hash=identity)
    try:
        assert len(reopened) == 10
        recovered = reopened.recent(10)
        assert [r.intent_id for r in recovered] == [f"i_{i}" for i in range(10)]
        # Payload round-trips through JSON intact.
        assert recovered[-1].payload == {"i": 9}
    finally:
        reopened.close()


# ---------------------------------------------------------------------- #
# 2. Capacity enforcement: oldest rows pruned when count > capacity.     #
# ---------------------------------------------------------------------- #


def test_capacity_enforced_via_pruning(tmp_path: Path) -> None:
    db_path = tmp_path / "episodic.db"
    capacity = 1_000
    overshoot = 10
    mem = EpisodicMemory(capacity=capacity, db_path=db_path, identity_hash="robot-a")
    try:
        for i in range(capacity + overshoot):
            mem.append(_record(i))
        # Final count is exactly capacity; oldest `overshoot` rows pruned.
        assert len(mem) == capacity
        recent = mem.recent(5)
        assert [r.intent_id for r in recent] == [
            f"i_{capacity + overshoot - 5 + j}" for j in range(5)
        ]
    finally:
        mem.close()


# ---------------------------------------------------------------------- #
# 3. Multi-robot partition: same DB, two identity_hashes, no leakage.    #
# ---------------------------------------------------------------------- #


def test_multi_robot_partition_by_identity_hash(tmp_path: Path) -> None:
    db_path = tmp_path / "episodic.db"
    a = EpisodicMemory(capacity=100, db_path=db_path, identity_hash="robot-A")
    b = EpisodicMemory(capacity=100, db_path=db_path, identity_hash="robot-B")
    try:
        for i in range(5):
            a.append(_record(i))
        for j in range(100, 105):
            b.append(_record(j))

        recovered_a = a.recent(10)
        recovered_b = b.recent(10)

        assert len(recovered_a) == 5
        assert len(recovered_b) == 5
        assert {r.intent_id for r in recovered_a} == {f"i_{i}" for i in range(5)}
        assert {r.intent_id for r in recovered_b} == {f"i_{j}" for j in range(100, 105)}
    finally:
        a.close()
        b.close()


# ---------------------------------------------------------------------- #
# 4. Default db path auto-creates the parent directory.                  #
# ---------------------------------------------------------------------- #


def test_default_db_path_creates_directory(tmp_path: Path) -> None:
    nested = tmp_path / ".aeros" / "subdir" / "episodic.db"
    assert not nested.parent.exists()
    mem = EpisodicMemory(capacity=10, db_path=nested, identity_hash="x")
    try:
        assert nested.parent.is_dir()
        assert nested.exists()
        mem.append(_record(0))
        assert len(mem) == 1
    finally:
        mem.close()


# ---------------------------------------------------------------------- #
# 5. identity_hash byte-equal across persistence-shaped lifecycle, AND   #
#    the last 10 records appear after the "restart" in order.            #
# ---------------------------------------------------------------------- #


def test_identity_hash_invariant_across_persistence(tmp_path: Path) -> None:
    db_path = tmp_path / "episodic.db"
    manifest = _make_manifest()

    agent = PersistentAgent(manifest, episodic_capacity=2_000, episodic_db=db_path)
    initial_hash = agent.identity_hash
    try:
        for i in range(1_000):
            agent.record(kind="intent", intent_id=f"i_{i}", summary=f"e{i}")
        assert agent.identity_drift() == 0.0
    finally:
        agent.close()

    # "Bridge restart": rebuild PersistentAgent with the same manifest and
    # the same DB file. Identity hash must be byte-equal AND the last 10
    # episodic records must be the last 10 we appended.
    restarted = PersistentAgent(manifest, episodic_capacity=2_000, episodic_db=db_path)
    try:
        assert restarted.identity_hash == initial_hash
        assert restarted.identity_drift() == 0.0
        last10 = restarted.episodic.recent(10)
        assert [r.intent_id for r in last10] == [f"i_{i}" for i in range(990, 1000)]
        # Identity manifest itself unchanged: changing it would surface as drift.
        restarted.assert_identity_preserved()
    finally:
        restarted.close()


def test_identity_hash_unchanged_when_capability_set_unchanged(tmp_path: Path) -> None:
    """Sanity guard for the proof above: only manifest fields drive the hash.

    SQLite-backed episodic content is *not* a manifest field, so even
    aggressive churn of episodic rows on disk leaves the hash byte-equal.
    """
    db_path = tmp_path / "episodic.db"
    manifest = _make_manifest()

    agent = PersistentAgent(manifest, episodic_capacity=50, episodic_db=db_path)
    try:
        h_before = agent.identity_hash
        for i in range(500):  # forces ~450 prunes
            agent.record(kind="exec", intent_id=str(i), summary="x")
        h_after = agent.identity_hash
        assert h_before == h_after
        # And a manifest change still flips the hash, so the guard isn't trivial.
        flipped = replace(
            manifest,
            ecm_registry_hash=hash_ecm_registry(
                ["manipulation.grasp", "navigation.move_to", "perception.locate_object"],
            ),
        )
        assert flipped.identity_hash != h_after
    finally:
        agent.close()


# ---------------------------------------------------------------------- #
# 6. db_path=None falls back to the historical in-process list behavior. #
# ---------------------------------------------------------------------- #


def test_in_memory_fallback_when_db_path_none() -> None:
    mem = EpisodicMemory(capacity=3)  # default db_path=None
    for i in range(5):
        mem.append(_record(i))
    # FIFO eviction kept the last 3.
    assert len(mem) == 3
    recent = mem.recent(3)
    assert [r.intent_id for r in recent] == ["i_2", "i_3", "i_4"]
    # close() on an in-memory buffer is a documented no-op.
    mem.close()
    mem.close()


def test_in_memory_fallback_no_files_created(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Belt-and-braces: db_path=None must not touch the disk."""
    monkeypatch.chdir(tmp_path)
    mem = EpisodicMemory(capacity=5, db_path=None, identity_hash="x")
    mem.append(_record(0))
    # No SQLite file leaked into cwd.
    assert list(tmp_path.iterdir()) == []
    mem.close()

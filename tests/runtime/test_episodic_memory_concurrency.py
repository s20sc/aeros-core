"""Regression: EpisodicMemory thread safety.

The bug: ``append()`` does check-then-del when the buffer overflows, and
``recent()`` iterates ``_records``. Without locking, a concurrent reader
can observe truncated state mid-del, or two parallel appends can race
the eviction and end up dropping the wrong tail. The fix wraps both
methods (in both list-mode and SQLite-mode) under a per-instance
``threading.Lock``.

Also pins the identity-hash invariant (the identity-hash invariant): the new locking
must not flip ``IdentityManifest.identity_hash`` — adding a lock is a
purely runtime concern and identity inputs are unchanged.
"""

from __future__ import annotations

import threading
from dataclasses import replace

from aeros.runtime.persistent_agent import (
    EpisodicMemory,
    EpisodicRecord,
    IdentityManifest,
    hash_ecm_registry,
    hash_env_policies,
    hash_policy_rules,
)


def _record(i: int) -> EpisodicRecord:
    return EpisodicRecord(
        timestamp=f"t-{i:04d}",
        kind="intent",
        intent_id=str(i),
        summary="",
    )


def _make_manifest() -> IdentityManifest:
    return IdentityManifest(
        system_prompt="aeros",
        env_policies_hash=hash_env_policies({"a": 1}),
        policy_rules_hash=hash_policy_rules([{"r": 1}]),
        ecm_registry_hash=hash_ecm_registry(["manipulation.grasp"]),
    )


def test_episodic_memory_append_and_recent_under_thread_contention() -> None:
    """1000 concurrent appends + 100 concurrent recent(10) reads — no crashes.

    Without the lock this raises in CPython under contention because
    ``recent()`` iterates ``_records`` while ``append()`` deletes the
    front of the list to enforce capacity.
    """
    mem = EpisodicMemory(capacity=200)

    n_appends = 1000
    n_readers_per_pass = 100

    errors: list[BaseException] = []
    snapshots: list[tuple[EpisodicRecord, ...]] = []
    snapshots_lock = threading.Lock()

    def writer(start: int) -> None:
        try:
            for i in range(start, start + 100):
                mem.append(_record(i))
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    def reader() -> None:
        try:
            for _ in range(20):
                snap = mem.recent(10)
                with snapshots_lock:
                    snapshots.append(snap)
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    threads: list[threading.Thread] = []
    for w in range(0, n_appends, 100):
        threads.append(threading.Thread(target=writer, args=(w,)))
    for _ in range(n_readers_per_pass):
        threads.append(threading.Thread(target=reader))

    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert errors == [], f"unexpected exceptions: {errors!r}"
    # Capacity invariant must hold even under contention.
    assert len(mem) <= 200
    # Every snapshot was either empty (read before any write landed) or
    # of size <= 10 with valid EpisodicRecord entries.
    for snap in snapshots:
        assert len(snap) <= 10
        for record in snap:
            assert isinstance(record, EpisodicRecord)
            assert record.kind == "intent"
    # At least one full-size snapshot landed somewhere along the way.
    assert any(len(snap) == 10 for snap in snapshots)


def test_episodic_memory_lock_does_not_affect_identity_hash() -> None:
    """is a runtime-only fix; identity inputs stay byte-stable.

    Per the identity-hash invariant the lock-acquire path must not perturb the identity
    hash. Compute the hash at construction, hammer the memory with
    concurrent writes, then re-derive the manifest from the same inputs
    — bytes match. The check is structural (no `replace()` would change
    the hash either) but the test pins it explicitly so a future
    refactor that accidentally folds the lock into the manifest gets
    caught.
    """
    manifest = _make_manifest()
    pre_hash = manifest.identity_hash

    mem = EpisodicMemory(capacity=50)
    threads = [threading.Thread(target=lambda i=i: mem.append(_record(i))) for i in range(200)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    post_manifest = _make_manifest()
    assert post_manifest.identity_hash == pre_hash
    # Sanity: ``replace()`` of a non-input field cannot exist (frozen
    # dataclass), but a mistakenly-added lock attribute would surface
    # via dataclass equality. The frozen dataclass is structurally equal
    # to a freshly constructed one.
    assert replace(manifest) == post_manifest

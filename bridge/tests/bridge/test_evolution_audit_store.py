"""SQLite-backed EvolutionAuditStore.

The audit chain is structural — losing it on a process restart would
erase the historical evidence of which version was active when. This
sidecar gives the chain restart durability while the in-memory list
remains the hot read path.
"""

from __future__ import annotations

import threading
from pathlib import Path

import pytest

from bridge.app.store import EvolutionAuditStore


def _entry(action: str = "upgrade", to_version: str = "1.1.0", **overrides) -> dict:
    base = {
        "timestamp": "2026-05-01T00:00:00+00:00",
        "action": action,
        "capability": "manipulation.grasp",
        "from_version": "1.0.0",
        "to_version": to_version,
        "reason": "test",
    }
    base.update(overrides)
    return base


@pytest.fixture
def store(tmp_path: Path) -> EvolutionAuditStore:
    s = EvolutionAuditStore(tmp_path / "evolution_audit.db")
    yield s
    s.close()


def test_append_then_all_returns_chronological(store: EvolutionAuditStore) -> None:
    store.append(_entry(to_version="1.1.0"))
    store.append(_entry(to_version="1.2.0"))
    store.append(_entry(to_version="1.3.0"))
    rows = store.all()
    assert [r["to_version"] for r in rows] == ["1.1.0", "1.2.0", "1.3.0"]


def test_all_is_empty_for_fresh_store(store: EvolutionAuditStore) -> None:
    assert store.all() == []
    assert store.count() == 0


def test_count_reflects_appends(store: EvolutionAuditStore) -> None:
    for i in range(5):
        store.append(_entry(to_version=f"1.{i}.0"))
    assert store.count() == 5


def test_recent_returns_most_recent_oldest_first(store: EvolutionAuditStore) -> None:
    """recent(n) is what the lifespan rehydrate path calls — it must
    return oldest-first so the in-memory list ordering matches the
    historical append-only behaviour the GET endpoint expects."""
    for i in range(5):
        store.append(_entry(to_version=f"1.{i}.0"))
    rows = store.recent(3)
    assert [r["to_version"] for r in rows] == ["1.2.0", "1.3.0", "1.4.0"]


def test_recent_n_zero_returns_empty(store: EvolutionAuditStore) -> None:
    store.append(_entry())
    assert store.recent(0) == []
    assert store.recent(-1) == []


def test_prune_to_capacity_drops_oldest(store: EvolutionAuditStore) -> None:
    for i in range(20):
        store.append(_entry(to_version=f"1.{i}.0"))
    deleted = store.prune_to_capacity(5)
    assert deleted == 15
    assert store.count() == 5
    rows = store.all()
    assert [r["to_version"] for r in rows] == [f"1.{i}.0" for i in range(15, 20)]


def test_prune_to_capacity_is_noop_under_cap(store: EvolutionAuditStore) -> None:
    for i in range(3):
        store.append(_entry(to_version=f"1.{i}.0"))
    assert store.prune_to_capacity(10) == 0
    assert store.count() == 3


def test_prune_to_capacity_rejects_invalid_max(store: EvolutionAuditStore) -> None:
    with pytest.raises(ValueError):
        store.prune_to_capacity(0)


def test_persists_across_reopen(tmp_path: Path) -> None:
    db_path = tmp_path / "evolution_audit.db"
    store_a = EvolutionAuditStore(db_path)
    store_a.append(_entry(to_version="1.5.0", reason="upgrade after soak"))
    store_a.close()

    store_b = EvolutionAuditStore(db_path)
    try:
        rows = store_b.all()
        assert len(rows) == 1
        assert rows[0]["to_version"] == "1.5.0"
        assert rows[0]["reason"] == "upgrade after soak"
    finally:
        store_b.close()


def test_handles_null_from_version_and_reason(store: EvolutionAuditStore) -> None:
    """A 'register' action has from_version=None and reason can also
    be missing/None — the store must round-trip those without
    coercing them to the string 'None'."""
    entry = _entry(action="register", from_version=None, reason=None)
    store.append(entry)
    rows = store.all()
    assert rows[0]["from_version"] is None
    assert rows[0]["reason"] is None


def test_concurrent_appends_serialise(store: EvolutionAuditStore) -> None:
    n_writers = 10
    per_writer = 25
    errors: list[BaseException] = []

    def writer(idx: int) -> None:
        try:
            for j in range(per_writer):
                store.append(_entry(to_version=f"{idx}.{j}.0"))
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [threading.Thread(target=writer, args=(i,)) for i in range(n_writers)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert errors == [], f"unexpected exceptions: {errors!r}"
    assert store.count() == n_writers * per_writer


def test_path_property_exposes_db_path(tmp_path: Path) -> None:
    db_path = tmp_path / "x.db"
    store = EvolutionAuditStore(db_path)
    try:
        assert store.path == str(db_path)
    finally:
        store.close()


def test_creates_parent_directory(tmp_path: Path) -> None:
    nested = tmp_path / "deep" / "nested" / "audit.db"
    store = EvolutionAuditStore(nested)
    try:
        store.append(_entry())
        assert nested.exists()
    finally:
        store.close()

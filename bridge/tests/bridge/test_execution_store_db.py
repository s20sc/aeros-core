"""SQLite-backed ExecutionStore.

The store is a sidecar to the in-memory dict: every write site in
routes.py mirrors the just-inserted record so the durable copy
survives an in-memory FIFO eviction or a process restart. These tests
cover the surface that the bridge actually uses.
"""

from __future__ import annotations

import json
import threading
from pathlib import Path

import pytest

from bridge.app.store import ExecutionStore


def _intent_record(capability: str = "manipulation.grasp", status: str = "done") -> dict:
    return {
        "status": status,
        "intent": {
            "intent_id": "intent-1",
            "proposed_skills": [{"skill_id": capability}],
            "timestamp": "2026-05-01T00:00:00+00:00",
        },
        "effective_intent": {
            "intent_id": "intent-1",
            "proposed_skills": [{"skill_id": capability}],
            "timestamp": "2026-05-01T00:00:00+00:00",
        },
        "decision": {
            "final_verdict": "execute",
            "timestamp": "2026-05-01T00:00:01+00:00",
        },
        "execution_result": {"success": True, "trace": []},
    }


@pytest.fixture
def store(tmp_path: Path) -> ExecutionStore:
    s = ExecutionStore(tmp_path / "executions.db")
    yield s
    s.close()


def test_put_then_get_roundtrips(store: ExecutionStore) -> None:
    record = _intent_record()
    store.put("e-1", record)
    fetched = store.get("e-1")
    assert fetched == record


def test_get_returns_none_for_unknown_id(store: ExecutionStore) -> None:
    assert store.get("nope") is None


def test_put_is_idempotent_for_same_id(store: ExecutionStore) -> None:
    """The override flow re-puts the same execution_id with mutated
    status; UPSERT must keep the row at the same rowid (FIFO order
    must not jump on a status update)."""
    store.put("e-1", _intent_record(status="done"))
    store.put("e-2", _intent_record(status="done"))
    store.put("e-1", _intent_record(status="overridden:approve"))
    assert store.count() == 2
    assert store.get("e-1")["status"] == "overridden:approve"
    # e-1 stays in front because rowid is preserved by ON CONFLICT.
    recent = store.recent(2)
    assert [eid for eid, _ in recent] == ["e-1", "e-2"]


def test_count_reflects_inserts(store: ExecutionStore) -> None:
    assert store.count() == 0
    for i in range(7):
        store.put(f"e-{i}", _intent_record())
    assert store.count() == 7


def test_delete_removes_row(store: ExecutionStore) -> None:
    store.put("e-1", _intent_record())
    assert store.delete("e-1") is True
    assert store.get("e-1") is None
    assert store.delete("e-1") is False


def test_recent_returns_oldest_first_for_rehydrate(store: ExecutionStore) -> None:
    """The lifespan rehydrate path inserts into a Python dict in the
    order recent() returns; that order must be oldest-first so the
    dict's natural FIFO ordering is chronological."""
    for i in range(5):
        store.put(f"e-{i}", _intent_record())
    pairs = store.recent(3)
    # Most-recent 3, oldest first → e-2, e-3, e-4.
    assert [eid for eid, _ in pairs] == ["e-2", "e-3", "e-4"]


def test_recent_n_zero_or_negative_returns_empty(store: ExecutionStore) -> None:
    store.put("e-1", _intent_record())
    assert store.recent(0) == []
    assert store.recent(-5) == []


def test_query_since_filters_by_capability_and_time(store: ExecutionStore) -> None:
    """The canary metrics provider uses query_since to walk recent
    intents for one capability after the canary-start timestamp."""
    grasp_old = _intent_record("manipulation.grasp")
    grasp_old["decision"]["timestamp"] = "2026-04-01T00:00:00+00:00"
    grasp_old["effective_intent"]["timestamp"] = "2026-04-01T00:00:00+00:00"
    grasp_new = _intent_record("manipulation.grasp")
    grasp_new["decision"]["timestamp"] = "2026-05-15T00:00:00+00:00"
    grasp_new["effective_intent"]["timestamp"] = "2026-05-15T00:00:00+00:00"
    place_new = _intent_record("manipulation.place")
    place_new["decision"]["timestamp"] = "2026-05-15T00:00:00+00:00"
    place_new["effective_intent"]["timestamp"] = "2026-05-15T00:00:00+00:00"

    store.put("old", grasp_old)
    store.put("new", grasp_new)
    store.put("place", place_new)

    rows = store.query_since("manipulation.grasp", "2026-05-01T00:00:00+00:00")
    assert len(rows) == 1
    assert rows[0]["decision"]["timestamp"] == "2026-05-15T00:00:00+00:00"


def test_prune_to_capacity_drops_oldest(store: ExecutionStore) -> None:
    for i in range(20):
        store.put(f"e-{i:02d}", _intent_record())
    deleted = store.prune_to_capacity(5)
    assert deleted == 15
    assert store.count() == 5
    pairs = store.recent(5)
    # Oldest 15 dropped → e-15..e-19 remain.
    assert [eid for eid, _ in pairs] == ["e-15", "e-16", "e-17", "e-18", "e-19"]


def test_prune_to_capacity_is_noop_under_cap(store: ExecutionStore) -> None:
    for i in range(3):
        store.put(f"e-{i}", _intent_record())
    assert store.prune_to_capacity(10) == 0
    assert store.count() == 3


def test_prune_to_capacity_rejects_invalid_max(store: ExecutionStore) -> None:
    with pytest.raises(ValueError):
        store.prune_to_capacity(0)


def test_overrides_kind_records(store: ExecutionStore) -> None:
    """Operator-override / perturbation / recovery records carry no
    decision or effective_intent — verify those round-trip too."""
    record = {
        "kind": "operator_override",
        "action": "emergency_stop",
        "actor": "human_operator",
        "audit_id": "audit-1",
        "trace": [{"event_type": "emergency_stop"}],
        "created_at": "2026-05-02T10:00:00+00:00",
    }
    store.put("ovr-1", record)
    fetched = store.get("ovr-1")
    assert fetched == record


def test_persists_across_reopen(tmp_path: Path) -> None:
    """The sidecar's restart-durability claim: write, close, reopen,
    record is still there. This is the bit that distinguishes the durable
    sidecar from the in-memory store."""
    db_path = tmp_path / "executions.db"
    store_a = ExecutionStore(db_path)
    store_a.put("e-1", _intent_record())
    store_a.close()

    store_b = ExecutionStore(db_path)
    try:
        assert store_b.get("e-1") == _intent_record()
        assert store_b.count() == 1
    finally:
        store_b.close()


def test_concurrent_writes_serialise_safely(store: ExecutionStore) -> None:
    """Multiple writer threads + a reader: SQLite + the store's lock
    must produce a consistent count and never crash."""
    n_writers = 20
    per_writer = 25
    errors: list[BaseException] = []

    def writer(idx: int) -> None:
        try:
            for j in range(per_writer):
                store.put(f"w{idx}-{j}", _intent_record())
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    def reader() -> None:
        try:
            for _ in range(50):
                _ = store.recent(10)
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    threads: list[threading.Thread] = [
        threading.Thread(target=writer, args=(i,)) for i in range(n_writers)
    ]
    threads.append(threading.Thread(target=reader))

    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert errors == [], f"unexpected exceptions: {errors!r}"
    assert store.count() == n_writers * per_writer


def test_record_with_non_dict_skill_does_not_crash(store: ExecutionStore) -> None:
    """The capability-extraction path should tolerate malformed
    proposed_skills entries (other tests have produced those shapes)
    rather than crashing the persist path."""
    record = {
        "status": "done",
        "intent": {
            "proposed_skills": ["not-a-dict", {"capability": "manipulation.grasp"}],
        },
        "effective_intent": {"proposed_skills": ["only-string"]},
        "decision": {},
        "execution_result": None,
    }
    store.put("e-mal", record)
    assert store.get("e-mal") == record


def test_record_serialisation_handles_non_jsonable_fallback(store: ExecutionStore) -> None:
    """JSON dump uses default=str so types like datetime that are not
    natively serialisable still persist (as strings) rather than
    breaking the write."""
    from datetime import UTC, datetime

    record = {
        "status": "done",
        "intent": {"proposed_skills": [{"skill_id": "manipulation.grasp"}]},
        "effective_intent": {"proposed_skills": [{"skill_id": "manipulation.grasp"}]},
        "decision": {"timestamp": datetime(2026, 5, 1, tzinfo=UTC)},
        "execution_result": None,
    }
    store.put("e-dt", record)
    fetched = store.get("e-dt")
    assert fetched is not None
    # Datetime value comes back as an ISO string under default=str.
    assert isinstance(fetched["decision"]["timestamp"], str)
    assert "2026-05-01" in fetched["decision"]["timestamp"]


def test_path_property_exposes_db_path(tmp_path: Path) -> None:
    db_path = tmp_path / "x.db"
    store = ExecutionStore(db_path)
    try:
        assert store.path == str(db_path)
    finally:
        store.close()


def test_creates_parent_directory(tmp_path: Path) -> None:
    """ExecutionStore must auto-create the parent dir; first-run on a
    fresh host (no ~/.aeros yet) should not blow up the lifespan."""
    nested = tmp_path / "deep" / "nested" / "executions.db"
    store = ExecutionStore(nested)
    try:
        store.put("e-1", _intent_record())
        assert nested.exists()
    finally:
        store.close()


def test_stored_json_is_sorted_for_stable_diffs(store: ExecutionStore) -> None:
    """sort_keys=True keeps record_json deterministic so byte diffs of
    the SQLite file across runs are minimal."""
    store.put("e-1", _intent_record())
    raw = store._conn.execute(  # noqa: SLF001 — test peeks at internals
        "SELECT record_json FROM executions WHERE execution_id = ?",
        ("e-1",),
    ).fetchone()[0]
    parsed = json.loads(raw)
    # If we re-serialise with sort_keys=True it's byte-identical.
    assert json.dumps(parsed, sort_keys=True) == raw

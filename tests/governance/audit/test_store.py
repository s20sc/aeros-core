"""Tests for AuditStore (SQLite-backed persistence)."""

from __future__ import annotations

import sqlite3
import tempfile
import time
from pathlib import Path

import pytest

from aeros.governance.audit import AuditStore
from aeros.governance.types import AuditEntry, Severity


def _make_entry(
    id: str = "id-1",
    event_type: str = "policy_decision",
    source: str = "rule_A",
    severity: Severity = Severity.INFO,
    timestamp: str = "2024-01-01T00:00:00+00:00",
    trace_id: str = "",
    action: str = "fly",
    decision: str = "allow",
) -> AuditEntry:
    """Helper to build a minimal AuditEntry."""
    return AuditEntry(
        id=id,
        timestamp=timestamp,
        trace_id=trace_id,
        event_type=event_type,
        source=source,
        action=action,
        decision=decision,
        context={"key": "val"},
        severity=severity,
    )


@pytest.fixture()
def store() -> AuditStore:
    """Fresh in-memory AuditStore for each test, closed after the test."""
    s = AuditStore(":memory:")
    yield s  # type: ignore[misc]
    s.close()


# ---------------------------------------------------------------------------
# write + query round-trip
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_write_and_query_round_trip(store: AuditStore) -> None:
    """Written entry should be retrievable via query."""
    entry = _make_entry()
    await store.write([entry])

    results = await store.query()
    assert len(results) == 1
    result = results[0]
    assert result.id == entry.id
    assert result.event_type == entry.event_type
    assert result.source == entry.source
    assert result.decision == entry.decision
    assert result.severity == entry.severity
    assert result.context == entry.context


@pytest.mark.asyncio
async def test_write_batch(store: AuditStore) -> None:
    """Writing multiple entries in one batch should persist all."""
    entries = [_make_entry(id=f"id-{i}", event_type="e") for i in range(5)]
    await store.write(entries)
    assert await store.count() == 5


# ---------------------------------------------------------------------------
# Query filters
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_query_by_event_type(store: AuditStore) -> None:
    """Querying by event_type should return only matching entries."""
    await store.write(
        [
            _make_entry(id="a", event_type="policy_decision"),
            _make_entry(id="b", event_type="contract_check"),
            _make_entry(id="c", event_type="policy_decision"),
        ]
    )

    results = await store.query(event_type="policy_decision")
    assert len(results) == 2
    assert all(r.event_type == "policy_decision" for r in results)


@pytest.mark.asyncio
async def test_query_by_source(store: AuditStore) -> None:
    """Querying by source should filter correctly."""
    await store.write(
        [
            _make_entry(id="a", source="watcher_A"),
            _make_entry(id="b", source="watcher_B"),
        ]
    )

    results = await store.query(source="watcher_A")
    assert len(results) == 1
    assert results[0].source == "watcher_A"


@pytest.mark.asyncio
async def test_query_by_severity(store: AuditStore) -> None:
    """Querying by severity should filter correctly."""
    await store.write(
        [
            _make_entry(id="a", severity=Severity.INFO),
            _make_entry(id="b", severity=Severity.CRITICAL),
            _make_entry(id="c", severity=Severity.CRITICAL),
        ]
    )

    results = await store.query(severity=Severity.CRITICAL)
    assert len(results) == 2
    assert all(r.severity == Severity.CRITICAL for r in results)


@pytest.mark.asyncio
async def test_query_by_time_range(store: AuditStore) -> None:
    """Querying with time_from/time_to should filter by timestamp."""
    await store.write(
        [
            _make_entry(id="early", timestamp="2024-01-01T00:00:00+00:00"),
            _make_entry(id="mid", timestamp="2024-06-01T00:00:00+00:00"),
            _make_entry(id="late", timestamp="2024-12-31T00:00:00+00:00"),
        ]
    )

    results = await store.query(
        time_from="2024-03-01T00:00:00+00:00",
        time_to="2024-09-01T00:00:00+00:00",
    )
    assert len(results) == 1
    assert results[0].id == "mid"


@pytest.mark.asyncio
async def test_query_limit(store: AuditStore) -> None:
    """Query limit parameter should cap number of results."""
    entries = [_make_entry(id=f"id-{i}") for i in range(10)]
    await store.write(entries)

    results = await store.query(limit=3)
    assert len(results) == 3


@pytest.mark.asyncio
async def test_query_combined_filters(store: AuditStore) -> None:
    """Multiple filters should be ANDed together."""
    await store.write(
        [
            _make_entry(id="match", event_type="alert", severity=Severity.CRITICAL),
            _make_entry(id="wrong_type", event_type="policy_decision", severity=Severity.CRITICAL),
            _make_entry(id="wrong_sev", event_type="alert", severity=Severity.INFO),
        ]
    )

    results = await store.query(event_type="alert", severity=Severity.CRITICAL)
    assert len(results) == 1
    assert results[0].id == "match"


# ---------------------------------------------------------------------------
# count
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_count_empty_store(store: AuditStore) -> None:
    """count() on empty store should return 0."""
    assert await store.count() == 0


@pytest.mark.asyncio
async def test_count_after_writes(store: AuditStore) -> None:
    """count() should reflect total number of persisted entries."""
    await store.write([_make_entry(id="a"), _make_entry(id="b")])
    assert await store.count() == 2


# ---------------------------------------------------------------------------
# In-memory database
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_in_memory_db_works() -> None:
    """AuditStore(:memory:) should be usable without a file path."""
    store = AuditStore(":memory:")
    await store.write([_make_entry()])
    assert await store.count() == 1
    store.close()


# ---------------------------------------------------------------------------
# File-based persistence
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_file_db_persists() -> None:
    """Data written to a file-based SQLite db should survive close/reopen."""
    with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as f:
        db_path = Path(f.name)

    store1 = AuditStore(db_path)
    await store1.write([_make_entry(id="persistent")])
    store1.close()

    store2 = AuditStore(db_path)
    results = await store2.query()
    store2.close()
    db_path.unlink(missing_ok=True)

    assert len(results) == 1
    assert results[0].id == "persistent"


# ---------------------------------------------------------------------------
# Context manager (regression)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_async_context_manager_closes_connection() -> None:
    """AuditStore used as an async context manager should close the connection on exit."""
    async with AuditStore(":memory:") as s:
        await s.write([_make_entry(id="ctx-mgr")])
        count = await s.count()
        assert count == 1
    # After __aexit__, the connection should be closed; further access raises sqlite3.ProgrammingError.
    import sqlite3

    with pytest.raises(sqlite3.ProgrammingError):
        await s.count()


@pytest.mark.asyncio
async def test_close_prevents_resource_warning() -> None:
    """Explicitly closing AuditStore should not leave the connection open."""
    s = AuditStore(":memory:")
    await s.write([_make_entry(id="close-test")])
    s.close()
    # After close, connection is unusable — verify no ResourceWarning by ensuring close worked.
    with pytest.raises(sqlite3.ProgrammingError):
        await s.count()


# ---------------------------------------------------------------------------
# __init__ must not touch SQLite (event-loop-safe construction)
# ---------------------------------------------------------------------------


def test_init_does_not_block_event_loop_threshold() -> None:
    """``AuditStore(...)`` must return well below the 5 ms blocking budget.

    Lifespan / async fixtures construct AuditStore without an explicit
    ``await store.open()``. Any sqlite3.connect / executescript work in
    ``__init__`` would hold the event loop for tens of milliseconds; the
    fix defers that work until ``open()`` (or first use); 5 ms is the
    sub-blocking threshold.
    """
    with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as f:
        db_path = Path(f.name)
    try:
        start = time.perf_counter()
        store = AuditStore(db_path)
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        # _conn stays None until open() / first read-write.
        assert store._conn is None  # noqa: SLF001 — lifecycle is the contract here
        assert elapsed_ms < 5.0, f"AuditStore.__init__ took {elapsed_ms:.2f}ms; budget is 5ms"
    finally:
        store.close()
        db_path.unlink(missing_ok=True)


@pytest.mark.asyncio
async def test_explicit_open_completes_schema_init() -> None:
    """``await store.open()`` should run the deferred connect + schema-init.

    After open() the connection is live and the audit_entries table is
    queryable; before open() with a never-touched store, ``_conn`` is None.
    """
    with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as f:
        db_path = Path(f.name)
    try:
        store = AuditStore(db_path)
        assert store._conn is None  # noqa: SLF001
        await store.open()
        assert store._conn is not None  # noqa: SLF001
        # Schema is in place — count() against the fresh table works.
        assert await store.count() == 0
        # Writes now land too.
        await store.write([_make_entry(id="post-open")])
        assert await store.count() == 1
    finally:
        store.close()
        db_path.unlink(missing_ok=True)

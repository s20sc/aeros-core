"""AuditStore: persistent SQLite-backed storage for audit entries."""

from __future__ import annotations

import asyncio
import json
import logging
import sqlite3
import threading
from pathlib import Path
from typing import Any

from aeros.governance.types import AuditEntry, Severity

logger = logging.getLogger(__name__)

_CREATE_TABLE = """
CREATE TABLE IF NOT EXISTS audit_entries (
    id TEXT PRIMARY KEY,
    timestamp TEXT NOT NULL,
    trace_id TEXT,
    event_type TEXT NOT NULL,
    source TEXT,
    action TEXT,
    decision TEXT,
    context TEXT,
    severity TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_event_type ON audit_entries(event_type);
CREATE INDEX IF NOT EXISTS idx_timestamp ON audit_entries(timestamp);
CREATE INDEX IF NOT EXISTS idx_severity ON audit_entries(severity);
"""

_INSERT = """
INSERT OR REPLACE INTO audit_entries
    (id, timestamp, trace_id, event_type, source, action, decision, context, severity)
VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
"""


def _entry_to_row(entry: AuditEntry) -> tuple[Any, ...]:
    """Convert an AuditEntry to a SQLite row tuple."""
    return (
        entry.id,
        entry.timestamp,
        entry.trace_id,
        entry.event_type,
        entry.source,
        entry.action,
        entry.decision,
        json.dumps(entry.context),
        entry.severity.value,
    )


def _row_to_entry(row: tuple[Any, ...]) -> AuditEntry:
    """Convert a SQLite row tuple back to an AuditEntry."""
    (id_, timestamp, trace_id, event_type, source, action, decision, context_json, severity) = row
    return AuditEntry(
        id=id_ or "",
        timestamp=timestamp or "",
        trace_id=trace_id or "",
        event_type=event_type or "",
        source=source or "",
        action=action or "",
        decision=decision or "",
        context=json.loads(context_json) if context_json else {},
        severity=Severity(severity),
    )


class AuditStore:
    """SQLite-backed audit entry storage with query support.

    ``__init__`` is intentionally cheap (no SQLite work). The
    connect + schema-init lands on the first read/write — or on an
    explicit ``await store.open()`` from an async lifespan, which runs
    the blocking step in a worker thread instead of the event loop.
    """

    def __init__(self, db_path: str | Path = ":memory:") -> None:
        """Capture the db path; defer SQLite open until ``open()`` or first use."""
        self._db_path = str(db_path)
        self._conn: sqlite3.Connection | None = None
        # Guards lazy open + close so two concurrent first-use callers (or a
        # lifespan-time open() racing a request) build exactly one connection.
        self._open_lock = threading.Lock()
        # Once close() runs, post-close access raises sqlite3.ProgrammingError
        # (matches the historical SQLite behaviour callers already rely on).
        self._closed = False

    # ------------------------------------------------------------------
    # Connection lifecycle
    # ------------------------------------------------------------------

    def _open_sync(self) -> sqlite3.Connection:
        """Open the connection + create schema. Idempotent; safe under lock."""
        with self._open_lock:
            if self._conn is not None:
                return self._conn
            if self._closed:
                # Match the historical behaviour: any access after close()
                # raises sqlite3.ProgrammingError. Re-opening would silently
                # discard the (already-cleared) :memory: state and surprise
                # callers that treat close as terminal.
                raise sqlite3.ProgrammingError("Cannot operate on a closed AuditStore.")
            # check_same_thread=False: we serialise all access via asyncio.to_thread
            conn = sqlite3.connect(self._db_path, check_same_thread=False)
            conn.executescript(_CREATE_TABLE)
            conn.commit()
            self._conn = conn
            logger.debug("AuditStore initialised at %s", self._db_path)
            return conn

    async def open(self) -> None:
        """Run the blocking connect + schema init in a worker thread.

        Call from an async lifespan / fixture so the event loop is not
        held while SQLite opens the file and runs the CREATE TABLE
        script. Safe to call more than once.
        """
        await asyncio.to_thread(self._open_sync)

    def _conn_or_open(self) -> sqlite3.Connection:
        """Return the open connection, lazily opening it on first use."""
        conn = self._conn
        if conn is None:
            conn = self._open_sync()
        return conn

    # ------------------------------------------------------------------
    # Internal sync helpers (run inside to_thread)
    # ------------------------------------------------------------------

    def _sync_write(self, entries: list[AuditEntry]) -> None:
        """Synchronously insert a batch of entries."""
        conn = self._conn_or_open()
        rows = [_entry_to_row(e) for e in entries]
        conn.executemany(_INSERT, rows)
        conn.commit()

    def _sync_query(
        self,
        event_type: str | None,
        source: str | None,
        severity: Severity | None,
        time_from: str | None,
        time_to: str | None,
        limit: int,
    ) -> list[AuditEntry]:
        """Synchronously query entries with optional filters."""
        conn = self._conn_or_open()
        clauses: list[str] = []
        params: list[Any] = []

        if event_type is not None:
            clauses.append("event_type = ?")
            params.append(event_type)
        if source is not None:
            clauses.append("source = ?")
            params.append(source)
        if severity is not None:
            clauses.append("severity = ?")
            params.append(severity.value)
        if time_from is not None:
            clauses.append("timestamp >= ?")
            params.append(time_from)
        if time_to is not None:
            clauses.append("timestamp <= ?")
            params.append(time_to)

        where = ("WHERE " + " AND ".join(clauses)) if clauses else ""
        sql = f"SELECT * FROM audit_entries {where} ORDER BY timestamp DESC LIMIT ?"
        params.append(limit)

        cur = conn.execute(sql, params)
        return [_row_to_entry(row) for row in cur.fetchall()]

    def _sync_count(self) -> int:
        """Synchronously return total entry count."""
        conn = self._conn_or_open()
        cur = conn.execute("SELECT COUNT(*) FROM audit_entries")
        row = cur.fetchone()
        return int(row[0]) if row else 0

    # ------------------------------------------------------------------
    # Public async API
    # ------------------------------------------------------------------

    async def write(self, entries: list[AuditEntry]) -> None:
        """Batch write entries to SQLite."""
        if not entries:
            return
        await asyncio.to_thread(self._sync_write, entries)
        logger.debug("Wrote %d audit entries", len(entries))

    async def query(
        self,
        event_type: str | None = None,
        source: str | None = None,
        severity: Severity | None = None,
        time_from: str | None = None,
        time_to: str | None = None,
        limit: int = 100,
    ) -> list[AuditEntry]:
        """Query audit entries with optional filters, ordered by timestamp desc."""
        return await asyncio.to_thread(
            self._sync_query, event_type, source, severity, time_from, time_to, limit
        )

    async def count(self) -> int:
        """Return total number of stored entries."""
        return await asyncio.to_thread(self._sync_count)

    def close(self) -> None:
        """Close the underlying SQLite connection (no-op if never opened)."""
        with self._open_lock:
            conn, self._conn = self._conn, None
            self._closed = True
        if conn is not None:
            conn.close()
        logger.debug("AuditStore closed")

    def __del__(self) -> None:
        """Finalizer: attempt to close the connection when the object is garbage-collected.

        Prevents ResourceWarning about unclosed SQLite connections in tests that do
        not explicitly call close().
        """
        try:
            conn = self._conn
            if conn is not None:
                conn.close()
        except Exception:  # noqa: BLE001
            pass

    async def __aenter__(self) -> AuditStore:
        """Open the connection off-loop and return self."""
        await self.open()
        return self

    async def __aexit__(
        self,
        exc_type: object,
        exc_val: object,
        exc_tb: object,
    ) -> None:
        """Exit the async context manager, closing the connection."""
        self.close()

"""SQLite-backed durable sidecar for the bridge's ``execution_store``.

Modelled after
``aeros.runtime.episodic_db.EpisodicStore``: one shared connection,
sync calls, ``threading.Lock`` for cross-thread serialisation, WAL
journal mode for restart durability.

The bridge keeps the in-memory ``state.execution_store`` dict capped at
``state.execution_store_max`` entries (in-memory FIFO trim, see
``bridge.app.api.routes._prune_execution_store``). Each insert is also
written through to this store; a process restart can rehydrate the hot
dict from the most-recent rows so trace lookups for evicted entries
still resolve via :py:meth:`get`.

Disk retention is governed by ``state.execution_store_db_max``
(env ``AEROS_EXECUTION_STORE_DB_MAX``, default 1_000_000 rows) — a
separate knob from the in-memory cap. Earlier behaviour pruned the
file to the in-memory cap on every startup, which silently deleted
entries already evicted from the dict; that defeated the trace
fallback. The disk cap is intentionally much larger so the file stays
bounded without amputating the durable record an operator could still
need.

Records are JSON-serialised end-to-end so the schema does not need to
mirror every field that may appear in an execution payload (intent +
effective_intent + decision + execution_result, override, perturbation,
recovery — see routes.py for the variants).
"""

from __future__ import annotations

import json
import logging
import sqlite3
import threading
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

_SCHEMA = """
CREATE TABLE IF NOT EXISTS executions (
    rowid         INTEGER PRIMARY KEY AUTOINCREMENT,
    execution_id  TEXT    NOT NULL UNIQUE,
    kind          TEXT    NOT NULL DEFAULT 'intent',
    status        TEXT,
    capability    TEXT,
    created_at    TEXT    NOT NULL,
    record_json   TEXT    NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_executions_capability_created
    ON executions (capability, created_at);

CREATE INDEX IF NOT EXISTS idx_executions_created
    ON executions (created_at);
"""

_UPSERT = (
    "INSERT INTO executions (execution_id, kind, status, capability, "
    "created_at, record_json) VALUES (?, ?, ?, ?, ?, ?) "
    "ON CONFLICT(execution_id) DO UPDATE SET "
    "kind = excluded.kind, status = excluded.status, "
    "capability = excluded.capability, created_at = excluded.created_at, "
    "record_json = excluded.record_json"
)

_GET = "SELECT record_json FROM executions WHERE execution_id = ?"

_DELETE = "DELETE FROM executions WHERE execution_id = ?"

_COUNT = "SELECT COUNT(*) FROM executions"

_RECENT_IDS = (
    "SELECT execution_id, record_json FROM executions "
    "ORDER BY rowid DESC LIMIT ?"
)

_QUERY_SINCE = (
    "SELECT record_json FROM executions "
    "WHERE capability = ? AND created_at >= ? "
    "ORDER BY rowid ASC"
)

_PRUNE = (
    "DELETE FROM executions WHERE rowid IN ("
    "SELECT rowid FROM executions ORDER BY rowid ASC LIMIT ?"
    ")"
)


def _coerce_record_id(record: dict[str, Any]) -> tuple[str, str | None, str | None]:
    """Pull (kind, status, capability) out of a record for the indexed columns.

    The full payload still lives in record_json; these denormalised
    columns exist only for the query_since path used by the canary
    metrics provider so we don't have to scan + JSON-decode every row.
    """
    kind = str(record.get("kind") or "intent")
    status = record.get("status")
    status_str = None if status is None else str(status)
    # Pull capability from the effective intent's first proposed skill if
    # present; falls back to None for non-intent kinds (override etc.)
    # which the canary metrics provider already filters out.
    capability: str | None = None
    effective = record.get("effective_intent") or record.get("intent") or {}
    if isinstance(effective, dict):
        skills = effective.get("proposed_skills") or []
        for skill in skills:
            if isinstance(skill, dict):
                cap = skill.get("skill_id") or skill.get("capability")
                if cap:
                    capability = str(cap)
                    break
    return kind, status_str, capability


def _coerce_created_at(record: dict[str, Any]) -> str:
    """Lift the record's timestamp into an ISO string for the index column.

    Different write sites stamp different fields. Prefer the explicit
    ``created_at``, then ``decision.timestamp``, then ``effective_intent``
    or ``intent.timestamp``. Fall back to ``utcnow`` so the column is
    never null (the index requires it).
    """
    raw = record.get("created_at")
    if not raw:
        decision = record.get("decision") or {}
        raw = decision.get("timestamp") if isinstance(decision, dict) else None
    if not raw:
        effective = record.get("effective_intent") or record.get("intent") or {}
        if isinstance(effective, dict):
            raw = effective.get("timestamp")
    if raw:
        return str(raw)
    # ISO-8601 UTC; matches the bridge's _utc_now() format.
    return datetime.now(UTC).isoformat()


class ExecutionStore:
    """Thread-safe sync SQLite store for execution records.

    Drop-in sidecar for ``state.execution_store``: the bridge keeps
    writing to the in-memory dict and also calls :py:meth:`put` so the
    durable copy survives an in-memory FIFO eviction or a process restart.
    """

    def __init__(self, db_path: str | Path) -> None:
        path = Path(db_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self._db_path = str(path)
        self._conn = sqlite3.connect(self._db_path, check_same_thread=False)
        self._conn.executescript(_SCHEMA)
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.commit()
        self._lock = threading.Lock()
        logger.debug("ExecutionStore opened at %s", self._db_path)

    @property
    def path(self) -> str:
        return self._db_path

    def put(self, execution_id: str, record: dict[str, Any]) -> None:
        """Insert or replace ``record`` under ``execution_id``.

        Idempotent — the override flow re-puts the same execution_id
        with a mutated ``status`` (overridden:approve etc.); UPSERT
        keeps the row at the same rowid so the FIFO order does not jump.
        """
        kind, status, capability = _coerce_record_id(record)
        created_at = _coerce_created_at(record)
        record_json = json.dumps(record, default=str, sort_keys=True)
        with self._lock:
            self._conn.execute(
                _UPSERT,
                (execution_id, kind, status, capability, created_at, record_json),
            )
            self._conn.commit()

    def get(self, execution_id: str) -> dict[str, Any] | None:
        """Look up a record by id; returns None if not present."""
        with self._lock:
            cur = self._conn.execute(_GET, (execution_id,))
            row = cur.fetchone()
        if row is None:
            return None
        return json.loads(row[0])

    def delete(self, execution_id: str) -> bool:
        """Remove a record. Returns True if a row was deleted."""
        with self._lock:
            cur = self._conn.execute(_DELETE, (execution_id,))
            self._conn.commit()
        return cur.rowcount > 0

    def count(self) -> int:
        with self._lock:
            cur = self._conn.execute(_COUNT)
            row = cur.fetchone()
        return int(row[0]) if row else 0

    def recent(self, n: int) -> list[tuple[str, dict[str, Any]]]:
        """Return up to ``n`` most-recent (execution_id, record) pairs.

        Used by the lifespan rehydrate path to seed the in-memory dict
        on startup so canary / shadow_replay code paths continue to see
        recent traffic across a process restart.
        """
        if n <= 0:
            return []
        with self._lock:
            cur = self._conn.execute(_RECENT_IDS, (n,))
            rows = cur.fetchall()
        # Newest-first from the query — reverse so the dict insertion
        # order matches chronological order (oldest first), which is
        # what _prune_execution_store expects.
        return [(eid, json.loads(record_json)) for (eid, record_json) in reversed(rows)]

    def query_since(self, capability: str, since: str) -> list[dict[str, Any]]:
        """Return records for ``capability`` with created_at >= ``since``.

        Mirrors what the in-memory canary metrics provider does today by
        scanning ``execution_store.values()``; the SQL path lets a
        canary survive a FIFO eviction inside its window.
        """
        with self._lock:
            cur = self._conn.execute(_QUERY_SINCE, (capability, since))
            rows = cur.fetchall()
        return [json.loads(row[0]) for row in rows]

    def prune_to_capacity(self, max_entries: int) -> int:
        """Drop the oldest rows so count() <= max_entries.

        Returns the number of rows deleted. Mirrors the in-memory FIFO
        cap so the SQLite file does not grow unboundedly either.
        """
        if max_entries < 1:
            raise ValueError(f"max_entries must be >= 1, got {max_entries}")
        with self._lock:
            cur = self._conn.execute(_COUNT)
            row = cur.fetchone()
            count = int(row[0]) if row else 0
            if count <= max_entries:
                return 0
            excess = count - max_entries
            cur = self._conn.execute(_PRUNE, (excess,))
            deleted = cur.rowcount
            self._conn.commit()
        return int(deleted)

    def close(self) -> None:
        with self._lock:
            self._conn.close()
        logger.debug("ExecutionStore closed at %s", self._db_path)

    def __del__(self) -> None:
        try:
            self._conn.close()
        except Exception:  # noqa: BLE001 — finalizer must not raise
            pass

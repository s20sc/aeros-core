"""SQLite-backed durable sidecar for the bridge's ``evolution_audit`` list.

evolution_audit grows ~1 entry/day
under normal traffic so the in-memory list cap effectively
never trips, but the audit chain is structural — losing it on a process
restart would erase the historical evidence of "which version was active
when". This SQLite mirror gives the chain restart durability.

The bridge keeps appending to ``state.evolution_audit`` (a plain list)
and additionally calls :py:meth:`append` here. ``GET /api/evolution/audit``
continues to read the in-memory list as the hot path; a future endpoint
revision can switch to :py:meth:`recent` / :py:meth:`all` once the
sidecar is the source of truth.

Disk retention is governed by ``state.evolution_audit_db_max``
(env ``AEROS_EVOLUTION_AUDIT_DB_MAX``, default 1_000_000 rows) — its
own knob, separate from the in-memory cap. The earlier startup-prune
to the in-memory cap silently deleted older audit entries the bridge
had already evicted from the list; the audit chain is structural
evidence so the disk cap is set very high to keep that record intact.
"""

from __future__ import annotations

import json
import logging
import sqlite3
import threading
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

_SCHEMA = """
CREATE TABLE IF NOT EXISTS evolution_audit (
    rowid        INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp    TEXT    NOT NULL,
    action       TEXT    NOT NULL,
    capability   TEXT    NOT NULL,
    from_version TEXT,
    to_version   TEXT    NOT NULL,
    reason       TEXT,
    entry_json   TEXT    NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_evolution_audit_timestamp
    ON evolution_audit (timestamp);
"""

_INSERT = (
    "INSERT INTO evolution_audit (timestamp, action, capability, "
    "from_version, to_version, reason, entry_json) "
    "VALUES (?, ?, ?, ?, ?, ?, ?)"
)

_COUNT = "SELECT COUNT(*) FROM evolution_audit"

_ALL = "SELECT entry_json FROM evolution_audit ORDER BY rowid ASC"

_RECENT = "SELECT entry_json FROM evolution_audit ORDER BY rowid DESC LIMIT ?"

_PRUNE = (
    "DELETE FROM evolution_audit WHERE rowid IN ("
    "SELECT rowid FROM evolution_audit ORDER BY rowid ASC LIMIT ?"
    ")"
)


class EvolutionAuditStore:
    """Thread-safe sync SQLite store for evolution_audit entries."""

    def __init__(self, db_path: str | Path) -> None:
        path = Path(db_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self._db_path = str(path)
        self._conn = sqlite3.connect(self._db_path, check_same_thread=False)
        self._conn.executescript(_SCHEMA)
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.commit()
        self._lock = threading.Lock()
        logger.debug("EvolutionAuditStore opened at %s", self._db_path)

    @property
    def path(self) -> str:
        return self._db_path

    def append(self, entry: dict[str, Any]) -> None:
        """Persist a single audit entry.

        The entry shape mirrors what _record_evolution_audit appends to
        the in-memory list — timestamp/action/capability/from_version/
        to_version/reason — but the full dict is also stored as JSON so
        future fields land in entry_json without a schema migration.
        """
        timestamp = str(entry.get("timestamp", ""))
        action = str(entry.get("action", ""))
        capability = str(entry.get("capability", ""))
        from_version = entry.get("from_version")
        from_version_str = None if from_version is None else str(from_version)
        to_version = str(entry.get("to_version", ""))
        reason = entry.get("reason")
        reason_str = None if reason is None else str(reason)
        entry_json = json.dumps(entry, default=str, sort_keys=True)
        with self._lock:
            self._conn.execute(
                _INSERT,
                (
                    timestamp,
                    action,
                    capability,
                    from_version_str,
                    to_version,
                    reason_str,
                    entry_json,
                ),
            )
            self._conn.commit()

    def count(self) -> int:
        with self._lock:
            cur = self._conn.execute(_COUNT)
            row = cur.fetchone()
        return int(row[0]) if row else 0

    def all(self) -> list[dict[str, Any]]:
        """Return every audit entry in chronological (rowid) order."""
        with self._lock:
            cur = self._conn.execute(_ALL)
            rows = cur.fetchall()
        return [json.loads(row[0]) for row in rows]

    def recent(self, n: int) -> list[dict[str, Any]]:
        """Return up to ``n`` most-recent entries, oldest-first.

        Used by the lifespan rehydrate path to seed the in-memory list
        on startup. Order matches the historical in-memory append-only
        slice so the GET endpoint's response shape is unchanged.
        """
        if n <= 0:
            return []
        with self._lock:
            cur = self._conn.execute(_RECENT, (n,))
            rows = cur.fetchall()
        return [json.loads(row[0]) for row in reversed(rows)]

    def prune_to_capacity(self, max_entries: int) -> int:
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
        logger.debug("EvolutionAuditStore closed at %s", self._db_path)

    def __del__(self) -> None:
        try:
            self._conn.close()
        except Exception:  # noqa: BLE001
            pass

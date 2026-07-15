"""SQLite-backed version registry for ECM contracts.

Stores and retrieves VersionMetadata records, enforces valid status
transitions, and provides filtered list queries.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import aiosqlite

from aeros.evolution.types import (
    ChangeType,
    ContractDiff,
    InvalidStatusTransitionError,
    PolicyImpact,
    VersionMetadata,
    VersionStatus,
)

# Valid status transitions: each key can move to its listed values.
_VALID_TRANSITIONS: dict[VersionStatus, frozenset[VersionStatus]] = {
    VersionStatus.DRAFT: frozenset({VersionStatus.PUBLISHED}),
    VersionStatus.PUBLISHED: frozenset({VersionStatus.DEPRECATED}),
    VersionStatus.DEPRECATED: frozenset({VersionStatus.ARCHIVED}),
    VersionStatus.ARCHIVED: frozenset(),
}

_CREATE_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS ecm_versions (
    id               INTEGER PRIMARY KEY AUTOINCREMENT,
    ecm_id           TEXT    NOT NULL,
    version          TEXT    NOT NULL,
    status           TEXT    NOT NULL,
    published_at     TEXT    NOT NULL DEFAULT '',
    changelog        TEXT    NOT NULL DEFAULT '',
    contract_diff_json TEXT,
    policy_impact_json TEXT,
    checksum         TEXT    NOT NULL DEFAULT '',
    author           TEXT    NOT NULL DEFAULT '',
    tags_json        TEXT    NOT NULL DEFAULT '[]',
    UNIQUE (ecm_id, version)
);
"""

_CREATE_IDX_ECM_ID = "CREATE INDEX IF NOT EXISTS idx_ecm_versions_ecm_id ON ecm_versions (ecm_id);"
_CREATE_IDX_STATUS = "CREATE INDEX IF NOT EXISTS idx_ecm_versions_status ON ecm_versions (status);"


class VersionRegistry:
    """Persistent store for ECM version metadata, backed by SQLite.

    Use ``:memory:`` as *db_path* for in-process testing without disk I/O.
    """

    def __init__(self, db_path: str | Path = ":memory:") -> None:
        """Initialise the registry with a path to the SQLite database file."""
        self._db_path = str(db_path)
        self._conn: aiosqlite.Connection | None = None

    async def initialize(self) -> None:
        """Create database schema if it does not already exist.

        Must be awaited before any other method is called.
        """
        self._conn = await aiosqlite.connect(self._db_path)
        self._conn.row_factory = aiosqlite.Row
        await self._conn.execute(_CREATE_TABLE_SQL)
        await self._conn.execute(_CREATE_IDX_ECM_ID)
        await self._conn.execute(_CREATE_IDX_STATUS)
        await self._conn.commit()

    async def register(self, metadata: VersionMetadata) -> None:
        """Persist a new version record.

        Raises ``ValueError`` if status is not DRAFT or the (ecm_id, version)
        pair already exists.
        """
        if metadata.status != VersionStatus.DRAFT:
            raise ValueError(f"New versions must have DRAFT status, got {metadata.status!r}")
        conn = self._require_conn()
        try:
            await conn.execute(
                """
                INSERT INTO ecm_versions
                    (ecm_id, version, status, published_at, changelog,
                     contract_diff_json, policy_impact_json,
                     checksum, author, tags_json)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    metadata.ecm_id,
                    metadata.version,
                    metadata.status.value,
                    metadata.published_at,
                    metadata.changelog,
                    _contract_diff_to_json(metadata.contract_diff),
                    _policy_impact_to_json(metadata.policy_impact),
                    metadata.checksum,
                    metadata.author,
                    json.dumps(list(metadata.tags)),
                ),
            )
            await conn.commit()
        except aiosqlite.IntegrityError as exc:
            raise ValueError(
                f"Version ({metadata.ecm_id!r}, {metadata.version!r}) already exists"
            ) from exc

    async def update_status(
        self,
        ecm_id: str,
        version: str,
        new_status: VersionStatus,
    ) -> None:
        """Transition an existing version to a new lifecycle status.

        Raises ``InvalidStatusTransitionError`` for disallowed transitions.
        Raises ``KeyError`` if (ecm_id, version) is not found.
        """
        existing = await self.get(ecm_id, version)
        if existing is None:
            raise KeyError(f"Version ({ecm_id!r}, {version!r}) not found")

        current = existing.status
        if new_status not in _VALID_TRANSITIONS[current]:
            raise InvalidStatusTransitionError(
                f"Cannot transition from {current.value!r} to {new_status.value!r}"
            )

        conn = self._require_conn()
        await conn.execute(
            "UPDATE ecm_versions SET status = ? WHERE ecm_id = ? AND version = ?",
            (new_status.value, ecm_id, version),
        )
        await conn.commit()

    async def get(self, ecm_id: str, version: str) -> VersionMetadata | None:
        """Return the metadata for a specific (ecm_id, version), or ``None``."""
        conn = self._require_conn()
        async with conn.execute(
            "SELECT * FROM ecm_versions WHERE ecm_id = ? AND version = ?",
            (ecm_id, version),
        ) as cursor:
            row = await cursor.fetchone()
        if row is None:
            return None
        return _row_to_metadata(row)

    async def list_versions(
        self,
        ecm_id: str | None = None,
        status: VersionStatus | None = None,
    ) -> list[VersionMetadata]:
        """Return all versions, optionally filtered by ecm_id and/or status."""
        conn = self._require_conn()
        clauses: list[str] = []
        params: list[str] = []
        if ecm_id is not None:
            clauses.append("ecm_id = ?")
            params.append(ecm_id)
        if status is not None:
            clauses.append("status = ?")
            params.append(status.value)

        where = ("WHERE " + " AND ".join(clauses)) if clauses else ""
        sql = f"SELECT * FROM ecm_versions {where} ORDER BY id ASC"  # noqa: S608

        async with conn.execute(sql, params) as cursor:
            rows = await cursor.fetchall()
        return [_row_to_metadata(r) for r in rows]

    async def get_latest_published(self, ecm_id: str) -> VersionMetadata | None:
        """Return the most recently published version for *ecm_id*, or ``None``."""
        conn = self._require_conn()
        async with conn.execute(
            """
            SELECT * FROM ecm_versions
            WHERE ecm_id = ? AND status = ?
            ORDER BY published_at DESC
            LIMIT 1
            """,
            (ecm_id, VersionStatus.PUBLISHED.value),
        ) as cursor:
            row = await cursor.fetchone()
        if row is None:
            return None
        return _row_to_metadata(row)

    async def close(self) -> None:
        """Async close of the underlying database connection.

        Preferred in async contexts.  ``aclose()`` is an alias for
        compatibility with ``asynccontextmanager`` and ``async with`` patterns.
        """
        if self._conn is not None:
            await self._conn.close()
            self._conn = None

    async def aclose(self) -> None:
        """Alias for ``close()`` — async context manager compatibility."""
        await self.close()

    async def __aenter__(self) -> VersionRegistry:
        """Open connection and initialise schema on context entry."""
        await self.initialize()
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: object,
    ) -> None:
        """Close connection on context exit."""
        await self.aclose()

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _require_conn(self) -> aiosqlite.Connection:
        """Return the open connection or raise if not yet initialised."""
        if self._conn is None:
            raise RuntimeError("VersionRegistry not initialised; call initialize() first")
        return self._conn


# ---------------------------------------------------------------------------
# JSON serialisation helpers
# ---------------------------------------------------------------------------


def _contract_diff_to_json(diff: ContractDiff | None) -> str | None:
    """Serialise ContractDiff to a JSON string for storage."""
    if diff is None:
        return None
    return json.dumps(
        {
            "ecm_id": diff.ecm_id,
            "old_version": diff.old_version,
            "new_version": diff.new_version,
            "change_type": diff.change_type.value,
            "changed_dimensions": list(diff.changed_dimensions),
            "breaking_changes": list(diff.breaking_changes),
            "additions": list(diff.additions),
            "removals": list(diff.removals),
        }
    )


def _contract_diff_from_json(raw: str | None) -> ContractDiff | None:
    """Deserialise ContractDiff from a stored JSON string."""
    if raw is None:
        return None
    data: dict[str, Any] = json.loads(raw)
    return ContractDiff(
        ecm_id=data["ecm_id"],
        old_version=data["old_version"],
        new_version=data["new_version"],
        change_type=ChangeType(data["change_type"]),
        changed_dimensions=tuple(data.get("changed_dimensions", [])),
        breaking_changes=tuple(data.get("breaking_changes", [])),
        additions=tuple(data.get("additions", [])),
        removals=tuple(data.get("removals", [])),
    )


def _policy_impact_to_json(impact: PolicyImpact | None) -> str | None:
    """Serialise PolicyImpact to a JSON string for storage."""
    if impact is None:
        return None
    return json.dumps(
        {
            "affected_policies": list(impact.affected_policies),
            "new_permissions_required": list(impact.new_permissions_required),
            "removed_permissions": list(impact.removed_permissions),
            "risk_delta": impact.risk_delta,
        }
    )


def _policy_impact_from_json(raw: str | None) -> PolicyImpact | None:
    """Deserialise PolicyImpact from a stored JSON string."""
    if raw is None:
        return None
    data: dict[str, Any] = json.loads(raw)
    return PolicyImpact(
        affected_policies=tuple(data.get("affected_policies", [])),
        new_permissions_required=tuple(data.get("new_permissions_required", [])),
        removed_permissions=tuple(data.get("removed_permissions", [])),
        risk_delta=float(data.get("risk_delta", 0.0)),
    )


def _row_to_metadata(row: aiosqlite.Row) -> VersionMetadata:
    """Convert a SQLite row to a VersionMetadata dataclass."""
    tags_raw: str = row["tags_json"] or "[]"
    tags: tuple[str, ...] = tuple(json.loads(tags_raw))
    return VersionMetadata(
        ecm_id=row["ecm_id"],
        version=row["version"],
        status=VersionStatus(row["status"]),
        published_at=row["published_at"] or "",
        changelog=row["changelog"] or "",
        contract_diff=_contract_diff_from_json(row["contract_diff_json"]),
        policy_impact=_policy_impact_from_json(row["policy_impact_json"]),
        checksum=row["checksum"] or "",
        author=row["author"] or "",
        tags=tags,
    )

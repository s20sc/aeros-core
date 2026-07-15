# Version Registry

The `VersionRegistry` is a persistent, SQLite-backed store for `VersionMetadata` records. It enforces valid lifecycle status transitions and provides filtered queries for version lookups.

## Lifecycle States

```
DRAFT --> PUBLISHED --> DEPRECATED --> ARCHIVED
```

Each version begins as `DRAFT` and can only advance forward through these states. Rollback bypasses the normal guard via a controlled internal path in `RollbackOrchestrator`.

| Status | Description |
|--------|-------------|
| `DRAFT` | Registered but not yet active |
| `PUBLISHED` | Currently active; receives traffic |
| `DEPRECATED` | Superseded by a newer version; retained for rollback |
| `ARCHIVED` | Permanently retired; not eligible for rollback |

## API Reference

### `VersionRegistry(db_path)`

Initialize the registry. Use `":memory:"` for in-process testing.

```python
from aeros.evolution.registry import VersionRegistry

# On-disk database
registry = VersionRegistry("ecm_versions.db")
await registry.initialize()

# In-memory (tests)
async with VersionRegistry(":memory:") as reg:
    ...
```

### `register(metadata: VersionMetadata) -> None`

Persist a new version record. The record must have `status=DRAFT`.

Raises `ValueError` if the `(ecm_id, version)` pair already exists.

```python
from aeros.evolution.types import VersionMetadata, VersionStatus

meta = VersionMetadata(
    ecm_id="robot-arm",
    version="1.0.0",
    status=VersionStatus.DRAFT,
    changelog="Initial release",
    author="eng-team",
    tags=("stable",),
)
await registry.register(meta)
```

### `update_status(ecm_id, version, new_status) -> None`

Transition a version to a new lifecycle status.

Raises `InvalidStatusTransitionError` for disallowed transitions.
Raises `KeyError` if the version does not exist.

```python
from aeros.evolution.types import VersionStatus

await registry.update_status("robot-arm", "1.0.0", VersionStatus.PUBLISHED)
```

### `get(ecm_id, version) -> VersionMetadata | None`

Return the metadata for a specific version, or `None` if not found.

```python
record = await registry.get("robot-arm", "1.0.0")
if record:
    print(record.status.value)
```

### `list_versions(ecm_id=None, status=None) -> list[VersionMetadata]`

Return all versions, optionally filtered by `ecm_id` and/or `status`.

```python
# All versions for an ECM
versions = await registry.list_versions(ecm_id="robot-arm")

# All published versions across all ECMs
published = await registry.list_versions(status=VersionStatus.PUBLISHED)
```

### `get_latest_published(ecm_id) -> VersionMetadata | None`

Return the most recently published version for an ECM, or `None`.

```python
latest = await registry.get_latest_published("robot-arm")
```

### Context Manager Support

`VersionRegistry` implements async context manager protocol, which calls `initialize()` on entry and `aclose()` on exit.

```python
async with VersionRegistry("ecm.db") as reg:
    await reg.register(meta)
    # connection closed automatically on exit
```

## VersionMetadata Fields

| Field | Type | Description |
|-------|------|-------------|
| `ecm_id` | `str` | Unique ECM identifier |
| `version` | `str` | Semantic version string |
| `status` | `VersionStatus` | Current lifecycle state |
| `published_at` | `str` | ISO 8601 timestamp of publication |
| `changelog` | `str` | Human-readable description of changes |
| `contract_diff` | `ContractDiff \| None` | Structural diff from previous version |
| `policy_impact` | `PolicyImpact \| None` | Permission and risk delta |
| `checksum` | `str` | SHA-256 hex digest of the ECM package |
| `author` | `str` | Identity of the publisher |
| `tags` | `tuple[str, ...]` | Searchable labels (e.g., "stable", "canary") |

## Storage Schema

The registry uses a single `ecm_versions` table with a `UNIQUE (ecm_id, version)` constraint. `ContractDiff` and `PolicyImpact` are stored as serialized JSON blobs.

```sql
CREATE TABLE ecm_versions (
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
```

## Error Handling

| Exception | Raised when |
|-----------|-------------|
| `ValueError` | Registering a non-DRAFT version or a duplicate `(ecm_id, version)` |
| `KeyError` | Calling `update_status` on a non-existent version |
| `InvalidStatusTransitionError` | Attempting a disallowed status transition |
| `RuntimeError` | Calling any method before `initialize()` |

# Audit System API

The Audit System records structured events from all governance subsystems to a SQLite store and exports them in JSON, CSV, or JSONL formats for downstream analysis.

## AuditLogger

Central writer used by Policy Engine, Recovery Orchestrator, and Watcher Framework.

```python
import asyncio
from aeros.governance.audit import AuditLogger, SQLiteAuditStore

async def main():
    store = SQLiteAuditStore("audit.db")
    logger = AuditLogger(store)

    # Log a structured event
    await logger.log(
        event_type="policy_decision",
        data={
            "agent_id": "arm_agent",
            "action": "move",
            "allowed": False,
            "policy_id": "max_velocity",
        },
    )

    # Log with explicit severity
    await logger.log(
        event_type="recovery_started",
        data={"source": "timeout_watcher", "level": 1},
        severity="warning",
    )

asyncio.run(main())
```

`AuditLogger.log` parameters:

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `event_type` | `str` | required | Category label for the event |
| `data` | `dict` | required | Structured event payload |
| `severity` | `str` | `"info"` | `"debug"`, `"info"`, `"warning"`, `"error"` |
| `agent_id` | `str \| None` | `None` | Associated agent identifier |

Each event is stored with an auto-generated `event_id` (UUID) and `timestamp` (ISO 8601 UTC).

## AuditStore (SQLite)

```python
from aeros.governance.audit import SQLiteAuditStore

# Create or open a store
store = SQLiteAuditStore("audit.db")

# Use in-memory store for tests
store = SQLiteAuditStore(":memory:")
```

The store creates a single `audit_events` table on first use:

```sql
CREATE TABLE audit_events (
    event_id   TEXT PRIMARY KEY,
    timestamp  TEXT NOT NULL,
    event_type TEXT NOT NULL,
    severity   TEXT NOT NULL,
    agent_id   TEXT,
    data       TEXT NOT NULL   -- JSON-encoded payload
);
```

## Query API

```python
from aeros.governance.audit import SQLiteAuditStore, AuditQuery

store = SQLiteAuditStore("audit.db")

# Fetch all events of a type
events = store.query(AuditQuery(event_type="policy_decision"))

# Filter by agent and time range
from datetime import datetime, timezone
events = store.query(AuditQuery(
    agent_id="arm_agent",
    since=datetime(2026, 4, 1, tzinfo=timezone.utc),
    until=datetime(2026, 4, 10, tzinfo=timezone.utc),
    severity="warning",
    limit=100,
))

for event in events:
    print(event.event_id, event.event_type, event.data)
```

`AuditQuery` fields (all optional):

| Field | Type | Description |
|-------|------|-------------|
| `event_type` | `str` | Filter by event category |
| `agent_id` | `str` | Filter by agent |
| `severity` | `str` | Minimum severity level |
| `since` | `datetime` | Start of time range (inclusive) |
| `until` | `datetime` | End of time range (inclusive) |
| `limit` | `int` | Maximum number of results (default: 1000) |

## AuditExporter

Exports query results to JSON, CSV, or JSONL files.

```python
from aeros.governance.audit import SQLiteAuditStore, AuditQuery, AuditExporter

store = SQLiteAuditStore("audit.db")
events = store.query(AuditQuery(event_type="policy_decision"))

exporter = AuditExporter()

# Export to JSON array
exporter.to_json(events, "exports/policy_decisions.json")

# Export to CSV
exporter.to_csv(events, "exports/policy_decisions.csv")

# Export to JSONL (one JSON object per line, streaming-friendly)
exporter.to_jsonl(events, "exports/policy_decisions.jsonl")
```

### JSON output format

```json
[
  {
    "event_id": "550e8400-e29b-41d4-a716-446655440000",
    "timestamp": "2026-04-10T12:00:00Z",
    "event_type": "policy_decision",
    "severity": "info",
    "agent_id": "arm_agent",
    "data": {
      "action": "move",
      "allowed": false,
      "policy_id": "max_velocity"
    }
  }
]
```

### CSV output format

```
event_id,timestamp,event_type,severity,agent_id,data
550e8400-...,2026-04-10T12:00:00Z,policy_decision,info,arm_agent,"{""action"": ""move""}"
```

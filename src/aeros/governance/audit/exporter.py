"""AuditExporter: serializes audit entries to JSON, JSONL and CSV formats."""

from __future__ import annotations

import csv
import io
import json
import logging
from dataclasses import asdict
from pathlib import Path

from aeros.governance.types import AuditEntry

logger = logging.getLogger(__name__)

_CSV_FIELDS = [
    "id",
    "timestamp",
    "trace_id",
    "event_type",
    "source",
    "action",
    "decision",
    "context",
    "severity",
]


def _entry_to_dict(entry: AuditEntry) -> dict[str, object]:
    """Convert AuditEntry to a plain dict, serialising nested objects."""
    d = asdict(entry)
    # severity is an Enum — convert to its string value
    d["severity"] = entry.severity.value
    return d


class AuditExporter:
    """Export audit entries to various formats."""

    def to_json(self, entries: list[AuditEntry], indent: int = 2) -> str:
        """Export as JSON array."""
        data = [_entry_to_dict(e) for e in entries]
        return json.dumps(data, indent=indent, ensure_ascii=False)

    def to_jsonl(self, entries: list[AuditEntry]) -> str:
        """Export as JSON Lines (one JSON object per line)."""
        lines = [json.dumps(_entry_to_dict(e), ensure_ascii=False) for e in entries]
        return "\n".join(lines)

    def to_csv(self, entries: list[AuditEntry]) -> str:
        """Export as CSV with headers; context column is JSON-encoded."""
        buf = io.StringIO()
        writer = csv.DictWriter(buf, fieldnames=_CSV_FIELDS, extrasaction="ignore")
        writer.writeheader()
        for entry in entries:
            d = _entry_to_dict(entry)
            # flatten context to JSON string for CSV compatibility
            d["context"] = json.dumps(d["context"], ensure_ascii=False)
            writer.writerow(d)
        return buf.getvalue()

    def save_json(self, entries: list[AuditEntry], path: Path) -> None:
        """Write JSON export to a file."""
        content = self.to_json(entries)
        path.write_text(content, encoding="utf-8")
        logger.debug("Saved %d entries as JSON to %s", len(entries), path)

    def save_csv(self, entries: list[AuditEntry], path: Path) -> None:
        """Write CSV export to a file."""
        content = self.to_csv(entries)
        path.write_text(content, encoding="utf-8")
        logger.debug("Saved %d entries as CSV to %s", len(entries), path)

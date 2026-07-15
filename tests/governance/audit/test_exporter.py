"""Tests for AuditExporter (JSON, JSONL, CSV export)."""

from __future__ import annotations

import csv
import io
import json
import tempfile
from pathlib import Path

import pytest

from aeros.governance.audit import AuditExporter
from aeros.governance.types import AuditEntry, Severity


def _make_entries(n: int = 2) -> list[AuditEntry]:
    """Build n distinct AuditEntry objects for testing."""
    return [
        AuditEntry(
            id=f"id-{i}",
            timestamp=f"2024-01-0{i + 1}T00:00:00+00:00",
            trace_id=f"trace-{i}",
            event_type="policy_decision",
            source="rule_A",
            action="fly",
            decision="allow" if i % 2 == 0 else "deny",
            context={"index": i},
            severity=Severity.INFO if i % 2 == 0 else Severity.WARNING,
        )
        for i in range(n)
    ]


@pytest.fixture()
def exporter() -> AuditExporter:
    """Shared AuditExporter instance."""
    return AuditExporter()


@pytest.fixture()
def entries() -> list[AuditEntry]:
    """Two sample AuditEntry objects."""
    return _make_entries(2)


# ---------------------------------------------------------------------------
# to_json
# ---------------------------------------------------------------------------


def test_to_json_is_valid_json(exporter: AuditExporter, entries: list[AuditEntry]) -> None:
    """to_json should return parseable JSON."""
    output = exporter.to_json(entries)
    parsed = json.loads(output)
    assert isinstance(parsed, list)
    assert len(parsed) == 2


def test_to_json_contains_all_fields(exporter: AuditExporter, entries: list[AuditEntry]) -> None:
    """Exported JSON objects should contain all AuditEntry fields."""
    parsed = json.loads(exporter.to_json(entries))
    expected_keys = {
        "id",
        "timestamp",
        "trace_id",
        "event_type",
        "source",
        "action",
        "decision",
        "context",
        "severity",
    }
    assert set(parsed[0].keys()) == expected_keys


def test_to_json_severity_is_string(exporter: AuditExporter, entries: list[AuditEntry]) -> None:
    """Severity enum should be serialised as its string value."""
    parsed = json.loads(exporter.to_json(entries))
    assert parsed[0]["severity"] == "info"


def test_to_json_empty_list(exporter: AuditExporter) -> None:
    """to_json with empty list should return '[]'."""
    assert exporter.to_json([]) == "[]"


def test_to_json_custom_indent(exporter: AuditExporter, entries: list[AuditEntry]) -> None:
    """Custom indent parameter should be respected."""
    output = exporter.to_json(entries, indent=4)
    # 4-space indent means first field line starts with 4 spaces
    assert "    " in output


# ---------------------------------------------------------------------------
# to_jsonl
# ---------------------------------------------------------------------------


def test_to_jsonl_one_line_per_entry(exporter: AuditExporter, entries: list[AuditEntry]) -> None:
    """to_jsonl should produce exactly one JSON object per line."""
    output = exporter.to_jsonl(entries)
    lines = output.strip().splitlines()
    assert len(lines) == 2
    for line in lines:
        obj = json.loads(line)
        assert isinstance(obj, dict)
        assert "id" in obj


def test_to_jsonl_each_line_valid_json(exporter: AuditExporter, entries: list[AuditEntry]) -> None:
    """Every line in JSONL output should be independently parseable."""
    output = exporter.to_jsonl(entries)
    for line in output.splitlines():
        obj = json.loads(line)
        assert "event_type" in obj


def test_to_jsonl_empty_list(exporter: AuditExporter) -> None:
    """to_jsonl with empty list should return empty string."""
    assert exporter.to_jsonl([]) == ""


# ---------------------------------------------------------------------------
# to_csv
# ---------------------------------------------------------------------------


def test_to_csv_is_valid_csv(exporter: AuditExporter, entries: list[AuditEntry]) -> None:
    """to_csv should produce parseable CSV with correct row count."""
    output = exporter.to_csv(entries)
    reader = csv.DictReader(io.StringIO(output))
    rows = list(reader)
    assert len(rows) == 2


def test_to_csv_has_expected_headers(exporter: AuditExporter, entries: list[AuditEntry]) -> None:
    """CSV should contain all expected column headers."""
    output = exporter.to_csv(entries)
    reader = csv.DictReader(io.StringIO(output))
    expected = {
        "id",
        "timestamp",
        "trace_id",
        "event_type",
        "source",
        "action",
        "decision",
        "context",
        "severity",
    }
    assert expected.issubset(set(reader.fieldnames or []))


def test_to_csv_context_is_json_string(exporter: AuditExporter, entries: list[AuditEntry]) -> None:
    """context column in CSV should be a JSON-encoded string."""
    output = exporter.to_csv(entries)
    reader = csv.DictReader(io.StringIO(output))
    row = next(reader)
    ctx = json.loads(row["context"])
    assert isinstance(ctx, dict)


def test_to_csv_empty_list(exporter: AuditExporter) -> None:
    """to_csv with empty list should still include headers."""
    output = exporter.to_csv([])
    reader = csv.DictReader(io.StringIO(output))
    assert reader.fieldnames is not None
    assert "id" in reader.fieldnames


# ---------------------------------------------------------------------------
# save_json
# ---------------------------------------------------------------------------


def test_save_json_writes_file(exporter: AuditExporter, entries: list[AuditEntry]) -> None:
    """save_json should create a file with valid JSON content."""
    with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as f:
        path = Path(f.name)

    exporter.save_json(entries, path)
    content = path.read_text(encoding="utf-8")
    parsed = json.loads(content)
    path.unlink(missing_ok=True)

    assert isinstance(parsed, list)
    assert len(parsed) == 2


# ---------------------------------------------------------------------------
# save_csv
# ---------------------------------------------------------------------------


def test_save_csv_writes_file(exporter: AuditExporter, entries: list[AuditEntry]) -> None:
    """save_csv should create a file with valid CSV content."""
    with tempfile.NamedTemporaryFile(suffix=".csv", delete=False) as f:
        path = Path(f.name)

    exporter.save_csv(entries, path)
    content = path.read_text(encoding="utf-8")
    reader = csv.DictReader(io.StringIO(content))
    rows = list(reader)
    path.unlink(missing_ok=True)

    assert len(rows) == 2

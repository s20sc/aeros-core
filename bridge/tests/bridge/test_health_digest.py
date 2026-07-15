"""Tests for bridge.app.aeros.health_digest.

Pure-function unit tests cover:
  * Timestamp parsing (including malformed, naive, Z-suffix, offset)
  * Window / bucket clamping
  * kind_histogram bucket assignment and out-of-window discard
  * memory_time_series cumulative curve
  * build_digest one-pass composition
  * digest_to_dict JSON shape
  * Deterministic behaviour with injected ``now``

Plus integration tests for the new ``/api/health/digest`` route, on
top of the existing ``/api/health/detailed``.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from bridge.app.aeros.health_digest import (
    DEFAULT_BUCKET_SECONDS,
    DEFAULT_WINDOW_SECONDS,
    Digest,
    DigestSummary,
    Histogram,
    HistogramBucket,
    TimeSeries,
    TimeSeriesPoint,
    build_digest,
    digest_to_dict,
    kind_histogram,
    memory_time_series,
)
from bridge.app.api.routes import router


# ---------------------------------------------------------------------------
# Test record factory
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _Record:
    """Minimal stand-in for ``EpisodicRecord`` for unit tests."""

    timestamp: str
    kind: str
    intent_id: str | None = None
    summary: str = ""
    payload: dict[str, Any] | None = None


def _record(ts: datetime, kind: str, **kwargs: Any) -> _Record:
    """Build a record whose timestamp is in UTC ISO-8601 with 'Z' suffix."""
    iso = ts.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")
    return _Record(timestamp=iso, kind=kind, **kwargs)


# ---------------------------------------------------------------------------
# Timestamp parsing
# ---------------------------------------------------------------------------


class TestTimestampParsing:
    def test_z_suffix_parsed(self) -> None:
        h = kind_histogram(
            [_record(datetime(2026, 6, 15, 12, 0, 0, tzinfo=timezone.utc), "intent")],
            window_seconds=3600,
            bucket_seconds=300,
            now=datetime(2026, 6, 15, 12, 30, 0, tzinfo=timezone.utc),
        )
        assert h.unparseable_timestamps == 0
        assert sum(b.count for bucket in h.buckets for b in bucket) == 1

    def test_offset_suffix_parsed(self) -> None:
        # Same instant as 12:00Z, expressed with +00:00 suffix.
        h = kind_histogram(
            [_Record(timestamp="2026-06-15T12:00:00+00:00", kind="intent")],
            now=datetime(2026, 6, 15, 12, 30, 0, tzinfo=timezone.utc),
        )
        assert h.unparseable_timestamps == 0

    def test_naive_treated_as_utc(self) -> None:
        h = kind_histogram(
            [_Record(timestamp="2026-06-15T12:00:00", kind="intent")],
            now=datetime(2026, 6, 15, 12, 30, 0, tzinfo=timezone.utc),
        )
        assert h.unparseable_timestamps == 0
        assert sum(b.count for bucket in h.buckets for b in bucket) == 1

    def test_malformed_timestamp_counted(self) -> None:
        h = kind_histogram(
            [
                _Record(timestamp="not-a-timestamp", kind="intent"),
                _Record(timestamp="2026-06-15T12:00:00Z", kind="intent"),
            ],
            now=datetime(2026, 6, 15, 12, 30, 0, tzinfo=timezone.utc),
        )
        assert h.unparseable_timestamps == 1
        assert sum(b.count for bucket in h.buckets for b in bucket) == 1

    def test_empty_timestamp_does_not_count_as_unparseable(self) -> None:
        h = kind_histogram(
            [_Record(timestamp="", kind="intent")],
            now=datetime(2026, 6, 15, 12, 30, 0, tzinfo=timezone.utc),
        )
        # Empty string is treated as "no timestamp" — not unparseable.
        assert h.unparseable_timestamps == 0

    def test_future_timestamp_discarded(self) -> None:
        h = kind_histogram(
            [
                _record(
                    datetime(2027, 1, 1, 0, 0, 0, tzinfo=timezone.utc), "intent"
                ),
            ],
            now=datetime(2026, 6, 15, 12, 30, 0, tzinfo=timezone.utc),
        )
        # Future records are out-of-window, not counted.
        assert sum(b.count for bucket in h.buckets for b in bucket) == 0


# ---------------------------------------------------------------------------
# Clamping
# ---------------------------------------------------------------------------


class TestClamping:
    def test_window_below_minimum_clamped_up(self) -> None:
        h = kind_histogram([], window_seconds=10)
        assert h.window_seconds == 60  # _MIN_WINDOW_SECONDS

    def test_window_above_maximum_clamped_down(self) -> None:
        h = kind_histogram([], window_seconds=30 * 86_400)
        assert h.window_seconds == 7 * 86_400

    def test_bucket_below_minimum_clamped_up(self) -> None:
        ts = memory_time_series([], window_seconds=3600, bucket_seconds=0)
        assert ts.bucket_seconds == 1

    def test_bucket_above_window_clamped_down(self) -> None:
        ts = memory_time_series([], window_seconds=300, bucket_seconds=600)
        assert ts.bucket_seconds == 300

    def test_bucket_count_is_at_least_one(self) -> None:
        # With window=60 and bucket=60 we should get exactly 1 bucket.
        h = kind_histogram([], window_seconds=60, bucket_seconds=60)
        assert h.bucket_count == 1
        assert h.buckets == [[]]


# ---------------------------------------------------------------------------
# Kind histogram
# ---------------------------------------------------------------------------


class TestKindHistogram:
    def test_single_event_single_kind(self) -> None:
        now = datetime(2026, 6, 15, 12, 30, 0, tzinfo=timezone.utc)
        h = kind_histogram(
            [_record(now - timedelta(seconds=60), "intent")],
            window_seconds=600,
            bucket_seconds=300,
            now=now,
        )
        assert h.bucket_count == 2
        total = sum(b.count for bucket in h.buckets for b in bucket)
        assert total == 1
        kinds_in_buckets = {b.kind for bucket in h.buckets for b in bucket}
        assert kinds_in_buckets == {"intent"}

    def test_two_kinds_in_different_buckets(self) -> None:
        now = datetime(2026, 6, 15, 12, 30, 0, tzinfo=timezone.utc)
        h = kind_histogram(
            [
                _record(now - timedelta(seconds=500), "intent"),
                _record(now - timedelta(seconds=100), "operator_override"),
            ],
            window_seconds=600,
            bucket_seconds=300,
            now=now,
        )
        # Bucket 0 (oldest, 600-300s ago) → intent
        # Bucket 1 (newest, 0-300s ago) → operator_override
        bucket_0_kinds = {b.kind: b.count for b in h.buckets[0]}
        bucket_1_kinds = {b.kind: b.count for b in h.buckets[1]}
        assert bucket_0_kinds == {"intent": 1}
        assert bucket_1_kinds == {"operator_override": 1}

    def test_two_kinds_in_same_bucket(self) -> None:
        now = datetime(2026, 6, 15, 12, 30, 0, tzinfo=timezone.utc)
        h = kind_histogram(
            [
                _record(now - timedelta(seconds=100), "intent"),
                _record(now - timedelta(seconds=50), "intent"),
                _record(now - timedelta(seconds=20), "operator_override"),
            ],
            window_seconds=600,
            bucket_seconds=300,
            now=now,
        )
        newest = {b.kind: b.count for b in h.buckets[1]}
        assert newest == {"intent": 2, "operator_override": 1}

    def test_records_outside_window_discarded(self) -> None:
        now = datetime(2026, 6, 15, 12, 30, 0, tzinfo=timezone.utc)
        h = kind_histogram(
            [
                _record(now - timedelta(seconds=10_000), "intent"),  # way old
                _record(now - timedelta(seconds=100), "intent"),
            ],
            window_seconds=600,
            bucket_seconds=300,
            now=now,
        )
        total = sum(b.count for bucket in h.buckets for b in bucket)
        assert total == 1

    def test_kinds_sorted_alphabetically_within_bucket(self) -> None:
        now = datetime(2026, 6, 15, 12, 30, 0, tzinfo=timezone.utc)
        h = kind_histogram(
            [
                _record(now - timedelta(seconds=100), "zeta"),
                _record(now - timedelta(seconds=100), "alpha"),
                _record(now - timedelta(seconds=100), "mu"),
            ],
            window_seconds=600,
            bucket_seconds=300,
            now=now,
        )
        kinds_in_order = [b.kind for b in h.buckets[1]]
        assert kinds_in_order == ["alpha", "mu", "zeta"]

    def test_record_at_exact_cutoff_lands_in_first_bucket(self) -> None:
        now = datetime(2026, 6, 15, 12, 30, 0, tzinfo=timezone.utc)
        # 600 seconds ago is the cutoff. It should be included
        # (the bucket spans [cutoff, cutoff+size)).
        h = kind_histogram(
            [_record(now - timedelta(seconds=600), "intent")],
            window_seconds=600,
            bucket_seconds=300,
            now=now,
        )
        total = sum(b.count for bucket in h.buckets for b in bucket)
        assert total == 1

    def test_record_after_now_discarded(self) -> None:
        now = datetime(2026, 6, 15, 12, 30, 0, tzinfo=timezone.utc)
        h = kind_histogram(
            [_record(now + timedelta(seconds=10), "intent")],
            window_seconds=600,
            bucket_seconds=300,
            now=now,
        )
        total = sum(b.count for bucket in h.buckets for b in bucket)
        assert total == 0


# ---------------------------------------------------------------------------
# Memory time series
# ---------------------------------------------------------------------------


class TestMemoryTimeSeries:
    def test_cumulative_curve_increases_monotonically(self) -> None:
        now = datetime(2026, 6, 15, 12, 30, 0, tzinfo=timezone.utc)
        records = [
            _record(now - timedelta(seconds=550), "intent"),
            _record(now - timedelta(seconds=400), "intent"),
            _record(now - timedelta(seconds=200), "intent"),
        ]
        ts = memory_time_series(
            records, window_seconds=600, bucket_seconds=300, now=now
        )
        cumulatives = [p.cumulative for p in ts.points]
        # cumulative is monotonically non-decreasing
        for prev, curr in zip(cumulatives, cumulatives[1:]):
            assert curr >= prev

    def test_cumulative_equals_total_at_end(self) -> None:
        now = datetime(2026, 6, 15, 12, 30, 0, tzinfo=timezone.utc)
        records = [_record(now - timedelta(seconds=i * 10), "intent") for i in range(10)]
        ts = memory_time_series(
            records, window_seconds=600, bucket_seconds=60, now=now
        )
        # All 10 events inside the window.
        assert ts.points[-1].cumulative == 10
        assert ts.points[-1].cumulative == sum(p.count for p in ts.points)

    def test_empty_input(self) -> None:
        now = datetime(2026, 6, 15, 12, 30, 0, tzinfo=timezone.utc)
        ts = memory_time_series([], window_seconds=600, bucket_seconds=300, now=now)
        assert ts.bucket_count == 2
        assert all(p.count == 0 and p.cumulative == 0 for p in ts.points)


# ---------------------------------------------------------------------------
# build_digest
# ---------------------------------------------------------------------------


class TestBuildDigest:
    def test_summary_total_events(self) -> None:
        now = datetime(2026, 6, 15, 12, 30, 0, tzinfo=timezone.utc)
        records = [
            _record(now - timedelta(seconds=i * 30), "intent") for i in range(5)
        ]
        d = build_digest(records, window_seconds=600, bucket_seconds=60, now=now)
        assert d.summary.total_events == 5
        assert d.summary.unique_kinds == 1
        assert d.summary.top_kinds == [("intent", 5)]

    def test_top_kinds_sorted_by_count(self) -> None:
        now = datetime(2026, 6, 15, 12, 30, 0, tzinfo=timezone.utc)
        records = (
            [_record(now - timedelta(seconds=i), "intent") for i in range(5)]
            + [_record(now - timedelta(seconds=i), "operator_override") for i in range(3)]
            + [_record(now - timedelta(seconds=i), "recovery") for i in range(2)]
        )
        d = build_digest(records, window_seconds=600, bucket_seconds=60, now=now)
        kinds_in_order = [k for k, _ in d.summary.top_kinds]
        assert kinds_in_order[:3] == ["intent", "operator_override", "recovery"]

    def test_oldest_and_newest_timestamps(self) -> None:
        now = datetime(2026, 6, 15, 12, 30, 0, tzinfo=timezone.utc)
        records = [
            _record(now - timedelta(seconds=500), "intent"),
            _record(now - timedelta(seconds=100), "intent"),
        ]
        d = build_digest(records, window_seconds=600, bucket_seconds=300, now=now)
        assert d.summary.oldest_timestamp is not None
        assert d.summary.newest_timestamp is not None
        assert d.summary.oldest_timestamp.endswith("Z")
        assert d.summary.newest_timestamp.endswith("Z")

    def test_growth_rate_per_minute(self) -> None:
        now = datetime(2026, 6, 15, 12, 30, 0, tzinfo=timezone.utc)
        # 60 events in a 10-minute (600s) window → 6 per minute.
        records = [_record(now - timedelta(seconds=i), "intent") for i in range(60)]
        d = build_digest(records, window_seconds=600, bucket_seconds=60, now=now)
        # All 60 events are within 0-60s ago, so they're all in the
        # newest bucket — but total_events is still 60.
        assert d.summary.total_events == 60
        # 60 events / 10 minutes = 6 per minute.
        assert d.summary.growth_rate_per_minute == pytest.approx(6.0)

    def test_growth_rate_zero_for_empty(self) -> None:
        now = datetime(2026, 6, 15, 12, 30, 0, tzinfo=timezone.utc)
        d = build_digest([], now=now)
        assert d.summary.growth_rate_per_minute == 0.0

    def test_returns_digest_dataclass(self) -> None:
        now = datetime(2026, 6, 15, 12, 30, 0, tzinfo=timezone.utc)
        d = build_digest([], now=now)
        assert isinstance(d, Digest)
        assert isinstance(d.summary, DigestSummary)
        assert isinstance(d.histogram, Histogram)
        assert isinstance(d.time_series, TimeSeries)

    def test_window_bucket_propagated(self) -> None:
        now = datetime(2026, 6, 15, 12, 30, 0, tzinfo=timezone.utc)
        d = build_digest(
            [], window_seconds=1800, bucket_seconds=120, now=now
        )
        assert d.window_seconds == 1800
        assert d.bucket_seconds == 120
        assert d.histogram.bucket_count == 15


# ---------------------------------------------------------------------------
# digest_to_dict
# ---------------------------------------------------------------------------


class TestDigestToDict:
    def test_keys_present(self) -> None:
        now = datetime(2026, 6, 15, 12, 30, 0, tzinfo=timezone.utc)
        d = build_digest([], now=now)
        wire = digest_to_dict(d)
        assert set(wire.keys()) == {
            "window_seconds",
            "bucket_seconds",
            "summary",
            "histogram",
            "time_series",
        }

    def test_summary_subkeys(self) -> None:
        now = datetime(2026, 6, 15, 12, 30, 0, tzinfo=timezone.utc)
        d = build_digest([], now=now)
        wire = digest_to_dict(d)
        assert set(wire["summary"].keys()) == {
            "total_events",
            "unique_kinds",
            "top_kinds",
            "oldest_timestamp",
            "newest_timestamp",
            "growth_rate_per_minute",
        }

    def test_histogram_buckets_aligned_to_count(self) -> None:
        now = datetime(2026, 6, 15, 12, 30, 0, tzinfo=timezone.utc)
        records = [_record(now - timedelta(seconds=i * 10), "intent") for i in range(5)]
        d = build_digest(records, window_seconds=600, bucket_seconds=60, now=now)
        wire = digest_to_dict(d)
        # Number of bucket entries equals bucket_count.
        assert len(wire["histogram"]["buckets"]) == d.histogram.bucket_count
        # Cumulative matches across the curve.
        cumulatives = [p["cumulative"] for p in wire["time_series"]["points"]]
        assert cumulatives[-1] == 5

    def test_top_kinds_serialised_as_dicts(self) -> None:
        now = datetime(2026, 6, 15, 12, 30, 0, tzinfo=timezone.utc)
        records = [_record(now - timedelta(seconds=i), "intent") for i in range(3)]
        d = build_digest(records, now=now)
        wire = digest_to_dict(d)
        assert wire["summary"]["top_kinds"] == [{"kind": "intent", "count": 3}]


# ---------------------------------------------------------------------------
# Integration with /api/health/digest route
# ---------------------------------------------------------------------------


def _build_test_app() -> FastAPI:
    """Mirror the _build_test_app from test_health_endpoint.py — minimal
    FastAPI app with router and enough state to exercise the digest route."""
    import threading
    from unittest.mock import MagicMock

    app = FastAPI()
    app.include_router(router, prefix="/api")
    app.state.execution_store = {}
    app.state.execution_store_lock = threading.Lock()
    app.state.execution_store_max = 100
    app.state.active_ecm_versions = {
        "perception.locate_object": "1.1.0",
        "manipulation.grasp": "1.0.0",
    }
    app.state.known_ecm_versions = {
        "perception.locate_object": ["1.0.0", "1.1.0"],
        "manipulation.grasp": ["1.0.0"],
    }
    app.state.robot_backend = "MockRobot"
    agent = MagicMock()
    agent.identity_hash = "abc123" * 10
    agent.identity_drift.return_value = 0.0
    agent.episodic.recent.return_value = []
    app.state.persistent_agent = agent
    app.state.evolution_audit = []
    return app


class TestHealthDigestEndpoint:
    def test_endpoint_returns_200(self) -> None:
        app = _build_test_app()
        client = TestClient(app)
        resp = client.get("/api/health/digest")
        assert resp.status_code == 200

    def test_endpoint_returns_digest_shape(self) -> None:
        app = _build_test_app()
        client = TestClient(app)
        body = client.get("/api/health/digest").json()
        assert "summary" in body
        assert "histogram" in body
        assert "time_series" in body
        assert "window_seconds" in body
        assert "bucket_seconds" in body

    def test_endpoint_window_and_bucket_params(self) -> None:
        app = _build_test_app()
        client = TestClient(app)
        body = client.get("/api/health/digest?window_seconds=600&bucket_seconds=60").json()
        assert body["window_seconds"] == 600
        assert body["bucket_seconds"] == 60
        # 600s / 60s = 10 buckets
        assert body["histogram"]["bucket_count"] == 10

    def test_endpoint_window_clamped(self) -> None:
        app = _build_test_app()
        client = TestClient(app)
        body = client.get("/api/health/digest?window_seconds=10").json()
        # Sub-minute → clamped to 60
        assert body["window_seconds"] == 60

    def test_endpoint_empty_episodic(self) -> None:
        app = _build_test_app()
        app.state.persistent_agent.episodic.recent.return_value = []
        client = TestClient(app)
        body = client.get("/api/health/digest").json()
        assert body["summary"]["total_events"] == 0
        assert body["summary"]["growth_rate_per_minute"] == 0.0

    def test_endpoint_populated_episodic(self) -> None:
        app = _build_test_app()
        now = datetime.now(timezone.utc)
        # Build 30 fake records over the last 30 minutes.
        fake = []
        for i in range(30):
            ts = (now - timedelta(seconds=i * 60)).isoformat().replace("+00:00", "Z")
            fake.append(_Record(timestamp=ts, kind="intent"))
        app.state.persistent_agent.episodic.recent.return_value = fake

        client = TestClient(app)
        body = client.get("/api/health/digest?window_seconds=3600&bucket_seconds=300").json()
        # 30 events over 60 minutes → 0.5 per minute
        assert body["summary"]["total_events"] == 30
        assert body["summary"]["growth_rate_per_minute"] == pytest.approx(0.5)

    def test_endpoint_no_persistent_agent_503_safe(self) -> None:
        """Missing agent must NOT 500."""
        app = _build_test_app()
        del app.state.persistent_agent
        client = TestClient(app)
        resp = client.get("/api/health/digest")
        assert resp.status_code == 200
        body = resp.json()
        assert body["summary"]["total_events"] == 0

    def test_endpoint_does_not_break_existing_health_detailed(self) -> None:
        """Sanity: adding the digest route must not regress
        /api/health/detailed. The surface is aggregate-only:
        the per-record ``recent_audit`` section is intentionally gone."""
        app = _build_test_app()
        client = TestClient(app)
        resp = client.get("/api/health/detailed")
        assert resp.status_code == 200
        body = resp.json()
        for key in ("ecm_status", "memory_trends", "evolution_audit"):
            assert key in body
        assert "recent_audit" not in body


# ---------------------------------------------------------------------------
# Default constants
# ---------------------------------------------------------------------------


def test_default_window_is_one_hour() -> None:
    assert DEFAULT_WINDOW_SECONDS == 3600


def test_default_bucket_is_five_minutes() -> None:
    assert DEFAULT_BUCKET_SECONDS == 300

"""Tests for the AnalyticsService."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest

from aeros.marketplace.analytics import AnalyticsService


def _now_iso() -> str:
    return datetime.now(UTC).isoformat()


def _days_ago(n: int) -> str:
    return (datetime.now(UTC) - timedelta(days=n)).isoformat()


@pytest.fixture
def service() -> AnalyticsService:
    return AnalyticsService()


class TestRecordAndGetStats:
    def test_record_and_get_stats(self, service: AnalyticsService) -> None:
        """Recorded invocations appear in get_stats."""
        service.record_invocation("pkg-a", "consumer-1", latency_ms=100.0, failed=False)
        service.record_invocation("pkg-a", "consumer-1", latency_ms=200.0, failed=False)
        stats = service.get_stats("pkg-a")
        assert stats.package_id == "pkg-a"
        assert stats.invocations_30d == 2

    def test_empty_stats_for_unknown_package(self, service: AnalyticsService) -> None:
        """get_stats returns zero values for unknown package."""
        stats = service.get_stats("nonexistent")
        assert stats.invocations_30d == 0
        assert stats.p99_latency_ms == 0.0
        assert stats.failure_rate == 0.0

    def test_failure_rate_calculation(self, service: AnalyticsService) -> None:
        """Failure rate is computed as failed/total."""
        service.record_invocation("pkg-a", "consumer-1", latency_ms=50.0, failed=False)
        service.record_invocation("pkg-a", "consumer-1", latency_ms=50.0, failed=True)
        service.record_invocation("pkg-a", "consumer-1", latency_ms=50.0, failed=True)
        stats = service.get_stats("pkg-a")
        assert abs(stats.failure_rate - 2 / 3) < 0.01

    def test_30_day_window_filters_old_events(self, service: AnalyticsService) -> None:
        """Events older than 30 days are excluded from stats."""
        old_ts = _days_ago(31)
        recent_ts = _days_ago(1)
        service.record_invocation(
            "pkg-a", "consumer-1", latency_ms=100.0, failed=False, timestamp=old_ts
        )
        service.record_invocation(
            "pkg-a", "consumer-1", latency_ms=100.0, failed=False, timestamp=recent_ts
        )
        stats = service.get_stats("pkg-a")
        assert stats.invocations_30d == 1

    def test_p99_latency_computed(self, service: AnalyticsService) -> None:
        """p99 latency is approximately correct for a set of samples."""
        latencies = [float(i) for i in range(1, 101)]  # 1ms to 100ms
        for lat in latencies:
            service.record_invocation("pkg-a", "consumer-1", latency_ms=lat, failed=False)
        stats = service.get_stats("pkg-a")
        # p99 of 1..100 should be 99
        assert stats.p99_latency_ms == 99.0

    def test_top_consumers_ordered_by_count(self, service: AnalyticsService) -> None:
        """top_consumers lists consumers by descending invocation count."""
        for _ in range(5):
            service.record_invocation("pkg-a", "consumer-heavy", latency_ms=10.0, failed=False)
        for _ in range(2):
            service.record_invocation("pkg-a", "consumer-light", latency_ms=10.0, failed=False)
        stats = service.get_stats("pkg-a")
        assert stats.top_consumers[0] == "consumer-heavy"

    def test_clear_removes_events(self, service: AnalyticsService) -> None:
        """clear() removes all events for a package."""
        service.record_invocation("pkg-a", "consumer-1", latency_ms=50.0, failed=False)
        service.clear("pkg-a")
        stats = service.get_stats("pkg-a")
        assert stats.invocations_30d == 0

    def test_get_stats_bulk(self, service: AnalyticsService) -> None:
        """get_stats_bulk returns stats for multiple packages."""
        service.record_invocation("pkg-a", "consumer-1", latency_ms=50.0, failed=False)
        service.record_invocation("pkg-b", "consumer-1", latency_ms=80.0, failed=True)
        bulk = service.get_stats_bulk(["pkg-a", "pkg-b"])
        assert bulk["pkg-a"].invocations_30d == 1
        assert bulk["pkg-b"].failure_rate == 1.0

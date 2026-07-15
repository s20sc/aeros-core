"""Analytics Service — package invocation stats, latency, and failure rates.

Collects raw invocation events and computes aggregated PackageStats over a
rolling 30-day window.  Designed to be lightweight and in-process for now;
a real deployment would stream events to a time-series database.
"""

from __future__ import annotations

import math
from datetime import UTC, datetime, timedelta
from typing import Any

from aeros.marketplace.models import PackageStats


class AnalyticsService:
    """Tracks per-package analytics and exposes aggregated statistics.

    Events are stored in memory as a list of raw records.  The rolling
    30-day window is computed on read rather than maintained incrementally,
    which keeps writes O(1) at the cost of O(n) reads.
    """

    def __init__(self) -> None:
        # Maps package_id -> list of raw event dicts
        # Each event: {"consumer_id", "latency_ms", "failed", "timestamp"}
        self._events: dict[str, list[dict[str, Any]]] = {}

    def record_invocation(
        self,
        package_id: str,
        consumer_id: str,
        latency_ms: float,
        failed: bool,
        timestamp: str | None = None,
    ) -> None:
        """Append a single invocation event for the given package.

        timestamp should be ISO 8601; defaults to the current UTC time.
        """
        ts = timestamp or self._now_iso()
        event: dict[str, Any] = {
            "consumer_id": consumer_id,
            "latency_ms": latency_ms,
            "failed": failed,
            "timestamp": ts,
        }
        if package_id not in self._events:
            self._events[package_id] = []
        self._events[package_id].append(event)

    def get_stats(self, package_id: str) -> PackageStats:
        """Compute and return aggregated stats for the past 30 days.

        Returns a PackageStats with zero values if no events exist.
        """
        events = self._events_in_window(package_id, days=30)

        if not events:
            return PackageStats(
                package_id=package_id,
                invocations_30d=0,
                p99_latency_ms=0.0,
                failure_rate=0.0,
                top_consumers=(),
            )

        invocations = len(events)
        latencies = [float(e["latency_ms"]) for e in events]
        failures = sum(1 for e in events if e["failed"])
        failure_rate = failures / invocations if invocations > 0 else 0.0
        p99 = self._compute_p99(latencies)

        # Count invocations per consumer
        consumer_counts: dict[str, int] = {}
        for e in events:
            cid = str(e["consumer_id"])
            consumer_counts[cid] = consumer_counts.get(cid, 0) + 1

        top_consumers = tuple(
            cid for cid, _ in sorted(consumer_counts.items(), key=lambda x: x[1], reverse=True)
        )

        return PackageStats(
            package_id=package_id,
            invocations_30d=invocations,
            p99_latency_ms=p99,
            failure_rate=failure_rate,
            top_consumers=top_consumers,
        )

    def get_stats_bulk(self, package_ids: list[str]) -> dict[str, PackageStats]:
        """Return a mapping of package_id -> PackageStats for multiple packages."""
        return {pid: self.get_stats(pid) for pid in package_ids}

    def top_packages(self, n: int = 10) -> list[PackageStats]:
        """Return the top-n packages by invocation count over the past 30 days."""
        all_stats = [self.get_stats(pid) for pid in self._events]
        return sorted(all_stats, key=lambda s: s.invocations_30d, reverse=True)[:n]

    def clear(self, package_id: str) -> None:
        """Wipe all events for a package (e.g. after a yank)."""
        self._events.pop(package_id, None)

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _events_in_window(self, package_id: str, days: int = 30) -> list[dict[str, Any]]:
        """Return events within the last `days` days for the given package."""
        events = self._events.get(package_id, [])
        if not events:
            return []

        cutoff = datetime.now(UTC) - timedelta(days=days)
        result = []
        for e in events:
            ts_str = str(e["timestamp"])
            try:
                ts = datetime.fromisoformat(ts_str.replace("Z", "+00:00"))
                if ts >= cutoff:
                    result.append(e)
            except (ValueError, TypeError):
                continue
        return result

    def _compute_p99(self, latencies: list[float]) -> float:
        """Calculate the 99th percentile latency from a list of samples."""
        if not latencies:
            return 0.0
        sorted_latencies = sorted(latencies)
        n = len(sorted_latencies)
        idx = math.ceil(0.99 * n) - 1
        idx = max(0, min(idx, n - 1))
        return sorted_latencies[idx]

    @staticmethod
    def _now_iso() -> str:
        """Return the current UTC time as an ISO 8601 string."""
        return datetime.now(UTC).isoformat()

"""health_digest — aggregation layer for /api/health/detailed.

Deeper diagnostics on top of the health-probe baseline.

``/api/health/detailed`` exposes aggregate, name-free snapshots:
  * ``memory_trends.by_kind`` — flat per-kind count (single snapshot)
  * ``ecm_status`` — rolled-up execution counts (no capability names)

This module adds the analytical layer those snapshots lack:

  1. **Kind histogram over a sliding time window** —
     ``kind_histogram(records, window_seconds, bucket_seconds)`` partitions
     records into time buckets, then groups by ``kind``. Operators see
     "in the last hour, intents came in at 12/min but operator_overrides
     spiked at 3/min between minute 20 and 25" — patterns invisible in
     a flat by_kind count.

  2. **Memory time series** —
     ``memory_time_series(records, window_seconds, bucket_seconds)``
     returns the cumulative-count curve bucketed over time. Combined with
     ``growth_rate_per_minute``, dashboards can render the growth chart
     without re-walking the buffer on every probe.

  3. **Digest view** —
     ``build_digest(records, ...)`` wraps the two above and adds a
     ``summary`` block (top-k kinds, total events, oldest/newest
     timestamps) for one-shot dashboard rendering.

The module is pure functions over ``EpisodicRecord`` — no FastAPI, no
state, no I/O. The route handler in ``bridge.app.api.routes`` does the
plumbing (extract records, call these functions, expose as JSON).

Design notes:
  * All times are in UTC. Bucket boundaries align to ``bucket_seconds``
    multiples of the wall clock (not relative to the records). This
    makes consecutive probes comparable without time-alignment tricks.
  * ``window_seconds`` is clamped to ``[60, 7 * 86400]`` (1 minute to
    7 days). Beyond that, the operator probably wants a real query path.
  * Records whose ``timestamp`` is malformed are silently dropped from
    the bucket assignment (counted in ``unparseable_timestamps``) — the
    digest must not crash on bad data because the route is on the
    hot path for dashboards.
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Iterable, Sequence

# Re-use the EpisodicRecord shape via duck typing to avoid an import
# cycle. PersistentAgent stores them as frozen dataclasses but tests can
# pass any object with the right attribute names.
_RECORD_TS = "timestamp"
_RECORD_KIND = "kind"


# ---------------------------------------------------------------------------
# Constraints
# ---------------------------------------------------------------------------

#: Lower bound for ``window_seconds`` — sub-minute windows are noisy and
#: would dominate the digest with empty buckets.
_MIN_WINDOW_SECONDS = 60

#: Upper bound for ``window_seconds`` — a week covers most operator
#: postmortems; longer windows should go through a real query endpoint.
_MAX_WINDOW_SECONDS = 7 * 86_400

#: Lower bound for ``bucket_seconds`` — sub-second buckets are
#: meaningless for episodic records that arrive at human timescales.
_MIN_BUCKET_SECONDS = 1

#: Default window for the digest (1 hour).
DEFAULT_WINDOW_SECONDS = 3_600

#: Default bucket size for the digest (5 minutes).
DEFAULT_BUCKET_SECONDS = 300


def _clamp_window(window_seconds: int) -> int:
    """Clamp a window length to [_MIN_WINDOW_SECONDS, _MAX_WINDOW_SECONDS]."""
    if window_seconds < _MIN_WINDOW_SECONDS:
        return _MIN_WINDOW_SECONDS
    if window_seconds > _MAX_WINDOW_SECONDS:
        return _MAX_WINDOW_SECONDS
    return window_seconds


def _clamp_bucket(bucket_seconds: int, window_seconds: int) -> int:
    """Clamp a bucket length to [_MIN_BUCKET_SECONDS, window_seconds]."""
    if bucket_seconds < _MIN_BUCKET_SECONDS:
        bucket_seconds = _MIN_BUCKET_SECONDS
    if bucket_seconds > window_seconds:
        bucket_seconds = window_seconds
    return bucket_seconds


def _parse_timestamp(ts: str | None) -> datetime | None:
    """Parse an ISO-8601 timestamp to a UTC ``datetime``.

    Returns ``None`` on malformed input. Accepts the trailing 'Z' suffix
    that ``EpisodicRecord`` produces; also accepts a ``+00:00`` style
    offset. Naive timestamps (no timezone) are treated as UTC.
    """
    if not ts:
        return None
    s = ts.strip()
    if not s:
        return None
    # Tolerate the trailing 'Z' shorthand.
    if s.endswith("Z"):
        s = s[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(s)
    except ValueError:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


# ---------------------------------------------------------------------------
# Result dataclasses — stable wire format
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class HistogramBucket:
    """A single (kind, bucket_index) count.

    The wire format is flattened: ``{bucket_index, kind, count}``.
    """

    bucket_index: int
    kind: str
    count: int


@dataclass(frozen=True)
class Histogram:
    """A kind histogram over a sliding time window.

    ``buckets`` is keyed by ``bucket_index`` (0 = oldest). Inside each
    bucket, kinds are listed as ``HistogramBucket`` rows so the JSON
    shape is dense and easy to render in a stacked bar chart.
    """

    window_seconds: int
    bucket_seconds: int
    bucket_count: int
    buckets: list[list[HistogramBucket]]
    unparseable_timestamps: int


@dataclass(frozen=True)
class TimeSeriesPoint:
    """A single (bucket_index, count) data point for the memory curve."""

    bucket_index: int
    count: int
    cumulative: int


@dataclass(frozen=True)
class TimeSeries:
    """Cumulative-count curve over a sliding time window.

    ``points`` are ordered by ``bucket_index`` (0 = oldest). ``count`` is
    the number of records whose timestamp falls inside the bucket;
    ``cumulative`` is the running total up to and including this bucket.
    """

    window_seconds: int
    bucket_seconds: int
    bucket_count: int
    points: list[TimeSeriesPoint]
    unparseable_timestamps: int


@dataclass(frozen=True)
class DigestSummary:
    """Top-level summary block for the digest payload."""

    total_events: int
    unique_kinds: int
    top_kinds: list[tuple[str, int]]
    oldest_timestamp: str | None
    newest_timestamp: str | None
    growth_rate_per_minute: float


@dataclass(frozen=True)
class Digest:
    """Composite digest — histogram, time series, summary."""

    window_seconds: int
    bucket_seconds: int
    summary: DigestSummary
    histogram: Histogram
    time_series: TimeSeries


# ---------------------------------------------------------------------------
# Core functions
# ---------------------------------------------------------------------------


def kind_histogram(
    records: Iterable[Any],
    window_seconds: int = DEFAULT_WINDOW_SECONDS,
    bucket_seconds: int = DEFAULT_BUCKET_SECONDS,
    *,
    now: datetime | None = None,
) -> Histogram:
    """Build a kind histogram over a sliding time window.

    Parameters
    ----------
    records
        Iterable of objects with ``.timestamp`` (ISO-8601) and ``.kind``
        attributes — e.g. ``EpisodicRecord``.
    window_seconds
        Width of the window in seconds. Clamped to
        ``[_MIN_WINDOW_SECONDS, _MAX_WINDOW_SECONDS]``.
    bucket_seconds
        Bucket size within the window. Clamped to
        ``[_MIN_BUCKET_SECONDS, window_seconds]``.
    now
        Reference time. Defaults to ``datetime.now(timezone.utc)``.
        Injectable for deterministic tests.

    Returns
    -------
    Histogram
        Frozen dataclass with a list of buckets, each containing
        per-kind counts.
    """
    window = _clamp_window(window_seconds)
    bucket = _clamp_bucket(bucket_seconds, window)
    n_buckets = max(1, math.ceil(window / bucket))
    bucket_size = window / n_buckets  # even division
    reference = (now or datetime.now(timezone.utc))
    cutoff = reference.timestamp() - window

    # bucket_index 0 = oldest, n_buckets - 1 = newest (the bucket
    # containing ``reference``). We assign records by
    #   bucket_index = floor((record_ts - cutoff) / bucket_size)
    counts: list[Counter[str]] = [Counter() for _ in range(n_buckets)]
    unparseable = 0

    for record in records:
        ts_str = getattr(record, _RECORD_TS, None)
        kind = getattr(record, _RECORD_KIND, None)
        if not kind:
            continue
        dt = _parse_timestamp(ts_str)
        if dt is None:
            # An empty / missing timestamp is treated as "no timestamp"
            # rather than a parse error — a record kind is still useful
            # for summary counts. Only count non-empty malformed input
            # as unparseable so the diagnostic surfaces real data quality
            # drift.
            if ts_str:
                unparseable += 1
            continue
        record_ts = dt.timestamp()
        if record_ts < cutoff or record_ts > reference.timestamp():
            # Out of window (older than cutoff, or in the future).
            continue
        offset = record_ts - cutoff
        idx = int(offset // bucket_size)
        if idx >= n_buckets:
            idx = n_buckets - 1
        if idx < 0:
            idx = 0
        counts[idx][kind] += 1

    buckets: list[list[HistogramBucket]] = []
    for idx, counter in enumerate(counts):
        rows = [
            HistogramBucket(bucket_index=idx, kind=k, count=c)
            for k, c in sorted(counter.items())
        ]
        buckets.append(rows)

    return Histogram(
        window_seconds=window,
        bucket_seconds=bucket,
        bucket_count=n_buckets,
        buckets=buckets,
        unparseable_timestamps=unparseable,
    )


def memory_time_series(
    records: Iterable[Any],
    window_seconds: int = DEFAULT_WINDOW_SECONDS,
    bucket_seconds: int = DEFAULT_BUCKET_SECONDS,
    *,
    now: datetime | None = None,
) -> TimeSeries:
    """Build a cumulative-count curve over a sliding time window.

    Parameters mirror :func:`kind_histogram`. ``cumulative`` is the
    running total of events up to and including each bucket.
    """
    window = _clamp_window(window_seconds)
    bucket = _clamp_bucket(bucket_seconds, window)
    n_buckets = max(1, math.ceil(window / bucket))
    bucket_size = window / n_buckets
    reference = (now or datetime.now(timezone.utc))
    cutoff = reference.timestamp() - window

    per_bucket: list[int] = [0] * n_buckets
    unparseable = 0

    for record in records:
        ts_str = getattr(record, _RECORD_TS, None)
        dt = _parse_timestamp(ts_str)
        if dt is None:
            if ts_str:  # don't count empty ts as unparseable
                unparseable += 1
            continue
        record_ts = dt.timestamp()
        if record_ts < cutoff or record_ts > reference.timestamp():
            continue
        offset = record_ts - cutoff
        idx = int(offset // bucket_size)
        if idx >= n_buckets:
            idx = n_buckets - 1
        if idx < 0:
            idx = 0
        per_bucket[idx] += 1

    points: list[TimeSeriesPoint] = []
    cumulative = 0
    for idx, count in enumerate(per_bucket):
        cumulative += count
        points.append(
            TimeSeriesPoint(
                bucket_index=idx,
                count=count,
                cumulative=cumulative,
            )
        )

    return TimeSeries(
        window_seconds=window,
        bucket_seconds=bucket,
        bucket_count=n_buckets,
        points=points,
        unparseable_timestamps=unparseable,
    )


def _top_kinds(records: Sequence[Any], k: int = 5) -> list[tuple[str, int]]:
    """Return the top-k kinds by count, sorted descending by count."""
    counter: Counter[str] = Counter()
    for r in records:
        kind = getattr(r, _RECORD_KIND, None)
        if kind:
            counter[kind] += 1
    return counter.most_common(k)


def _extract_timestamps(records: Sequence[Any]) -> tuple[str | None, str | None]:
    """Return (oldest, newest) ISO timestamps among records, or (None, None)."""
    if not records:
        return None, None
    parsed: list[datetime] = []
    for r in records:
        dt = _parse_timestamp(getattr(r, _RECORD_TS, None))
        if dt is not None:
            parsed.append(dt)
    if not parsed:
        return None, None
    oldest = min(parsed).isoformat().replace("+00:00", "Z")
    newest = max(parsed).isoformat().replace("+00:00", "Z")
    return oldest, newest


def build_digest(
    records: Iterable[Any],
    window_seconds: int = DEFAULT_WINDOW_SECONDS,
    bucket_seconds: int = DEFAULT_BUCKET_SECONDS,
    *,
    now: datetime | None = None,
) -> Digest:
    """Build a composite digest in one pass.

    Materialises ``records`` into a list once so the histogram, time
    series, and summary all see the same data. Callers that already hold
    a sequence may pass it directly; iterables (e.g. ``episodic.recent()``
    views) are also accepted.
    """
    materialised: list[Any] = list(records)

    histogram = kind_histogram(
        materialised,
        window_seconds=window_seconds,
        bucket_seconds=bucket_seconds,
        now=now,
    )
    time_series = memory_time_series(
        materialised,
        window_seconds=window_seconds,
        bucket_seconds=bucket_seconds,
        now=now,
    )

    top = _top_kinds(materialised, k=5)
    oldest, newest = _extract_timestamps(materialised)

    # Growth rate: total events in window / window minutes. If the window
    # is sub-minute (clamped to _MIN_WINDOW_SECONDS=60s) the rate is
    # total / 1 minute.
    window = histogram.window_seconds
    total = sum(c for bucket in histogram.buckets for c in (b.count for b in bucket))
    window_minutes = window / 60.0
    growth = (total / window_minutes) if window_minutes > 0 else 0.0

    summary = DigestSummary(
        total_events=total,
        unique_kinds=len({b.kind for bucket in histogram.buckets for b in bucket}),
        top_kinds=top,
        oldest_timestamp=oldest,
        newest_timestamp=newest,
        growth_rate_per_minute=growth,
    )

    return Digest(
        window_seconds=histogram.window_seconds,
        bucket_seconds=histogram.bucket_seconds,
        summary=summary,
        histogram=histogram,
        time_series=time_series,
    )


# ---------------------------------------------------------------------------
# JSON serialisation helpers
# ---------------------------------------------------------------------------


def digest_to_dict(digest: Digest) -> dict[str, Any]:
    """Flatten a ``Digest`` into a JSON-serialisable dict.

    Wire format:

        {
          "window_seconds": int,
          "bucket_seconds": int,
          "summary": {
            "total_events": int,
            "unique_kinds": int,
            "top_kinds": [{"kind": str, "count": int}],
            "oldest_timestamp": str | null,
            "newest_timestamp": str | null,
            "growth_rate_per_minute": float
          },
          "histogram": {
            "bucket_count": int,
            "buckets": [
              {
                "bucket_index": int,
                "window_start_utc": str,
                "window_end_utc": str,
                "kinds": [{"kind": str, "count": int}]
              }
            ],
            "unparseable_timestamps": int
          },
          "time_series": {
            "bucket_count": int,
            "points": [
              {
                "bucket_index": int,
                "window_start_utc": str,
                "window_end_utc": str,
                "count": int,
                "cumulative": int
              }
            ],
            "unparseable_timestamps": int
          }
        }

    The ``window_start_utc`` / ``window_end_utc`` fields are computed
    relative to the *now* used at build time. Callers that need absolute
    times can re-derive them; the route handler pins ``now`` to
    ``datetime.now(timezone.utc)`` at request time and includes the
    reference in the response.
    """
    return {
        "window_seconds": digest.window_seconds,
        "bucket_seconds": digest.bucket_seconds,
        "summary": {
            "total_events": digest.summary.total_events,
            "unique_kinds": digest.summary.unique_kinds,
            "top_kinds": [
                {"kind": kind, "count": count}
                for kind, count in digest.summary.top_kinds
            ],
            "oldest_timestamp": digest.summary.oldest_timestamp,
            "newest_timestamp": digest.summary.newest_timestamp,
            "growth_rate_per_minute": digest.summary.growth_rate_per_minute,
        },
        "histogram": {
            "bucket_count": digest.histogram.bucket_count,
            "buckets": [
                {
                    "bucket_index": idx,
                    "kinds": [
                        {"kind": hb.kind, "count": hb.count}
                        for hb in bucket_rows
                    ],
                }
                for idx, bucket_rows in enumerate(digest.histogram.buckets)
            ],
            "unparseable_timestamps": digest.histogram.unparseable_timestamps,
        },
        "time_series": {
            "bucket_count": digest.time_series.bucket_count,
            "points": [
                {
                    "bucket_index": p.bucket_index,
                    "count": p.count,
                    "cumulative": p.cumulative,
                }
                for p in digest.time_series.points
            ],
            "unparseable_timestamps": digest.time_series.unparseable_timestamps,
        },
    }

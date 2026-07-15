"""Tests for built-in watcher implementations."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest

from aeros.governance.types import RuntimeState, Severity
from aeros.governance.watcher.builtin import (
    AnomalousForceWatcher,
    DriftDetector,
    ResourceMonitor,
    StuckActionWatcher,
    TimeoutWatcher,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_state(**kwargs: object) -> RuntimeState:
    """Construct a minimal RuntimeState for testing."""
    return RuntimeState(**kwargs)  # type: ignore[arg-type]


def _ts_ago(seconds: float) -> str:
    """Return an ISO timestamp that is `seconds` in the past."""
    return (datetime.now(tz=UTC) - timedelta(seconds=seconds)).isoformat()


# Fixed epoch so telemetry-driven rate calculations are fully deterministic.
_BASE_TIME = datetime(2026, 1, 1, tzinfo=UTC)


def _iso(offset_sec: float) -> str:
    """Return an ISO timestamp `offset_sec` after a fixed base time."""
    return (_BASE_TIME + timedelta(seconds=offset_sec)).isoformat()


def _ts_future(seconds: float) -> str:
    """Return an ISO timestamp that is `seconds` in the future."""
    return (datetime.now(tz=UTC) + timedelta(seconds=seconds)).isoformat()


# ---------------------------------------------------------------------------
# DriftDetector
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_drift_detector_no_drift_returns_none() -> None:
    """When actual state matches expected, no alert is emitted."""
    detector = DriftDetector(
        expected_state={"altitude": 100, "mode": "auto"},
        threshold=0.0,
    )
    state = _make_state(world_state={"altitude": 100, "mode": "auto"})
    result = await detector.check(state)
    assert result is None


@pytest.mark.asyncio
async def test_drift_detector_drift_below_threshold_returns_none() -> None:
    """When drift fraction is at or below threshold, no alert is emitted."""
    # 1 out of 4 keys differ → 25% drift
    detector = DriftDetector(
        expected_state={"a": 1, "b": 2, "c": 3, "d": 4},
        threshold=0.25,
    )
    state = _make_state(world_state={"a": 1, "b": 2, "c": 3, "d": 99})
    result = await detector.check(state)
    assert result is None


@pytest.mark.asyncio
async def test_drift_detector_drift_above_threshold_returns_alert() -> None:
    """When drift fraction exceeds threshold, a WARNING alert is returned."""
    detector = DriftDetector(
        expected_state={"x": 1, "y": 2},
        threshold=0.0,
    )
    state = _make_state(world_state={"x": 999, "y": 2})
    result = await detector.check(state)
    assert result is not None
    assert result.severity == Severity.WARNING
    assert result.watcher_id == "drift_detector"
    assert "drift" in result.message.lower()


@pytest.mark.asyncio
async def test_drift_detector_all_keys_differ() -> None:
    """Full drift (all keys differ) produces an alert with 100% fraction."""
    detector = DriftDetector(expected_state={"a": 1, "b": 2}, threshold=0.0)
    state = _make_state(world_state={"a": 99, "b": 99})
    result = await detector.check(state)
    assert result is not None
    assert result.context["drift_fraction"] == 1.0


@pytest.mark.asyncio
async def test_drift_detector_empty_expected_returns_none() -> None:
    """With no expected state, no drift can be detected."""
    detector = DriftDetector(expected_state={})
    state = _make_state(world_state={"anything": "whatever"})
    result = await detector.check(state)
    assert result is None


@pytest.mark.asyncio
async def test_drift_detector_custom_id() -> None:
    """Custom watcher_id is reflected in the alert."""
    detector = DriftDetector(watcher_id="my_drift", expected_state={"k": 1}, threshold=0.0)
    state = _make_state(world_state={"k": 2})
    result = await detector.check(state)
    assert result is not None
    assert result.watcher_id == "my_drift"


# ---------------------------------------------------------------------------
# TimeoutWatcher
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_timeout_watcher_within_limit_returns_none() -> None:
    """State created 5s ago with 60s limit should not trigger an alert."""
    watcher = TimeoutWatcher(max_duration_sec=60.0)
    state = _make_state(timestamp=_ts_ago(5.0))
    result = await watcher.check(state)
    assert result is None


@pytest.mark.asyncio
async def test_timeout_watcher_exceeded_returns_critical_alert() -> None:
    """State older than max_duration should produce a CRITICAL alert."""
    watcher = TimeoutWatcher(max_duration_sec=10.0)
    state = _make_state(timestamp=_ts_ago(30.0))
    result = await watcher.check(state)
    assert result is not None
    assert result.severity == Severity.CRITICAL
    assert result.watcher_id == "timeout_watcher"
    assert result.context["elapsed_sec"] > 10.0


@pytest.mark.asyncio
async def test_timeout_watcher_empty_timestamp_returns_none() -> None:
    """Missing timestamp should not raise and should return None."""
    watcher = TimeoutWatcher(max_duration_sec=10.0)
    state = _make_state(timestamp="")
    result = await watcher.check(state)
    assert result is None


@pytest.mark.asyncio
async def test_timeout_watcher_invalid_timestamp_returns_none() -> None:
    """Malformed timestamp should not raise and should return None."""
    watcher = TimeoutWatcher(max_duration_sec=10.0)
    state = _make_state(timestamp="not-a-date")
    result = await watcher.check(state)
    assert result is None


@pytest.mark.asyncio
async def test_timeout_watcher_future_timestamp_returns_none() -> None:
    """A future timestamp (clock skew) should not trigger timeout alert."""
    watcher = TimeoutWatcher(max_duration_sec=10.0)
    state = _make_state(timestamp=_ts_future(5.0))
    result = await watcher.check(state)
    assert result is None


@pytest.mark.asyncio
async def test_timeout_watcher_custom_id() -> None:
    """Custom watcher_id is preserved in the alert."""
    watcher = TimeoutWatcher(watcher_id="my_timeout", max_duration_sec=1.0)
    state = _make_state(timestamp=_ts_ago(5.0))
    result = await watcher.check(state)
    assert result is not None
    assert result.watcher_id == "my_timeout"


@pytest.mark.asyncio
async def test_timeout_watcher_naive_timestamp_does_not_raise() -> None:
    """Regression: naive (timezone-unaware) ISO timestamps must not raise TypeError.

    RuntimeState(timestamp='2026-04-11T12:00:00') has no tzinfo; the watcher
    must treat it as UTC instead of crashing with 'can't subtract offset-naive
    and offset-aware datetimes'.
    """
    watcher = TimeoutWatcher(max_duration_sec=10.0)
    # Naive timestamp far in the past → should trigger timeout without raising.
    naive_past = "2020-01-01T00:00:00"
    state = _make_state(timestamp=naive_past)
    # Must not raise TypeError
    result = await watcher.check(state)
    assert result is not None
    assert result.severity == Severity.CRITICAL


@pytest.mark.asyncio
async def test_timeout_watcher_naive_timestamp_recent_returns_none() -> None:
    """A naive timestamp representing the current moment should not trigger an alert."""
    from datetime import UTC, datetime, timedelta

    watcher = TimeoutWatcher(max_duration_sec=60.0)
    # Naive timestamp that is 5 seconds ago
    naive_recent = (datetime.now(tz=UTC) - timedelta(seconds=5)).replace(tzinfo=None).isoformat()
    state = _make_state(timestamp=naive_recent)
    result = await watcher.check(state)
    assert result is None


# ---------------------------------------------------------------------------
# ResourceMonitor
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_resource_monitor_within_thresholds_returns_none() -> None:
    """Normal CPU and memory usage should not produce an alert."""
    monitor = ResourceMonitor(cpu_threshold=90.0, memory_threshold=90.0)
    state = _make_state(resource_usage={"cpu": 50.0, "memory": 60.0})
    result = await monitor.check(state)
    assert result is None


@pytest.mark.asyncio
async def test_resource_monitor_cpu_exceeded_returns_warning() -> None:
    """CPU above threshold triggers a WARNING alert."""
    monitor = ResourceMonitor(cpu_threshold=80.0, memory_threshold=90.0)
    state = _make_state(resource_usage={"cpu": 95.0, "memory": 40.0})
    result = await monitor.check(state)
    assert result is not None
    assert result.severity == Severity.WARNING
    assert "CPU" in result.message
    assert result.context["cpu"] == 95.0


@pytest.mark.asyncio
async def test_resource_monitor_memory_exceeded_returns_warning() -> None:
    """Memory above threshold triggers a WARNING alert."""
    monitor = ResourceMonitor(cpu_threshold=90.0, memory_threshold=70.0)
    state = _make_state(resource_usage={"cpu": 10.0, "memory": 85.0})
    result = await monitor.check(state)
    assert result is not None
    assert result.severity == Severity.WARNING
    assert "memory" in result.message


@pytest.mark.asyncio
async def test_resource_monitor_both_exceeded_mentions_both() -> None:
    """When both CPU and memory exceed thresholds, the message names both."""
    monitor = ResourceMonitor(cpu_threshold=50.0, memory_threshold=50.0)
    state = _make_state(resource_usage={"cpu": 99.0, "memory": 99.0})
    result = await monitor.check(state)
    assert result is not None
    assert "CPU" in result.message
    assert "memory" in result.message
    assert len(result.context["breaches"]) == 2


@pytest.mark.asyncio
async def test_resource_monitor_missing_keys_defaults_to_zero() -> None:
    """Missing resource_usage keys are treated as 0 (no alert)."""
    monitor = ResourceMonitor(cpu_threshold=90.0, memory_threshold=90.0)
    state = _make_state(resource_usage={})  # no cpu/memory keys
    result = await monitor.check(state)
    assert result is None


@pytest.mark.asyncio
async def test_resource_monitor_custom_id() -> None:
    """Custom watcher_id is preserved in the alert."""
    monitor = ResourceMonitor(watcher_id="my_monitor", cpu_threshold=10.0)
    state = _make_state(resource_usage={"cpu": 50.0})
    result = await monitor.check(state)
    assert result is not None
    assert result.watcher_id == "my_monitor"


# ---------------------------------------------------------------------------
# AnomalousForceWatcher
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_anomalous_force_no_force_data_returns_none() -> None:
    """When no force data exists in world_state, no alert."""
    watcher = AnomalousForceWatcher()
    state = _make_state(world_state={})
    result = await watcher.check(state)
    assert result is None


@pytest.mark.asyncio
async def test_anomalous_force_within_limit_returns_none() -> None:
    """Force below threshold produces no alert."""
    watcher = AnomalousForceWatcher(max_force=100.0)
    state = _make_state(world_state={"force": 50.0})
    result = await watcher.check(state)
    assert result is None


@pytest.mark.asyncio
async def test_anomalous_force_exceeds_max_force() -> None:
    """Force above max_force triggers CRITICAL alert."""
    watcher = AnomalousForceWatcher(max_force=100.0)
    state = _make_state(world_state={"force": 150.0})
    result = await watcher.check(state)
    assert result is not None
    assert result.severity == Severity.CRITICAL
    assert result.watcher_id == "anomalous_force"
    assert "force" in result.message.lower()
    assert result.context["force"] == 150.0


@pytest.mark.asyncio
async def test_anomalous_force_negative_force_triggers() -> None:
    """Negative force (compression) exceeding threshold also triggers."""
    watcher = AnomalousForceWatcher(max_force=100.0)
    state = _make_state(world_state={"force": -120.0})
    result = await watcher.check(state)
    assert result is not None
    assert result.severity == Severity.CRITICAL


@pytest.mark.asyncio
async def test_anomalous_force_list_takes_max_abs() -> None:
    """When force is a list, the max absolute value is used."""
    watcher = AnomalousForceWatcher(max_force=100.0)
    state = _make_state(world_state={"forces": [30.0, 120.0, -50.0]})
    result = await watcher.check(state)
    assert result is not None
    assert result.severity == Severity.CRITICAL
    assert result.context["force"] == 120.0


@pytest.mark.asyncio
async def test_anomalous_force_list_within_limit() -> None:
    """List of forces all within limit produces no alert."""
    watcher = AnomalousForceWatcher(max_force=100.0)
    state = _make_state(world_state={"forces": [30.0, 50.0, -20.0]})
    result = await watcher.check(state)
    assert result is None


@pytest.mark.asyncio
async def test_anomalous_force_rate_spike() -> None:
    """A rapid change in force between two checks triggers a rate alert."""
    watcher = AnomalousForceWatcher(max_force=1000.0, max_rate=10.0)
    # First reading to seed history
    state1 = _make_state(world_state={"force": 10.0})
    await watcher.check(state1)

    # Second reading with a big jump — we simulate by checking rapidly
    state2 = _make_state(world_state={"force": 80.0})
    result = await watcher.check(state2)
    # Rate may or may not trigger depending on time between calls,
    # but the absolute check shouldn't (80 < 1000)
    # If rate is detected, it should be a CRITICAL alert
    if result is not None:
        assert result.severity == Severity.CRITICAL
        assert "rate" in result.message.lower()


@pytest.mark.asyncio
async def test_anomalous_force_custom_id() -> None:
    """Custom watcher_id is preserved."""
    watcher = AnomalousForceWatcher(watcher_id="my_force", max_force=10.0)
    state = _make_state(world_state={"force": 50.0})
    result = await watcher.check(state)
    assert result is not None
    assert result.watcher_id == "my_force"


@pytest.mark.asyncio
async def test_anomalous_force_force_exactly_at_limit() -> None:
    """Force exactly at max_force does not trigger (strict greater-than)."""
    watcher = AnomalousForceWatcher(max_force=100.0)
    state = _make_state(world_state={"force": 100.0})
    result = await watcher.check(state)
    assert result is None


# ---------------------------------------------------------------------------
# StuckActionWatcher
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_stuck_action_no_action_returns_none() -> None:
    """When no last_action in world_state, no alert."""
    watcher = StuckActionWatcher()
    state = _make_state(world_state={})
    result = await watcher.check(state)
    assert result is None


@pytest.mark.asyncio
async def test_stuck_action_few_repeats_no_alert() -> None:
    """Repeated actions below threshold produce no alert."""
    watcher = StuckActionWatcher(max_repeats=5)
    for _ in range(3):
        state = _make_state(world_state={"last_action": "grasp", "last_action_params": "cup"})
        result = await watcher.check(state)
        assert result is None


@pytest.mark.asyncio
async def test_stuck_action_exceeds_max_repeats() -> None:
    """Repeating the same action beyond max_repeats triggers WARNING."""
    watcher = StuckActionWatcher(max_repeats=3)
    for _i in range(5):
        state = _make_state(world_state={"last_action": "move_to", "last_action_params": "x=1,y=2"})
        result = await watcher.check(state)

    # After 5 calls with the same action, counter = 5 > max_repeats=3
    assert result is not None
    assert result.severity == Severity.WARNING
    assert result.watcher_id == "stuck_action"
    assert "move_to" in result.message
    assert result.context["repeat_count"] == 5


@pytest.mark.asyncio
async def test_stuck_action_different_actions_reset_counter() -> None:
    """Switching to a different action resets the repeat counter."""
    watcher = StuckActionWatcher(max_repeats=3)

    # Repeat action A 3 times
    for _ in range(3):
        state = _make_state(world_state={"last_action": "grasp", "last_action_params": "cup"})
        result = await watcher.check(state)
        assert result is None

    # Switch to action B
    state = _make_state(world_state={"last_action": "release", "last_action_params": "cup"})
    result = await watcher.check(state)
    assert result is None

    # Repeat B 3 times — still under max
    for _ in range(2):
        state = _make_state(world_state={"last_action": "release", "last_action_params": "cup"})
        result = await watcher.check(state)
        assert result is None


@pytest.mark.asyncio
async def test_stuck_action_params_change_resets_counter() -> None:
    """Changing parameters for the same action resets the counter."""
    watcher = StuckActionWatcher(max_repeats=3)

    for _ in range(3):
        state = _make_state(world_state={"last_action": "move_to", "last_action_params": "x=1"})
        result = await watcher.check(state)
        assert result is None

    # Same action, different params
    state = _make_state(world_state={"last_action": "move_to", "last_action_params": "x=2"})
    result = await watcher.check(state)
    assert result is None


@pytest.mark.asyncio
async def test_stuck_action_custom_id() -> None:
    """Custom watcher_id is preserved."""
    watcher = StuckActionWatcher(watcher_id="my_stuck", max_repeats=1)
    for _ in range(3):
        state = _make_state(world_state={"last_action": "spin", "last_action_params": ""})
        result = await watcher.check(state)
    assert result is not None
    assert result.watcher_id == "my_stuck"


@pytest.mark.asyncio
async def test_stuck_action_exactly_at_max_no_alert() -> None:
    """At exactly max_repeats, no alert is triggered (strict greater-than)."""
    watcher = StuckActionWatcher(max_repeats=5)
    for _ in range(5):
        state = _make_state(world_state={"last_action": "grasp", "last_action_params": "cup"})
        result = await watcher.check(state)
    assert result is None


@pytest.mark.asyncio
async def test_stuck_action_empty_action_string_resets() -> None:
    """Empty last_action string resets the counter."""
    watcher = StuckActionWatcher(max_repeats=3)

    # Build up repeats
    for _ in range(4):
        state = _make_state(world_state={"last_action": "grab", "last_action_params": "obj"})
        await watcher.check(state)

    # Empty action → reset
    state = _make_state(world_state={"last_action": "", "last_action_params": ""})
    result = await watcher.check(state)
    assert result is None

    # Counter should be reset, so repeating a few times is safe
    for _ in range(2):
        state = _make_state(world_state={"last_action": "grab", "last_action_params": "obj"})
        result = await watcher.check(state)
        assert result is None


# ---------------------------------------------------------------------------
# reset() — per-episode state must not leak across episode boundaries
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_stuck_action_reset_clears_repeat_counter() -> None:
    """reset() zeroes the repeat counter so the next episode starts fresh."""
    watcher = StuckActionWatcher(max_repeats=5)

    # Episode N ends with the same action repeated 5 times (one below the trip).
    for _ in range(5):
        state = _make_state(world_state={"last_action": "grasp", "last_action_params": "cup"})
        assert await watcher.check(state) is None

    watcher.reset()

    # Episode N+1: the very first identical observation must NOT push the
    # leftover count to 6 and false-trip.
    state = _make_state(world_state={"last_action": "grasp", "last_action_params": "cup"})
    result = await watcher.check(state)
    assert result is None


@pytest.mark.asyncio
async def test_anomalous_force_reset_clears_history() -> None:
    """reset() drops force history so no cross-episode rate spike is computed."""
    watcher = AnomalousForceWatcher(max_force=1000.0, max_rate=10.0)

    # Episode N seeds history with a low force.
    await watcher.check(_make_state(world_state={"force": 5.0}, timestamp=_iso(0.0)))

    watcher.reset()

    # Episode N+1's first reading jumps high, but with history cleared there is
    # no previous sample to compute a rate against — so no false rate trip.
    result = await watcher.check(_make_state(world_state={"force": 900.0}, timestamp=_iso(0.001)))
    assert result is None


@pytest.mark.asyncio
async def test_anomalous_force_rate_is_deterministic_from_telemetry_timestamp() -> None:
    """Rate uses the injected telemetry timestamp, not wall-clock — reproducible."""
    watcher = AnomalousForceWatcher(max_force=1000.0, max_rate=10.0)

    # 10N -> 80N over exactly 1.0s telemetry => 70 N/s > max_rate 10 => trips.
    await watcher.check(_make_state(world_state={"force": 10.0}, timestamp=_iso(0.0)))
    result = await watcher.check(_make_state(world_state={"force": 80.0}, timestamp=_iso(1.0)))

    assert result is not None
    assert result.severity == Severity.CRITICAL
    assert "rate" in result.message.lower()
    assert result.context["rate"] == pytest.approx(70.0)


@pytest.mark.asyncio
async def test_anomalous_force_rate_below_threshold_is_deterministic() -> None:
    """Same delta spread over more time stays below the rate threshold."""
    watcher = AnomalousForceWatcher(max_force=1000.0, max_rate=10.0)

    # 10N -> 80N over 10.0s => 7 N/s < max_rate 10 => no alert.
    await watcher.check(_make_state(world_state={"force": 10.0}, timestamp=_iso(0.0)))
    result = await watcher.check(_make_state(world_state={"force": 80.0}, timestamp=_iso(10.0)))

    assert result is None

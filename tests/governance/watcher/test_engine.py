"""Tests for WatcherEngine and AlertHandler."""

from __future__ import annotations

import asyncio

import pytest

from aeros.governance.types import RuntimeState, Severity, WatcherAlert
from aeros.governance.watcher.engine import AlertHandler, Watcher, WatcherEngine

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_state(**kwargs: object) -> RuntimeState:
    """Build a minimal RuntimeState for testing."""
    return RuntimeState(**kwargs)  # type: ignore[arg-type]


class _FixedWatcher(Watcher):
    """Watcher that always returns the same pre-configured alert or None."""

    def __init__(self, watcher_id: str, alert: WatcherAlert | None = None) -> None:
        self.watcher_id = watcher_id
        self.interval = 1.0
        self._alert = alert
        self.call_count = 0

    async def check(self, state: RuntimeState) -> WatcherAlert | None:
        self.call_count += 1
        return self._alert


class _RaisingWatcher(Watcher):
    """Watcher that always raises an exception — used to test isolation."""

    def __init__(self, watcher_id: str = "bad_watcher") -> None:
        self.watcher_id = watcher_id
        self.interval = 1.0

    async def check(self, state: RuntimeState) -> WatcherAlert | None:
        raise RuntimeError("intentional test error")


def _sample_alert(watcher_id: str = "w1") -> WatcherAlert:
    return WatcherAlert(
        alert_id="aid-1",
        watcher_id=watcher_id,
        severity=Severity.WARNING,
        message="test alert",
    )


# ---------------------------------------------------------------------------
# WatcherEngine tests
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_register_increases_count() -> None:
    """register() adds watcher and watcher_count reflects it."""
    engine = WatcherEngine()
    w = _FixedWatcher("w1")
    assert engine.watcher_count == 0
    await engine.register(w)
    assert engine.watcher_count == 1


@pytest.mark.asyncio
async def test_unregister_decreases_count() -> None:
    """unregister() removes watcher by ID."""
    engine = WatcherEngine()
    w = _FixedWatcher("w1")
    await engine.register(w)
    await engine.unregister("w1")
    assert engine.watcher_count == 0


@pytest.mark.asyncio
async def test_unregister_nonexistent_is_noop() -> None:
    """unregister() on unknown ID does not raise."""
    engine = WatcherEngine()
    await engine.unregister("does_not_exist")  # should not raise


@pytest.mark.asyncio
async def test_run_once_returns_alert_when_watcher_fires() -> None:
    """run_once() collects alerts from watchers that fire."""
    alert = _sample_alert()
    engine = WatcherEngine()
    await engine.register(_FixedWatcher("w1", alert=alert))
    state = _make_state()
    results = await engine.run_once(state)
    assert len(results) == 1
    assert results[0].alert_id == "aid-1"


@pytest.mark.asyncio
async def test_run_once_returns_empty_when_no_alert() -> None:
    """run_once() returns empty list when all watchers return None."""
    engine = WatcherEngine()
    await engine.register(_FixedWatcher("w1", alert=None))
    results = await engine.run_once(_make_state())
    assert results == []


@pytest.mark.asyncio
async def test_run_once_multiple_watchers() -> None:
    """run_once() aggregates alerts from multiple watchers."""
    a1 = WatcherAlert(alert_id="a1", watcher_id="w1", severity=Severity.INFO, message="m1")
    a2 = WatcherAlert(alert_id="a2", watcher_id="w2", severity=Severity.WARNING, message="m2")
    engine = WatcherEngine()
    await engine.register(_FixedWatcher("w1", alert=a1))
    await engine.register(_FixedWatcher("w2", alert=a2))
    results = await engine.run_once(_make_state())
    assert len(results) == 2
    ids = {r.alert_id for r in results}
    assert ids == {"a1", "a2"}


@pytest.mark.asyncio
async def test_run_once_isolates_watcher_exception() -> None:
    """A watcher that raises must not prevent other watchers from running."""
    good_alert = _sample_alert("good_watcher")
    engine = WatcherEngine()
    await engine.register(_RaisingWatcher())
    await engine.register(_FixedWatcher("good_watcher", alert=good_alert))
    results = await engine.run_once(_make_state())
    # bad watcher raised, good watcher still returned its alert
    assert len(results) == 1
    assert results[0].watcher_id == "good_watcher"


@pytest.mark.asyncio
async def test_run_once_forwards_alerts_to_handler() -> None:
    """run_once() passes each alert to the AlertHandler."""
    handler = AlertHandler()
    engine = WatcherEngine(handler=handler)
    alert = _sample_alert()
    await engine.register(_FixedWatcher("w1", alert=alert))
    await engine.run_once(_make_state())
    assert len(handler.get_alerts()) == 1


@pytest.mark.asyncio
async def test_watcher_count_property() -> None:
    """watcher_count returns correct count after multiple operations."""
    engine = WatcherEngine()
    await engine.register(_FixedWatcher("w1"))
    await engine.register(_FixedWatcher("w2"))
    await engine.register(_FixedWatcher("w3"))
    assert engine.watcher_count == 3
    await engine.unregister("w2")
    assert engine.watcher_count == 2


@pytest.mark.asyncio
async def test_start_stop_lifecycle() -> None:
    """start() launches background tasks; stop() cancels them cleanly."""
    engine = WatcherEngine()
    call_log: list[str] = []

    class _LoggingWatcher(Watcher):
        watcher_id = "log_watcher"
        interval = 0.05

        async def check(self, state: RuntimeState) -> WatcherAlert | None:
            call_log.append("checked")
            return None

    await engine.register(_LoggingWatcher())

    async def _state_provider() -> RuntimeState:
        return _make_state()

    await engine.start(_state_provider)
    assert engine._running is True
    # allow a couple of iterations
    await asyncio.sleep(0.15)
    await engine.stop()
    assert engine._running is False
    assert len(call_log) >= 1


@pytest.mark.asyncio
async def test_start_is_idempotent() -> None:
    """Calling start() twice does not create duplicate tasks."""
    engine = WatcherEngine()
    await engine.register(_FixedWatcher("w1"))

    async def _provider() -> RuntimeState:
        return _make_state()

    await engine.start(_provider)
    task_count_first = len(engine._tasks)
    await engine.start(_provider)  # second call should be no-op
    assert len(engine._tasks) == task_count_first
    await engine.stop()

"""Tests for WatcherBridge."""

from __future__ import annotations

import pytest

from bridge.app.aeros.watcher_bridge import WatcherBridge


@pytest.mark.asyncio
async def test_watcher_returns_events_when_execution_done() -> None:
    """Watcher polling a 'done' store returns info events without timeout warn."""
    store = {"exec-001": {"status": "done"}}
    watcher = WatcherBridge(execution_store=store)

    events = await watcher.watch("exec-001", timeout=5.0)

    assert len(events) >= 1
    # Should NOT contain a timeout warning
    assert not any("timed out" in e.message for e in events)
    # All events must be from the watcher stage
    assert all(e.stage == "watcher" for e in events)


@pytest.mark.asyncio
async def test_watcher_emits_warn_on_inject_slow() -> None:
    """inject_slow=True triggers a warn event immediately."""
    watcher = WatcherBridge()

    events = await watcher.watch("exec-002", inject_slow=True)

    assert any(e.event_type == "warn" for e in events)
    assert any("inject_slow" in e.message or "slow" in e.message.lower() for e in events)


@pytest.mark.asyncio
async def test_watcher_emits_warn_on_timeout() -> None:
    """Execution that never completes → timeout warn event emitted."""
    # Empty store — execution never transitions to done/failed
    watcher = WatcherBridge(execution_store={})

    events = await watcher.watch("exec-999", timeout=0.15)

    assert any(e.event_type == "warn" for e in events)
    assert any("timed out" in e.message for e in events)


@pytest.mark.asyncio
async def test_watcher_returns_events_when_execution_failed() -> None:
    """Watcher detects failed execution status and returns without timeout."""
    store = {"exec-003": {"status": "failed"}}
    watcher = WatcherBridge(execution_store=store)

    events = await watcher.watch("exec-003", timeout=5.0)

    assert any("failed" in e.message for e in events)
    assert not any("timed out" in e.message for e in events)

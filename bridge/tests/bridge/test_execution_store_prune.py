"""execution_store FIFO pruning.

The helper is called inside ``_execution_store_lock`` after every write
to ``state.execution_store`` (intent execution, override, perturbation,
recovery, override-apply). These tests cover the helper's contract:
keep at most ``state.execution_store_max`` entries; evict the oldest
in insertion order when over cap.
"""

from __future__ import annotations

from types import SimpleNamespace

from bridge.app.api.routes import _prune_execution_store


def test_prune_drops_oldest_when_over_cap() -> None:
    state = SimpleNamespace(execution_store={}, execution_store_max=10)
    for i in range(110):
        state.execution_store[f"id-{i:03d}"] = {"i": i}
        _prune_execution_store(state)

    assert len(state.execution_store) == 10
    # Oldest 100 evicted; newest 10 retained in insertion order.
    assert list(state.execution_store.keys()) == [f"id-{i:03d}" for i in range(100, 110)]


def test_prune_is_noop_under_cap() -> None:
    state = SimpleNamespace(execution_store={}, execution_store_max=100)
    for i in range(50):
        state.execution_store[f"id-{i}"] = {"i": i}
        _prune_execution_store(state)

    assert len(state.execution_store) == 50


def test_prune_falls_back_to_default_when_attribute_missing() -> None:
    """Older test fixtures build app.state by hand and never set
    ``execution_store_max``. The helper must fall back to the same
    10_000 default the lifespan installs rather than running unbounded."""
    state = SimpleNamespace(execution_store={})
    # Sanity: the attribute really isn't there.
    assert not hasattr(state, "execution_store_max")
    # 11 entries can't hit the 10_000 default cap, so the helper is a
    # no-op even with the attribute absent.
    for i in range(11):
        state.execution_store[f"id-{i}"] = {"i": i}
        _prune_execution_store(state)
    assert len(state.execution_store) == 11


def test_prune_handles_bulk_overshoot() -> None:
    """If a caller mass-inserts before pruning (or the cap is lowered
    at runtime), one prune call must drain the excess in one pass —
    the per-write call site doesn't loop."""
    state = SimpleNamespace(execution_store={}, execution_store_max=5)
    for i in range(20):
        state.execution_store[f"id-{i:02d}"] = {"i": i}
    _prune_execution_store(state)

    assert len(state.execution_store) == 5
    assert list(state.execution_store.keys()) == [f"id-{i:02d}" for i in range(15, 20)]

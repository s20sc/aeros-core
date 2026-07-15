"""evolution_audit FIFO pruning.

The helper is called inside ``_record_evolution_audit`` after every
append to ``state.evolution_audit``. evolution_audit grows ~1/day
under normal traffic so the cap rarely trips, but a runaway canary
loop (upgrade_rejected → rollback in tight cycle) would otherwise
inflate the in-memory list unboundedly.
"""

from __future__ import annotations

from types import SimpleNamespace

from bridge.app.api.routes import _prune_evolution_audit, _record_evolution_audit


def test_prune_drops_oldest_when_over_cap() -> None:
    state = SimpleNamespace(evolution_audit=[], evolution_audit_max=10)
    for i in range(110):
        state.evolution_audit.append({"i": i})
        _prune_evolution_audit(state)

    assert len(state.evolution_audit) == 10
    assert [entry["i"] for entry in state.evolution_audit] == list(range(100, 110))


def test_prune_is_noop_under_cap() -> None:
    state = SimpleNamespace(evolution_audit=[], evolution_audit_max=100)
    for i in range(50):
        state.evolution_audit.append({"i": i})
        _prune_evolution_audit(state)

    assert len(state.evolution_audit) == 50


def test_prune_falls_back_to_default_when_attribute_missing() -> None:
    """Older test fixtures build app.state by hand and never set
    evolution_audit_max. The helper falls back to the same 10_000
    default the lifespan installs rather than running unbounded."""
    state = SimpleNamespace(evolution_audit=[])
    assert not hasattr(state, "evolution_audit_max")
    for i in range(11):
        state.evolution_audit.append({"i": i})
        _prune_evolution_audit(state)
    assert len(state.evolution_audit) == 11


def test_prune_handles_bulk_overshoot() -> None:
    state = SimpleNamespace(evolution_audit=[], evolution_audit_max=5)
    for i in range(20):
        state.evolution_audit.append({"i": i})
    _prune_evolution_audit(state)

    assert len(state.evolution_audit) == 5
    assert [entry["i"] for entry in state.evolution_audit] == list(range(15, 20))


def test_prune_is_noop_when_audit_attribute_missing() -> None:
    """Defensive guard: if the lifespan never installed evolution_audit
    (older test fixture), the helper short-circuits rather than
    crashing on the missing attribute."""
    state = SimpleNamespace()
    _prune_evolution_audit(state)  # must not raise


def test_record_evolution_audit_caps_in_memory_list() -> None:
    """End-to-end: every _record_evolution_audit call FIFO-trims the
    list, so the bridge cannot accumulate unbounded audit entries even
    under a runaway canary loop."""
    state = SimpleNamespace(evolution_audit=[], evolution_audit_max=3)
    for i in range(10):
        _record_evolution_audit(
            state,
            action="upgrade_rejected",
            capability="manipulation.grasp",
            from_version="1.0.0",
            to_version=f"1.{i}.0",
            reason="canary failed",
        )

    assert len(state.evolution_audit) == 3
    # Last three entries retained in insertion order.
    assert [e["to_version"] for e in state.evolution_audit] == ["1.7.0", "1.8.0", "1.9.0"]

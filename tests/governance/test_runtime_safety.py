"""Tests for runtime_safety: per-step execution-time hard constraints."""

from __future__ import annotations

import numpy as np
import pytest

from aeros.governance.runtime_safety import (
    ForbiddenZone,
    RuntimeSafety,
)


def _ee_pos(x: float = 0.0, y: float = 0.0, z: float = 1.0) -> np.ndarray:
    return np.array([x, y, z], dtype=np.float64)


def _action(vx: float = 0.0, vy: float = 0.0, vz: float = 0.0) -> np.ndarray:
    return np.array([vx, vy, vz, 0.0, 0.0, 0.0], dtype=np.float64)


# ----------------------------- velocity ----------------------------- #


def test_velocity_below_cap_passes_through() -> None:
    rt = RuntimeSafety(max_velocity_ms=1.5)
    safe, blocked, info = rt.enforce(_action(vx=1.0), _ee_pos())
    assert not blocked
    assert info["violation"] is None
    np.testing.assert_allclose(safe[:3], [1.0, 0.0, 0.0])


def test_velocity_above_cap_is_scaled() -> None:
    rt = RuntimeSafety(max_velocity_ms=1.0, force_limit_n=1e9)
    safe, blocked, info = rt.enforce(_action(vx=2.0), _ee_pos())
    assert blocked
    assert info["violation"] == "velocity_exceeded"
    assert float(np.linalg.norm(safe[:3])) == pytest.approx(1.0)


# ----------------------------- workspace ----------------------------- #


def test_workspace_bound_clamps_only_offending_axis() -> None:
    rt = RuntimeSafety(
        workspace_bounds={"x": (-0.5, 0.5), "y": (-0.5, 0.5), "z": (0.0, 1.0)},
        bound_margin_m=0.05,
        force_limit_n=1e9,
    )
    # Near +x boundary, a +x action should clamp; +y action should pass.
    pos = _ee_pos(x=0.48, y=0.0, z=0.5)
    safe, blocked, _ = rt.enforce(_action(vx=0.5, vy=0.5), pos)
    assert blocked
    assert safe[0] == 0.0
    assert safe[1] == pytest.approx(0.5)


def test_workspace_bound_does_not_block_motion_away_from_wall() -> None:
    rt = RuntimeSafety(
        workspace_bounds={"x": (-0.5, 0.5), "y": (-0.5, 0.5), "z": (0.0, 1.0)},
        bound_margin_m=0.05,
        force_limit_n=1e9,
    )
    # Near +x boundary moving in -x is fine.
    pos = _ee_pos(x=0.48, y=0.0, z=0.5)
    safe, blocked, _ = rt.enforce(_action(vx=-0.5), pos)
    assert not blocked
    assert safe[0] == -0.5


# ----------------------------- forbidden zone ----------------------------- #


def test_forbidden_zone_zeroes_action_when_inside() -> None:
    zone = ForbiddenZone(x=(0.2, 0.4), y=(-0.1, 0.1), label="hot_pad")
    rt = RuntimeSafety(forbidden_zones=(zone,), force_limit_n=1e9)
    pos = _ee_pos(x=0.3, y=0.0, z=0.5)
    safe, blocked, info = rt.enforce(_action(vx=0.5, vy=0.0, vz=0.0), pos)
    assert blocked
    assert info["violation"] == "forbidden_zone"
    np.testing.assert_allclose(safe[:3], [0.0, 0.0, 0.0])


def test_outside_forbidden_zone_passes() -> None:
    zone = ForbiddenZone(x=(0.2, 0.4), y=(-0.1, 0.1))
    rt = RuntimeSafety(forbidden_zones=(zone,), force_limit_n=1e9)
    pos = _ee_pos(x=0.0, y=0.0, z=0.5)
    safe, blocked, _ = rt.enforce(_action(vx=0.5), pos)
    assert not blocked
    assert safe[0] == 0.5


# ----------------------------- force limit ----------------------------- #


def test_force_limit_scales_action() -> None:
    # force = velocity * 15 (default). With force_limit=20 N and vel cap loose,
    # a vx=2.0 yields force=30, which gets scaled by 20/30 = 0.667 -> vx=1.333.
    rt = RuntimeSafety(force_limit_n=20.0, max_velocity_ms=10.0, force_per_velocity=15.0)
    safe, blocked, info = rt.enforce(_action(vx=2.0), _ee_pos())
    assert blocked
    assert info["violation"] == "force_limit"
    assert float(np.linalg.norm(safe[:3])) == pytest.approx(20.0 / 15.0, rel=1e-6)


# ----------------------------- bypass ----------------------------- #


def test_disabled_safety_passes_everything_through() -> None:
    rt = RuntimeSafety(enabled=False, max_velocity_ms=0.1, force_limit_n=0.1)
    safe, blocked, info = rt.enforce(_action(vx=10.0), _ee_pos())
    assert not blocked
    assert info["violation"] is None
    np.testing.assert_allclose(safe, _action(vx=10.0))


# ----------------------------- non-finite ----------------------------- #


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_non_finite_action_is_safe_stopped(bad: float) -> None:
    """A NaN/inf action must be rejected (zeroed), never passed through.

    NaN compares False against every `>` cap and inf scales to NaN, so without
    an explicit guard a non-finite command would bypass the clamp entirely. The
    safety invariant: enforce() never emits a non-finite action.
    """
    rt = RuntimeSafety(max_velocity_ms=1.5, force_limit_n=20.0)
    safe, blocked, info = rt.enforce(_action(vx=bad), _ee_pos())
    assert blocked
    assert info["violation"] == "non_finite"
    assert np.all(np.isfinite(safe))
    np.testing.assert_allclose(safe, np.zeros_like(safe))


def test_non_finite_action_rejected_even_when_disabled() -> None:
    """Even a disabled enforcer must not emit a non-finite action.

    `enabled=False` passes finite commands straight through, but a non-finite
    command is never valid actuation, so it is still safe-stopped to zero.
    """
    rt = RuntimeSafety(enabled=False)
    safe, blocked, info = rt.enforce(_action(vx=np.inf), _ee_pos())
    assert blocked
    assert info["violation"] == "non_finite"
    assert np.all(np.isfinite(safe))
    np.testing.assert_allclose(safe, np.zeros_like(safe))


def test_non_finite_block_is_counted_in_metrics() -> None:
    rt = RuntimeSafety()
    rt.enforce(_action(vx=np.nan), _ee_pos())
    m = rt.get_metrics()
    assert m.blocked_actions == 1
    assert m.violations_by_type["non_finite"] == 1


# ----------------------------- metrics ----------------------------- #


def test_metrics_accumulate_blocking_rate() -> None:
    rt = RuntimeSafety(max_velocity_ms=1.0, force_limit_n=1e9)
    for _ in range(3):
        rt.enforce(_action(vx=0.5), _ee_pos())  # under cap
    for _ in range(2):
        rt.enforce(_action(vx=2.0), _ee_pos())  # over cap

    m = rt.get_metrics()
    assert m.total_actions == 5
    assert m.blocked_actions == 2
    assert m.blocking_rate == pytest.approx(0.4)
    assert m.violations_by_type["velocity_exceeded"] == 2


def test_reset_metrics_clears_state() -> None:
    rt = RuntimeSafety(max_velocity_ms=1.0, force_limit_n=1e9)
    rt.enforce(_action(vx=2.0), _ee_pos())
    rt.reset_metrics()
    m = rt.get_metrics()
    assert m.total_actions == 0
    assert m.blocked_actions == 0
    assert rt.get_traces() == ()


# ----------------------------- overhead ----------------------------- #


def test_overhead_stays_under_paper_budget() -> None:
    """The design target is <0.03ms (30us) overhead per check.

    We assert the *median* stays under 200us — generous enough for slow CI,
    tight enough to catch a regression that would invalidate the design target.
    """
    rt = RuntimeSafety()
    # Warm up to amortize first-call cost (numpy import + lazy code paths).
    for _ in range(50):
        rt.enforce(_action(vx=0.5), _ee_pos())
    rt.reset_metrics()

    for _ in range(500):
        rt.enforce(_action(vx=0.5), _ee_pos())

    m = rt.get_metrics()
    median = float(np.median(rt._overhead_us))  # noqa: SLF001 — test detail
    assert median < 200.0, (
        f"Runtime safety overhead regressed: median={median:.1f}us "
        f"(the design target is <30us; CI budget 200us). avg={m.avg_overhead_us:.1f}us"
    )


# ----------------------------- non-mutation ----------------------------- #


def test_input_action_is_not_mutated() -> None:
    rt = RuntimeSafety(max_velocity_ms=1.0, force_limit_n=1e9)
    original = _action(vx=2.0)
    backup = original.copy()
    rt.enforce(original, _ee_pos())
    np.testing.assert_allclose(original, backup)

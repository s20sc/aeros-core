"""Episode-boundary watcher reset, exercised through the live executor loop.

Regression: the stateful runtime watchers (stuck-action / anomalous
force) carry per-episode state. Without an episode-boundary reset, residual
state from intent N false-trips intent N+1's first skill. The executor is the
live episode loop; it must call ExecutionWatchMonitor.begin_episode() at each
intent boundary so this cannot happen.

These tests drive ExecutorBridge.execute() directly (the same call the bridge
makes per /api/command) — not a hand-rolled engine — so they prove the wiring,
not just the engine API.
"""

from __future__ import annotations

import pytest

from aeros.governance.watcher import ExecutionWatchMonitor
from bridge.app.aeros.executor_bridge import ExecutorBridge
from bridge.tests._helpers import make_intent

_T0 = "2026-01-01T00:00:00+00:00"
_T1 = "2026-01-01T00:00:01+00:00"  # +1s → a 895N jump reads as 895 N/s


class _ForceECM:
    """ECM that reports a caller-controlled force/timestamp per execution."""

    def __init__(self) -> None:
        self.next_force: float = 0.0
        self.next_timestamp: str = ""

    async def execute(self, *, skill, world_state) -> dict:  # noqa: ANN001
        return {"force_n": self.next_force, "timestamp": self.next_timestamp}


def _watcher_alerts(trace) -> list:  # noqa: ANN001
    return [e for e in trace if e.stage == "watcher" and e.event_type == "watcher_alert"]


@pytest.mark.asyncio
async def test_executor_drives_watcher_live() -> None:
    """execute() actually feeds telemetry to the watcher: an over-threshold
    force surfaces a watcher_alert event. Proves the monitor is not dead code,
    so a *clean* run in the cross-episode test below means the reset worked."""
    ecm = _ForceECM()
    monitor = ExecutionWatchMonitor(max_force=1000.0, max_rate=10_000.0)
    bridge = ExecutorBridge(
        ecm_registry={"manipulation.grasp": ecm}, watch_monitor=monitor
    )

    ecm.next_force, ecm.next_timestamp = 2000.0, _T0  # 2000N > 1000N ceiling
    result = await bridge.execute(make_intent(["manipulation.grasp"]), execution_id="ep-x")

    alerts = _watcher_alerts(result.trace)
    assert alerts, "executor did not drive the anomalous-force watcher"
    assert alerts[0].metadata["watcher_id"] == "exec_anomalous_force"


@pytest.mark.asyncio
async def test_two_episodes_no_cross_episode_false_trip() -> None:
    """Two consecutive intents through one long-lived executor. Intent N ends
    with a force reading that, if it leaked, would make intent N+1's first
    skill read as an 895 N/s rate spike. The boundary reset must prevent it."""
    ecm = _ForceECM()
    # Tight rate ceiling: a leaked 5N→900N jump (895 N/s) would trip if residual
    # carried over. Absolute ceiling stays high so only the *rate* path is in play.
    monitor = ExecutionWatchMonitor(max_force=10_000.0, max_rate=10.0)
    bridge = ExecutorBridge(
        ecm_registry={"manipulation.grasp": ecm}, watch_monitor=monitor
    )
    intent = make_intent(["manipulation.grasp"])

    # Intent N: low force, seeds the force history at t0.
    ecm.next_force, ecm.next_timestamp = 5.0, _T0
    ep_n = await bridge.execute(intent, execution_id="ep-n")
    assert _watcher_alerts(ep_n.trace) == []

    # Intent N+1: same action, a 900N reading 1s later. Without the boundary
    # reset this is an 895 N/s spike off the leaked 5N@t0 sample.
    ecm.next_force, ecm.next_timestamp = 900.0, _T1
    ep_n1 = await bridge.execute(intent, execution_id="ep-n1")

    assert _watcher_alerts(ep_n1.trace) == [], (
        "intent N+1 false-tripped on intent N's residual force history"
    )


@pytest.mark.asyncio
async def test_residual_is_real_without_reset() -> None:
    """Control: drive the same monitor across the two readings WITHOUT a
    begin_episode() between them. The 895 N/s spike must trip — proving the
    residual the boundary reset clears is real (the test above is not vacuous)."""
    monitor = ExecutionWatchMonitor(max_force=10_000.0, max_rate=10.0)

    seed = await monitor.observe(last_action="manipulation.grasp", force=5.0, timestamp=_T0)
    assert seed == []

    spike = await monitor.observe(last_action="manipulation.grasp", force=900.0, timestamp=_T1)
    assert any(a.watcher_id == "exec_anomalous_force" for a in spike), (
        "expected the leaked force history to trip the rate check"
    )

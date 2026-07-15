"""ExecutionWatchMonitor: drive the stateful runtime watchers across a live
execution and reset them at episode boundaries.

The runtime's execution loop owns one monitor for the lifetime of the process.
Each top-level intent execution is an *episode*: the loop calls
``begin_episode()`` before running the intent's skills so a repeat counter or
force history left over from the previous intent cannot false-trip the next
one's first action, then feeds each skill's telemetry through ``observe()``.

This is the production driver for ``WatcherEngine.reset_watchers()`` — the
episode boundary the engine API was built for. ``StuckActionWatcher`` and
``AnomalousForceWatcher`` both carry per-episode state (repeat count / force
history); without the boundary reset that state leaks across episodes and the
first observation of the next episode false-trips.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from aeros.governance.types import RuntimeState, WatcherAlert
from aeros.governance.watcher.builtin import AnomalousForceWatcher, StuckActionWatcher
from aeros.governance.watcher.engine import WatcherEngine


class ExecutionWatchMonitor:
    """Owns a WatcherEngine of stateful watchers and resets it per episode.

    Default thresholds are deliberately conservative: in production the monitor
    is a backstop, not an aggressive detector — its job is to keep per-episode
    state clean (the boundary reset) and flag only egregious telemetry. Tests
    that want to exercise a trip pass tighter thresholds explicitly.
    """

    def __init__(
        self,
        *,
        max_repeats: int = 10,
        max_force: float = 10_000.0,
        max_rate: float = 10_000.0,
        engine: WatcherEngine | None = None,
    ) -> None:
        self._engine = engine if engine is not None else WatcherEngine()
        self._stuck = StuckActionWatcher(watcher_id="exec_stuck_action", max_repeats=max_repeats)
        self._force = AnomalousForceWatcher(
            watcher_id="exec_anomalous_force", max_force=max_force, max_rate=max_rate
        )
        self._ready = False

    async def _ensure_ready(self) -> None:
        """Register the watchers on the engine exactly once (idempotent)."""
        if self._ready:
            return
        await self._engine.register(self._stuck)
        await self._engine.register(self._force)
        self._ready = True

    async def begin_episode(self) -> None:
        """Episode boundary: clear residual watcher state before a new intent.

        Calls ``WatcherEngine.reset_watchers()`` so the previous intent's repeat
        counter and force history cannot false-trip this intent's first action.
        """
        await self._ensure_ready()
        self._engine.reset_watchers()

    async def observe(
        self,
        *,
        last_action: str,
        force: float | None = None,
        params: str = "",
        timestamp: str | None = None,
        world_state: Mapping[str, Any] | None = None,
    ) -> list[WatcherAlert]:
        """Run the watchers over one execution step and return any alerts.

        ``last_action`` / ``params`` feed the stuck-action counter; ``force``
        feeds the anomalous-force watcher. ``timestamp`` (telemetry time) makes
        the force-rate calculation deterministic; absent, the watcher falls back
        to wall-clock.
        """
        await self._ensure_ready()
        ws: dict[str, Any] = dict(world_state) if world_state else {}
        ws["last_action"] = last_action
        ws["last_action_params"] = params
        if force is not None:
            ws["force"] = float(force)
        state = RuntimeState(world_state=ws, timestamp=timestamp or "")
        return await self._engine.run_once(state)

    @property
    def engine(self) -> WatcherEngine:
        """The underlying engine (exposed for inspection / tests)."""
        return self._engine

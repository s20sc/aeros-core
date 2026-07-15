"""WatcherEngine: runtime anomaly detection via pluggable Watcher components."""

from __future__ import annotations

import asyncio
import logging
from abc import ABC, abstractmethod
from collections.abc import Awaitable, Callable
from typing import TYPE_CHECKING

from aeros.governance.types import RuntimeState, Severity, WatcherAlert

if TYPE_CHECKING:
    from aeros.governance.audit.logger import AuditLogger

logger = logging.getLogger(__name__)


class Watcher(ABC):
    """Abstract base class for runtime state watchers."""

    watcher_id: str
    interval: float = 1.0  # check frequency in seconds

    @abstractmethod
    async def check(self, state: RuntimeState) -> WatcherAlert | None:
        """Inspect runtime state and return an alert if an anomaly is detected."""
        ...

    def reset(self) -> None:
        """Clear any per-episode accumulated state.

        Called at episode boundaries so state from one episode (repeat counters,
        force history, ...) does not leak into the next and cause a false trip.
        Stateless watchers keep the default no-op.
        """
        return None


class AlertHandler:
    """Routes alerts by severity: info→log, warning→notify, critical→escalate."""

    def __init__(self, audit_logger: AuditLogger | None = None) -> None:
        """Initialize handler with optional audit logger backend."""
        self._audit_logger = audit_logger
        self._alerts: list[WatcherAlert] = []

    async def handle(self, alert: WatcherAlert) -> None:
        """Process a watcher alert based on severity level."""
        self._alerts.append(alert)

        if alert.severity == Severity.INFO:
            logger.info(
                "Watcher alert [INFO] watcher=%s: %s",
                alert.watcher_id,
                alert.message,
            )
        elif alert.severity == Severity.WARNING:
            logger.warning(
                "Watcher alert [WARNING] watcher=%s: %s",
                alert.watcher_id,
                alert.message,
            )
        elif alert.severity in (Severity.ERROR, Severity.CRITICAL):
            logger.error(
                "Watcher alert [%s] watcher=%s: %s — escalating",
                alert.severity.value.upper(),
                alert.watcher_id,
                alert.message,
            )

        if self._audit_logger is not None:
            await self._audit_logger.log_watcher_alert(alert)

    def get_alerts(self) -> list[WatcherAlert]:
        """Return all received alerts (used in testing)."""
        return list(self._alerts)


class WatcherEngine:
    """Manages a registry of Watcher instances and drives the watch loop."""

    def __init__(self, handler: AlertHandler | None = None) -> None:
        """Initialize engine with optional alert handler."""
        self._handler = handler
        self._watchers: dict[str, Watcher] = {}
        self._running = False
        self._tasks: dict[str, asyncio.Task[None]] = {}

    async def register(self, watcher: Watcher) -> None:
        """Register a watcher; if engine is running, start its loop immediately."""
        self._watchers[watcher.watcher_id] = watcher
        logger.debug("Registered watcher: %s", watcher.watcher_id)

    async def unregister(self, watcher_id: str) -> None:
        """Unregister a watcher by ID and cancel its running task if any."""
        self._watchers.pop(watcher_id, None)
        task = self._tasks.pop(watcher_id, None)
        if task is not None and not task.done():
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass
        logger.debug("Unregistered watcher: %s", watcher_id)

    def reset_watchers(self) -> None:
        """Reset every registered watcher at an episode boundary.

        Mirrors RuntimeSafety.reset_metrics(): callers invoke this between
        episodes so stateful watchers do not carry repeat counters or force
        history across the boundary and false-trip on the next episode's first
        observation.
        """
        for watcher in self._watchers.values():
            watcher.reset()
        logger.debug("Reset %d watcher(s) at episode boundary", len(self._watchers))

    async def run_once(self, state: RuntimeState) -> list[WatcherAlert]:
        """Run all registered watchers once and return collected alerts.

        Each watcher runs independently; exceptions are caught per-watcher
        so one failing watcher does not block others.
        """
        alerts: list[WatcherAlert] = []

        async def _safe_check(watcher: Watcher) -> WatcherAlert | None:
            try:
                return await watcher.check(state)
            except Exception:
                logger.exception("Watcher %s raised an exception during check", watcher.watcher_id)
                return None

        results = await asyncio.gather(*(_safe_check(w) for w in self._watchers.values()))
        for result in results:
            if result is not None:
                alerts.append(result)
                if self._handler is not None:
                    await self._handler.handle(result)

        return alerts

    async def start(self, state_provider: Callable[[], Awaitable[RuntimeState]]) -> None:
        """Start continuous per-watcher monitoring loops using asyncio tasks."""
        if self._running:
            return
        self._running = True
        for watcher in self._watchers.values():
            self._tasks[watcher.watcher_id] = asyncio.create_task(
                self._watch_loop(watcher, state_provider),
                name=f"watcher-{watcher.watcher_id}",
            )
        logger.info("WatcherEngine started with %d watcher(s)", len(self._watchers))

    async def stop(self) -> None:
        """Cancel all running watcher tasks and wait for them to finish."""
        self._running = False
        for task in self._tasks.values():
            if not task.done():
                task.cancel()
        if self._tasks:
            await asyncio.gather(*self._tasks.values(), return_exceptions=True)
        self._tasks.clear()
        logger.info("WatcherEngine stopped")

    async def _watch_loop(
        self,
        watcher: Watcher,
        state_provider: Callable[[], Awaitable[RuntimeState]],
    ) -> None:
        """Continuously run a single watcher at its configured interval."""
        while self._running:
            try:
                state = await state_provider()
                alert = await watcher.check(state)
                if alert is not None and self._handler is not None:
                    await self._handler.handle(alert)
            except asyncio.CancelledError:
                break
            except Exception:
                logger.exception("Watcher %s loop error (continuing)", watcher.watcher_id)
            await asyncio.sleep(watcher.interval)

    @property
    def watcher_count(self) -> int:
        """Return the number of registered watchers."""
        return len(self._watchers)

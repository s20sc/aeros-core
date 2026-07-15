"""WatcherBridge — monitors execution for timeout or anomalies.

In demo mode, detects slow execution via inject_slow context flag
or an elapsed-time timeout, and emits warn trace events.
"""

from __future__ import annotations

import asyncio
import logging
from datetime import UTC, datetime

from bridge.schemas.aeros_decision import ExecutionTraceEvent

logger = logging.getLogger(__name__)


def _now() -> str:
    """Return current UTC time as ISO-8601 string."""
    return datetime.now(UTC).isoformat()


def _warn_event(message: str, metadata: dict[str, str] | None = None) -> ExecutionTraceEvent:
    """Build a watcher-stage warn event."""
    return ExecutionTraceEvent(
        timestamp=_now(),
        stage="watcher",
        event_type="warn",
        message=message,
        metadata=metadata or {},
    )


def _info_event(message: str) -> ExecutionTraceEvent:
    """Build a watcher-stage info event."""
    return ExecutionTraceEvent(
        timestamp=_now(),
        stage="watcher",
        event_type="info",
        message=message,
        metadata={},
    )


class WatcherBridge:
    """Observes an in-flight execution and emits events on anomaly.

    For demo purposes, supports inject_slow flag to simulate a slow execution
    and a configurable timeout to trigger a warning event.
    """

    def __init__(self, execution_store: dict[str, dict] | None = None) -> None:
        # Optional reference to the shared execution state store
        self._store = execution_store or {}

    async def watch(
        self,
        execution_id: str,
        timeout: float = 30.0,
        inject_slow: bool = False,
    ) -> list[ExecutionTraceEvent]:
        """Watch execution until done or timeout.

        Returns a list of watcher events. Emits a warn event on timeout
        or when inject_slow is set (demo mode).
        """
        events: list[ExecutionTraceEvent] = []
        events.append(_info_event(f"Watcher started for execution_id={execution_id}"))

        if inject_slow:
            # Simulate a slow execution exceeding threshold
            await asyncio.sleep(0.05)
            events.append(
                _warn_event(
                    f"Execution {execution_id} is running slow (inject_slow=True)",
                    metadata={"execution_id": execution_id, "reason": "inject_slow"},
                )
            )
            return events

        # Poll the execution store for completion, respect timeout
        deadline = asyncio.get_event_loop().time() + timeout
        poll_interval = 0.1

        while asyncio.get_event_loop().time() < deadline:
            state = self._store.get(execution_id, {})
            status = state.get("status")
            if status in ("done", "failed"):
                events.append(
                    _info_event(f"Execution {execution_id} finished with status={status}")
                )
                return events
            await asyncio.sleep(poll_interval)

        # Timeout reached
        events.append(
            _warn_event(
                f"Execution {execution_id} timed out after {timeout}s",
                metadata={"execution_id": execution_id, "timeout_s": str(timeout)},
            )
        )
        logger.warning("execution_id=%s watcher timeout after %.1fs", execution_id, timeout)
        return events

"""Built-in watcher implementations.

Provides: DriftDetector, TimeoutWatcher, ResourceMonitor,
AnomalousForceWatcher, StuckActionWatcher.
"""

from __future__ import annotations

import logging
import uuid
from collections import deque
from datetime import UTC, datetime
from typing import Any

from aeros.governance.types import RuntimeState, Severity, WatcherAlert
from aeros.governance.watcher.engine import Watcher

logger = logging.getLogger(__name__)


def _new_alert_id() -> str:
    """Generate a unique alert identifier."""
    return str(uuid.uuid4())


def _now_iso() -> str:
    """Return current UTC time as ISO 8601 string."""
    return datetime.now(tz=UTC).isoformat()


class DriftDetector(Watcher):
    """Detect when actual world state drifts from the expected state."""

    def __init__(
        self,
        watcher_id: str = "drift_detector",
        expected_state: dict[str, Any] | None = None,
        threshold: float = 0.1,
        interval: float = 1.0,
    ) -> None:
        """Configure with expected baseline state and acceptable drift threshold."""
        self.watcher_id = watcher_id
        self.interval = interval
        self._expected = expected_state or {}
        self._threshold = threshold

    def _compute_drift(self, actual: dict[str, Any]) -> float:
        """Compute fraction of expected keys whose values differ from actual.

        Returns a value in [0, 1] where 0 = no drift, 1 = all keys differ.
        """
        if not self._expected:
            return 0.0
        differing = sum(
            1 for key, expected_val in self._expected.items() if actual.get(key) != expected_val
        )
        return differing / len(self._expected)

    async def check(self, state: RuntimeState) -> WatcherAlert | None:
        """Return a WARNING alert when drift fraction exceeds the threshold."""
        drift = self._compute_drift(state.world_state)
        if drift <= self._threshold:
            return None

        logger.debug(
            "DriftDetector %s: drift=%.2f > threshold=%.2f",
            self.watcher_id,
            drift,
            self._threshold,
        )
        return WatcherAlert(
            alert_id=_new_alert_id(),
            watcher_id=self.watcher_id,
            severity=Severity.WARNING,
            message=f"State drift detected: {drift:.0%} of expected keys differ",
            context={
                "drift_fraction": drift,
                "threshold": self._threshold,
                "expected": self._expected,
                "actual": dict(state.world_state),
            },
            timestamp=_now_iso(),
        )


class TimeoutWatcher(Watcher):
    """Alert when an agent has been executing for longer than the allowed duration."""

    def __init__(
        self,
        watcher_id: str = "timeout_watcher",
        max_duration_sec: float = 60.0,
        interval: float = 1.0,
    ) -> None:
        """Configure with maximum allowed execution duration in seconds."""
        self.watcher_id = watcher_id
        self.interval = interval
        self._max_duration = max_duration_sec

    async def check(self, state: RuntimeState) -> WatcherAlert | None:
        """Return a CRITICAL alert if the state timestamp is older than max_duration."""
        if not state.timestamp:
            return None

        try:
            state_time = datetime.fromisoformat(state.timestamp)
        except ValueError:
            logger.warning(
                "TimeoutWatcher %s: invalid timestamp format: %s",
                self.watcher_id,
                state.timestamp,
            )
            return None

        # Treat naive (timezone-unaware) timestamps as UTC to avoid TypeError when
        # subtracting from the aware datetime returned by datetime.now(tz=UTC).
        if state_time.tzinfo is None:
            state_time = state_time.replace(tzinfo=UTC)

        elapsed = (datetime.now(tz=UTC) - state_time).total_seconds()
        if elapsed <= self._max_duration:
            return None

        logger.debug(
            "TimeoutWatcher %s: elapsed=%.1fs > max=%.1fs",
            self.watcher_id,
            elapsed,
            self._max_duration,
        )
        return WatcherAlert(
            alert_id=_new_alert_id(),
            watcher_id=self.watcher_id,
            severity=Severity.CRITICAL,
            message=f"Execution timeout: running for {elapsed:.1f}s (max {self._max_duration}s)",
            context={
                "elapsed_sec": elapsed,
                "max_duration_sec": self._max_duration,
                "state_timestamp": state.timestamp,
            },
            timestamp=_now_iso(),
        )


class ResourceMonitor(Watcher):
    """Monitor CPU and memory usage and alert when thresholds are breached."""

    def __init__(
        self,
        watcher_id: str = "resource_monitor",
        cpu_threshold: float = 90.0,
        memory_threshold: float = 90.0,
        interval: float = 2.0,
    ) -> None:
        """Configure with percentage thresholds for CPU and memory."""
        self.watcher_id = watcher_id
        self.interval = interval
        self._cpu_threshold = cpu_threshold
        self._memory_threshold = memory_threshold

    async def check(self, state: RuntimeState) -> WatcherAlert | None:
        """Return a WARNING alert if CPU or memory usage exceeds configured thresholds."""
        cpu = state.resource_usage.get("cpu", 0.0)
        memory = state.resource_usage.get("memory", 0.0)

        breaches: list[str] = []
        if cpu > self._cpu_threshold:
            breaches.append(f"CPU {cpu:.1f}% > {self._cpu_threshold:.1f}%")
        if memory > self._memory_threshold:
            breaches.append(f"memory {memory:.1f}% > {self._memory_threshold:.1f}%")

        if not breaches:
            return None

        message = "Resource threshold exceeded: " + ", ".join(breaches)
        logger.debug("ResourceMonitor %s: %s", self.watcher_id, message)
        return WatcherAlert(
            alert_id=_new_alert_id(),
            watcher_id=self.watcher_id,
            severity=Severity.WARNING,
            message=message,
            context={
                "cpu": cpu,
                "memory": memory,
                "cpu_threshold": self._cpu_threshold,
                "memory_threshold": self._memory_threshold,
                "breaches": breaches,
            },
            timestamp=_now_iso(),
        )


class AnomalousForceWatcher(Watcher):
    """Detect sudden spikes in force/torque readings.

    Monitors ``world_state["force"]`` (or ``world_state["forces"]`` as a list)
    and emits a CRITICAL alert when the absolute force exceeds *max_force* or
    when the rate of change between consecutive readings exceeds *max_rate*.
    """

    def __init__(
        self,
        watcher_id: str = "anomalous_force",
        max_force: float = 100.0,
        max_rate: float = 50.0,
        window_size: int = 10,
        interval: float = 0.1,
    ) -> None:
        """Configure force thresholds and history window.

        Args:
            max_force: Absolute force ceiling (N). Exceeding this is always an alert.
            max_rate: Maximum acceptable rate of force change (N/s) between readings.
            window_size: Number of recent readings to keep for rate calculation.
            interval: Check frequency in seconds.
        """
        self.watcher_id = watcher_id
        self.interval = interval
        self._max_force = max_force
        self._max_rate = max_rate
        self._history: deque[dict[str, Any]] = deque(maxlen=max(window_size, 2))

    def _extract_force(self, state: RuntimeState) -> float | None:
        """Extract the primary force value from runtime state."""
        ws = state.world_state
        # Direct scalar
        if "force" in ws:
            val = ws["force"]
            if isinstance(val, (int, float)):
                return float(val)
        # List of force readings — use max absolute
        if "forces" in ws:
            val = ws["forces"]
            if isinstance(val, (list, tuple)):
                numeric = [v for v in val if isinstance(v, (int, float))]
                if numeric:
                    return float(max(abs(v) for v in numeric))
        return None

    def _compute_rate(self, force: float, timestamp: str) -> float | None:
        """Compute rate of change compared to the most recent prior reading."""
        if not self._history:
            return None
        prev = self._history[-1]
        prev_force = prev.get("force", 0.0)
        try:
            prev_ts = datetime.fromisoformat(prev.get("timestamp", ""))
            cur_ts = datetime.fromisoformat(timestamp)
            if prev_ts.tzinfo is None:
                prev_ts = prev_ts.replace(tzinfo=UTC)
            if cur_ts.tzinfo is None:
                cur_ts = cur_ts.replace(tzinfo=UTC)
            dt = (cur_ts - prev_ts).total_seconds()
            if dt <= 0:
                return None
            return float(abs(force - prev_force) / dt)
        except (ValueError, TypeError):
            return None

    def reset(self) -> None:
        """Clear force history so a new episode starts with no prior readings."""
        self._history.clear()

    async def check(self, state: RuntimeState) -> WatcherAlert | None:
        """Return CRITICAL if force exceeds threshold or rate spikes."""
        force = self._extract_force(state)
        if force is None:
            return None

        # Prefer the telemetry timestamp so the rate calculation is deterministic
        # and reproducible; fall back to wall-clock only when state carries none.
        reading_ts = state.timestamp or _now_iso()
        reasons: list[str] = []

        # Absolute threshold check
        if abs(force) > self._max_force:
            reasons.append(f"force {force:.1f}N exceeds max {self._max_force:.1f}N")

        # Rate of change check
        rate = self._compute_rate(force, reading_ts)
        if rate is not None and rate > self._max_rate:
            reasons.append(f"rate {rate:.1f}N/s exceeds max {self._max_rate:.1f}N/s")

        # Record in history regardless
        self._history.append({"force": force, "timestamp": reading_ts})

        if not reasons:
            return None

        message = "Anomalous force: " + "; ".join(reasons)
        logger.debug("AnomalousForceWatcher %s: %s", self.watcher_id, message)
        return WatcherAlert(
            alert_id=_new_alert_id(),
            watcher_id=self.watcher_id,
            severity=Severity.CRITICAL,
            message=message,
            context={
                "force": force,
                "max_force": self._max_force,
                "rate": rate,
                "max_rate": self._max_rate,
                "reasons": reasons,
            },
            timestamp=reading_ts,
        )


class StuckActionWatcher(Watcher):
    """Detect when the agent repeats the same action (skill + parameters) too many times.

    Monitors ``world_state["last_action"]`` and counts consecutive repetitions.
    When the count exceeds *max_repeats*, emits a WARNING alert.
    """

    def __init__(
        self,
        watcher_id: str = "stuck_action",
        max_repeats: int = 5,
        interval: float = 1.0,
    ) -> None:
        """Configure the repetition threshold.

        Args:
            max_repeats: Number of consecutive identical actions before alerting.
            interval: Check frequency in seconds.
        """
        self.watcher_id = watcher_id
        self.interval = interval
        self._max_repeats = max_repeats
        self._last_action: str = ""
        self._repeat_count: int = 0

    def reset(self) -> None:
        """Clear the repeat tracker so a new episode starts the count from zero."""
        self._last_action = ""
        self._repeat_count = 0

    def _action_key(self, state: RuntimeState) -> str:
        """Derive a hashable key from the current action."""
        ws = state.world_state
        action = ws.get("last_action", "")
        params = ws.get("last_action_params", "")
        return f"{action}|{params}"

    async def check(self, state: RuntimeState) -> WatcherAlert | None:
        """Return WARNING if the same action has been repeated too many times."""
        key = self._action_key(state)

        if not key or key == "|":
            # No action recorded — reset counter
            self._last_action = ""
            self._repeat_count = 0
            return None

        if key == self._last_action:
            self._repeat_count += 1
        else:
            self._last_action = key
            self._repeat_count = 1

        if self._repeat_count <= self._max_repeats:
            return None

        action_name = state.world_state.get("last_action", "unknown")
        message = (
            f"Stuck action detected: '{action_name}' repeated "
            f"{self._repeat_count} times (max {self._max_repeats})"
        )
        logger.debug("StuckActionWatcher %s: %s", self.watcher_id, message)
        return WatcherAlert(
            alert_id=_new_alert_id(),
            watcher_id=self.watcher_id,
            severity=Severity.WARNING,
            message=message,
            context={
                "action": action_name,
                "repeat_count": self._repeat_count,
                "max_repeats": self._max_repeats,
                "params": state.world_state.get("last_action_params", ""),
            },
            timestamp=_now_iso(),
        )

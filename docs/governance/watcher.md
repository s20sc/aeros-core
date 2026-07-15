# Watcher Framework API

The Watcher Framework continuously monitors runtime signals and fires structured alerts when anomalies are detected. Watchers run as async tasks alongside agents and do not block execution.

## WatcherEngine

Central coordinator that registers watchers and routes their alerts to handlers.

```python
import asyncio
from aeros.governance.watcher import WatcherEngine, AlertHandler
from aeros.governance.watcher.builtin import DriftDetector, TimeoutWatcher, ResourceMonitor

async def main():
    engine = WatcherEngine()

    # Register built-in watchers
    engine.register(DriftDetector(threshold=0.05))
    engine.register(TimeoutWatcher(timeout_s=30.0))
    engine.register(ResourceMonitor(max_cpu_percent=80, max_memory_mb=1024))

    # Attach alert handler
    handler = AlertHandler(on_alert=handle_alert)
    engine.set_handler(handler)

    # Run alongside agent
    await engine.start()

async def handle_alert(alert):
    print(f"Alert [{alert.level}] from {alert.source}: {alert.message}")

asyncio.run(main())
```

`WatcherEngine` methods:

| Method | Description |
|--------|-------------|
| `register(watcher)` | Add a watcher to the engine |
| `set_handler(handler)` | Set the alert handler |
| `start()` | Start all watchers as async tasks |
| `stop()` | Gracefully stop all watchers |
| `push(signal)` | Push a runtime signal to all watchers |

## Built-in Watchers

### DriftDetector

Detects when a metric deviates from a reference baseline by more than a threshold.

```python
from aeros.governance.watcher.builtin import DriftDetector

# Alert if any metric drifts more than 5% from baseline
watcher = DriftDetector(threshold=0.05)

# Update baseline
watcher.set_baseline("joint_1_angle", 45.0)

# Push current reading
await watcher.observe({"joint_1_angle": 48.2})
# Fires alert if abs(48.2 - 45.0) / 45.0 > 0.05
```

### TimeoutWatcher

Fires an alert when an expected event does not arrive within a time limit.

```python
from aeros.governance.watcher.builtin import TimeoutWatcher

watcher = TimeoutWatcher(timeout_s=30.0)

# Reset the timer when the agent starts a task
watcher.reset("move_to_target")

# If the task completion event does not arrive within 30 s, an alert fires
await watcher.confirm("move_to_target")  # Call when task completes
```

### ResourceMonitor

Monitors CPU and memory consumption and fires an alert when limits are exceeded.

```python
from aeros.governance.watcher.builtin import ResourceMonitor

watcher = ResourceMonitor(
    max_cpu_percent=80,
    max_memory_mb=1024,
    poll_interval_s=1.0,
)

# ResourceMonitor polls autonomously when started via WatcherEngine
```

## Writing a Custom Watcher

Implement the `BaseWatcher` protocol:

```python
from aeros.governance.watcher import BaseWatcher, Alert, AlertLevel
from dataclasses import dataclass

@dataclass
class ForceWatcher(BaseWatcher):
    """Fire an alert when contact force exceeds a limit."""

    max_force_n: float
    source: str = "force_watcher"

    async def observe(self, signal: dict) -> Alert | None:
        force = signal.get("contact_force_n")
        if force is None:
            return None
        if force > self.max_force_n:
            return Alert(
                source=self.source,
                level=AlertLevel.WARNING,
                message=f"Contact force {force:.1f} N exceeds {self.max_force_n} N limit",
                data={"force": force},
            )
        return None
```

`Alert` fields:

| Field | Type | Description |
|-------|------|-------------|
| `source` | `str` | Watcher identifier |
| `level` | `AlertLevel` | `INFO`, `WARNING`, `ERROR`, `CRITICAL` |
| `message` | `str` | Human-readable description |
| `data` | `dict` | Additional structured context |
| `timestamp` | `float` | Unix timestamp (auto-set) |

## AlertHandler Configuration

```python
from aeros.governance.watcher import AlertHandler, AlertLevel

async def on_alert(alert):
    if alert.level == AlertLevel.CRITICAL:
        # Trigger immediate recovery
        await recovery_orchestrator.handle(alert)
    elif alert.level == AlertLevel.WARNING:
        # Log and continue
        await audit_logger.log("alert", {"alert": alert})

handler = AlertHandler(
    on_alert=on_alert,
    min_level=AlertLevel.WARNING,   # Ignore INFO alerts
    dedupe_window_s=5.0,            # Suppress duplicate alerts within 5 s
)
```

`AlertHandler` constructor parameters:

| Parameter | Default | Description |
|-----------|---------|-------------|
| `on_alert` | required | Async callable receiving `Alert` |
| `min_level` | `INFO` | Minimum alert level to process |
| `dedupe_window_s` | `0.0` | Seconds to suppress duplicate alerts |

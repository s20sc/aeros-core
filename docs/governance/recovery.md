# Recovery Orchestrator API

The Recovery Orchestrator executes structured recovery when the Watcher Framework or external systems raise alerts. Recovery is organized into four levels, from least to most disruptive.

## Four-Level Recovery Hierarchy

| Level | Name | Description |
|-------|------|-------------|
| 1 | **Retry** | Repeat the failed operation with optional backoff |
| 2 | **Fallback** | Switch to an alternative execution path or reduced capability |
| 3 | **Degrade** | Continue with non-critical features disabled |
| 4 | **SafeStop** | Halt all motion and enter a known-safe state |

Recovery levels are attempted in order. If level 1 fails, level 2 is tried, and so on.

## RecoveryOrchestrator

```python
import asyncio
from aeros.governance.recovery import RecoveryOrchestrator, RecoveryConfig
from aeros.governance.recovery.strategies import Retry, Fallback, Degrade, SafeStop

async def main():
    config = RecoveryConfig(
        max_retries=3,
        retry_delay_s=1.0,
        retry_backoff=2.0,
    )

    orchestrator = RecoveryOrchestrator(config=config)

    # Register strategies per alert source
    orchestrator.register("timeout_watcher", [
        Retry(max_attempts=3, delay_s=1.0),
        Fallback(fallback_fn=use_safe_trajectory),
        SafeStop(),
    ])

    orchestrator.register("resource_monitor", [
        Degrade(disable=["visual_tracking"]),
        SafeStop(),
    ])

    # Handle an alert (called by AlertHandler)
    from aeros.governance.watcher import Alert, AlertLevel
    alert = Alert(source="timeout_watcher", level=AlertLevel.ERROR, message="Task timed out")
    outcome = await orchestrator.handle(alert)
    print(f"Recovery outcome: {outcome.level_reached}, success={outcome.success}")

async def use_safe_trajectory():
    print("Executing safe fallback trajectory")

asyncio.run(main())
```

`RecoveryOrchestrator` methods:

| Method | Description |
|--------|-------------|
| `register(source, strategies)` | Bind a list of strategies to an alert source |
| `handle(alert)` | Execute recovery; returns `RecoveryOutcome` |
| `set_default(strategies)` | Fallback strategies for unregistered sources |

`RecoveryOutcome` fields:

| Field | Type | Description |
|-------|------|-------------|
| `success` | `bool` | True if any strategy succeeded |
| `level_reached` | `int` | Highest level attempted (1-4) |
| `error` | `str \| None` | Error message if all strategies failed |

## Built-in Strategies

### Retry

```python
from aeros.governance.recovery.strategies import Retry

strategy = Retry(
    max_attempts=3,
    delay_s=1.0,
    backoff=2.0,          # Multiply delay by this factor each attempt
    target_fn=None,       # Optional: async fn to retry; defaults to re-raising
)
```

### Fallback

```python
from aeros.governance.recovery.strategies import Fallback

async def safe_move():
    # Execute a conservative, pre-validated trajectory
    pass

strategy = Fallback(fallback_fn=safe_move)
```

### Degrade

Disables named non-critical subsystems and continues operation.

```python
from aeros.governance.recovery.strategies import Degrade

strategy = Degrade(
    disable=["visual_tracking", "force_feedback"],
    notify_fn=None,  # Optional: async fn called with list of disabled features
)
```

### SafeStop

Sends a halt command and blocks until the robot reaches a rest state.

```python
from aeros.governance.recovery.strategies import SafeStop

strategy = SafeStop(
    halt_fn=None,        # Optional: async fn that sends the stop command
    timeout_s=10.0,      # Time to wait for confirmation of stopped state
)
```

## Writing a Custom RecoveryStrategy

```python
from aeros.governance.recovery import RecoveryStrategy, RecoveryContext

class RestartSubsystem(RecoveryStrategy):
    """Restart a named ROS 2 node."""

    def __init__(self, node_name: str) -> None:
        self.node_name = node_name

    async def execute(self, context: RecoveryContext) -> bool:
        try:
            await context.runtime.restart_node(self.node_name)
            return True
        except Exception:
            return False
```

## RecoveryConfig

```python
from aeros.governance.recovery import RecoveryConfig

config = RecoveryConfig(
    max_retries=3,          # Default retry attempts
    retry_delay_s=1.0,      # Initial delay between retries
    retry_backoff=2.0,      # Exponential backoff multiplier
    level_timeout_s=30.0,   # Max time per recovery level
    audit_logger=logger,    # Optional AuditLogger; logs all recovery events
)
```

All recovery events — attempt started, strategy succeeded, strategy failed, level escalation — are automatically logged when `audit_logger` is set.

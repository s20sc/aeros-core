# Rollback

The rollback subsystem provides two mechanisms for reverting an ECM to a prior version: manual invocation via `RollbackOrchestrator` and automated condition-based monitoring via `RollbackMonitor`.

## RollbackOrchestrator

`RollbackOrchestrator` executes the mechanical steps of a rollback and records an immutable audit entry for every operation.

### Usage

```python
from aeros.evolution.rollback import RollbackOrchestrator
from aeros.evolution.registry import VersionRegistry
from aeros.evolution.types import RollbackTrigger

async with VersionRegistry("ecm.db") as registry:
    orchestrator = RollbackOrchestrator(
        registry=registry,
        audit_logger=None,  # optional callable receiving RollbackRecord
    )

    result = await orchestrator.rollback(
        ecm_id="robot-arm",
        target_version="1.0.0",   # omit to auto-select previous deprecated version
        reason="High latency spike detected",
        trigger=RollbackTrigger.MANUAL,
    )

    if result.success:
        print(f"Rolled back from {result.from_version} to {result.to_version}")
        print(f"Duration: {result.duration:.3f}s")
    else:
        print(f"Rollback failed: {result.error}")
```

### Rollback Steps

1. Find the current `PUBLISHED` version for `ecm_id`.
2. Resolve the target version — explicit `target_version` or the most recent `DEPRECATED` version.
3. Transition the current version to `DEPRECATED`.
4. Bypass the normal status-transition guard to re-publish the target version directly.
5. Record a `RollbackRecord` in the in-memory audit history and emit to `audit_logger`.

### RollbackResult Fields

| Field | Type | Description |
|-------|------|-------------|
| `success` | `bool` | Whether the rollback completed without error |
| `ecm_id` | `str` | Identifier of the rolled-back ECM |
| `from_version` | `str` | Version that was active before rollback |
| `to_version` | `str` | Version that is now active after rollback |
| `duration` | `float` | Wall-clock time in seconds |
| `error` | `str \| None` | Error message if `success=False` |

### Audit History

```python
history = await orchestrator.get_rollback_history("robot-arm")
for record in history:
    print(f"{record.timestamp}: {record.from_version} -> {record.to_version} ({record.trigger.value})")
```

## Rollback Triggers

| Trigger | Description |
|---------|-------------|
| `MANUAL` | Operator-initiated rollback |
| `AUTO_PERFORMANCE` | Triggered by `PerformanceDegradationCondition` |
| `AUTO_POLICY` | Triggered by `PolicyViolationCondition` |
| `AUTO_REGRESSION` | Triggered by `BehavioralRegressionCondition` |

## RollbackMonitor

`RollbackMonitor` polls a metrics provider at a configurable interval and automatically triggers a rollback when any `RollbackCondition` evaluates to `True`.

### Built-in Conditions

#### PerformanceDegradationCondition

Triggers when `success_rate < (1 - success_rate_threshold)`.

```python
from aeros.evolution.rollback import PerformanceDegradationCondition

# Trigger rollback if error rate exceeds 5%
condition = PerformanceDegradationCondition(success_rate_threshold=0.05)
```

#### PolicyViolationCondition

Triggers when `policy_violation_count > max_violations`.

```python
from aeros.evolution.rollback import PolicyViolationCondition

# Trigger rollback on any policy violation
condition = PolicyViolationCondition(max_violations=0)
```

#### BehavioralRegressionCondition

Triggers when `success_rate < (1 - regression_rate_threshold)`.

```python
from aeros.evolution.rollback import BehavioralRegressionCondition

# Trigger rollback if regression rate exceeds 10%
condition = BehavioralRegressionCondition(regression_rate_threshold=0.1)
```

### Monitor Usage

```python
from aeros.evolution.rollback import RollbackMonitor
from aeros.evolution.types import DeploymentMetrics

def get_live_metrics() -> DeploymentMetrics:
    return DeploymentMetrics(
        ecm_id="robot-arm",
        version="2.0.0",
        success_rate=0.92,
        avg_latency_ms=45.0,
        policy_violation_count=0,
    )

monitor = RollbackMonitor(
    orchestrator=orchestrator,
    conditions=(
        PerformanceDegradationCondition(success_rate_threshold=0.05),
        PolicyViolationCondition(max_violations=0),
    ),
    check_interval_seconds=30.0,
)

await monitor.start(
    ecm_id="robot-arm",
    version="2.0.0",
    metrics_provider=get_live_metrics,
)

# Later, to stop monitoring:
await monitor.stop()
```

### Monitor Behavior

- Runs as a background `asyncio.Task` via `monitor.start()`.
- On each tick, calls `metrics_provider()` and evaluates all conditions in order.
- If any condition fires, calls `orchestrator.rollback()` with `trigger=AUTO_PERFORMANCE` and stops the polling loop.
- `monitor.stop()` cancels the task cleanly.

## Custom Rollback Conditions

Extend `RollbackCondition` to implement project-specific thresholds.

```python
from aeros.evolution.rollback import RollbackCondition
from aeros.evolution.types import DeploymentMetrics

class HighLatencyCondition(RollbackCondition):
    def __init__(self, max_latency_ms: float = 200.0) -> None:
        self._max = max_latency_ms

    def evaluate(self, metrics: DeploymentMetrics) -> bool:
        return metrics.avg_latency_ms > self._max
```

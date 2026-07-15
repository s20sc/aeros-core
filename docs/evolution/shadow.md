# Shadow Mode

Shadow Mode runs the old and new ECM skill versions in parallel for each invocation. The old version is the source of truth — its result is always returned to the caller. The new version executes under a configurable timeout, and its errors never propagate. The `DiffEngine` then analyses the output pairs to quantify behavioral regressions before traffic is committed.

## Components

### ShadowRunner

`ShadowRunner` executes a single paired invocation. It accepts two async callables — the old and new skill functions — plus a shared arguments dictionary.

```python
from aeros.evolution.shadow import ShadowRunner
from aeros.evolution.diff import DiffEngine

diff_engine = DiffEngine()
runner = ShadowRunner(
    diff_engine=diff_engine,
    audit_logger=None,       # optional callable receiving ShadowRunResult
    shadow_timeout_seconds=10.0,
)

result = await runner.run_once(
    old_skill_fn=old_grasp,
    new_skill_fn=new_grasp,
    skill_name="grasp",
    args={"target": "cup"},
)

print(result.run_id)
print(result.old_output)
print(result.new_output)
```

### ShadowSession

`ShadowSession` orchestrates multiple `ShadowRunner.run_once` calls and aggregates results via `DiffEngine.behavioral_diff`. It determines whether the new version is safe to promote based on a configurable regression rate threshold.

```python
from aeros.evolution.shadow import ShadowRunner, ShadowSession

session = ShadowSession(
    runner=runner,
    diff_engine=diff_engine,
    n_runs=10,                    # total invocations
    regression_threshold=0.1,    # max tolerable regression rate (10%)
)

session_result = await session.execute(
    old_skill_fn=old_grasp,
    new_skill_fn=new_grasp,
    skill_name="grasp",
    args_sequence=(
        {"target": "cup"},
        {"target": "bottle"},
        {"target": "box"},
    ),
)

if session_result.passed:
    print("No regressions detected — safe to promote")
else:
    print(f"Regression rate: {session_result.behavioral_diff.regression_rate:.1%}")
```

## Behavioral Diff

`DiffEngine.behavioral_diff` compares `old_output` vs `new_output` for each `ShadowRunResult`. It detects three regression types:

| Regression Type | Condition |
|----------------|-----------|
| `missing_field` | A key present in `old_output` is absent from `new_output` |
| `type_change` | The same key has a different Python type |
| `value_change` | The same key has an equal type but a different value |

Extra keys in `new_output` that were not in `old_output` are not counted as regressions.

### Regression Status Thresholds

| Status | Condition |
|--------|-----------|
| `CLEAN` | `regression_rate <= 5%` |
| `DEGRADED` | `5% < regression_rate <= 20%` |
| `CRITICAL` | `regression_rate > 20%` |

## Session Result Fields

```python
from aeros.evolution.types import ShadowSessionResult

result: ShadowSessionResult
result.ecm_id            # str: skill/ECM identifier
result.old_version       # str: old version label
result.new_version       # str: new version label
result.n_runs            # int: number of paired executions completed
result.behavioral_diff   # BehavioralDiffReport
result.passed            # bool: True iff regression_rate < threshold
result.summary           # str: human-readable one-line summary
```

## BehavioralDiffReport Fields

```python
from aeros.evolution.types import BehavioralDiffReport

report: BehavioralDiffReport
report.total_runs         # int: total shadow runs analysed
report.regression_count   # int: runs with at least one regression
report.regression_rate    # float: regression_count / total_runs
report.regressions        # tuple[BehavioralRegression, ...]: individual findings
report.status             # BehavioralDiffStatus: CLEAN | DEGRADED | CRITICAL
```

## Timeout and Error Handling

- The new skill function runs with an `asyncio.wait_for` deadline set by `shadow_timeout_seconds`.
- On timeout, `new_output` is set to `{"error": "timeout"}`.
- On any other exception, `new_output` is set to `{"error": "<exception message>"}`.
- Neither case raises to the caller; the old version's output is always returned.

## Integration with the Pipeline

`Stage3ShadowMode` in `GatedPipeline` wraps a `ShadowSession` instance. When `config.skip_shadow=True`, the stage returns `SKIPPED` and the session is bypassed entirely.

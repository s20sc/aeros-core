# Gated Pipeline

The `GatedPipeline` orchestrates a six-stage deployment process for ECM version upgrades. Each stage must pass before the next begins. A `BLOCK`-mode stage failure halts the pipeline immediately; a `WARN`-mode failure records the issue and allows execution to continue.

## Stage Overview

| Stage | Class | Failure Mode | Purpose |
|-------|-------|-------------|---------|
| 1 | `Stage1ContractCheck` | BLOCK | Validates contract compatibility between versions |
| 2 | `Stage2PolicyCheck` | BLOCK | Verifies new permissions are policy-allowed |
| 3 | `Stage3ShadowMode` | BLOCK | Detects behavioral regressions via parallel execution |
| 4 | `Stage4CanaryDeploy` | WARN | Records canary traffic split metadata |
| 5 | `Stage5FullActivation` | BLOCK | Promotes the new version to PUBLISHED in the registry |
| 6 | `Stage6OldVersionRetention` | WARN | Logs old version retention deadline |

## Pipeline Configuration

All stages accept a `PipelineConfig` instance to tune their behavior.

```python
from aeros.evolution.types import PipelineConfig

config = PipelineConfig(
    shadow_mode_runs=10,              # Number of shadow executions
    shadow_regression_threshold=0.1, # Max tolerable regression rate (10%)
    canary_percentage=0.05,          # Traffic fraction for canary (5%)
    canary_duration_minutes=60,      # Canary observation window
    old_version_retention_days=7,    # Days before old version is archived
    auto_rollback_on_failure=True,   # Trigger rollback if pipeline fails
    skip_shadow=False,               # Set True to bypass Stage3
    skip_canary=False,               # Set True to bypass Stage4
    require_manual_approval_before_full=False,  # Human gate before Stage5
)
```

## Usage

```python
import asyncio
from aeros.evolution.gated import (
    GatedPipeline,
    Stage1ContractCheck,
    Stage2PolicyCheck,
    Stage3ShadowMode,
    Stage4CanaryDeploy,
    Stage5FullActivation,
    Stage6OldVersionRetention,
)
from aeros.evolution.shadow import ShadowRunner, ShadowSession
from aeros.evolution.diff import DiffEngine
from aeros.evolution.registry import VersionRegistry
from aeros.evolution.types import PipelineConfig

async def deploy_new_version(
    registry,
    checker,
    old_skill_fn,
    new_skill_fn,
    args_sequence,
) -> None:
    config = PipelineConfig(shadow_mode_runs=5)
    diff_engine = DiffEngine()
    runner = ShadowRunner(diff_engine=diff_engine)
    session = ShadowSession(runner=runner, diff_engine=diff_engine, n_runs=5)

    pipeline = GatedPipeline(
        stages=[
            Stage1ContractCheck(contract_checker=checker),
            Stage2PolicyCheck(blocked_permissions={"admin_write"}),
            Stage3ShadowMode(shadow_session=session, config=config),
            Stage4CanaryDeploy(config=config),
            Stage5FullActivation(registry=registry),
            Stage6OldVersionRetention(config=config),
        ],
        registry=registry,
        config=config,
    )

    result = await pipeline.deploy(
        ecm_id="robot-arm",
        new_version="2.0.0",
        old_version="1.0.0",
    )
    print(f"Deployment: {result.final_status.value}")
    print(f"Duration: {result.duration:.2f}s")

asyncio.run(deploy_new_version(...))
```

## Stage Status Values

| Status | Meaning |
|--------|---------|
| `PENDING` | Stage not yet started |
| `RUNNING` | Stage is executing |
| `PASSED` | Stage completed successfully |
| `FAILED` | Stage failed; pipeline behavior depends on `FailureMode` |
| `SKIPPED` | Stage was bypassed via config (e.g., `skip_shadow=True`) |
| `BLOCKED` | Stage could not run due to a prior blocking failure |

## Deployment Result

`GatedPipeline.deploy()` always returns a `DeploymentResult` and never raises.

```python
from aeros.evolution.types import DeploymentResult, DeploymentStatus

result: DeploymentResult = await pipeline.deploy(...)

# Check outcome
if result.final_status == DeploymentStatus.COMPLETED:
    print("All stages passed")
elif result.final_status == DeploymentStatus.FAILED:
    # Find the failing stage
    for sr in result.stage_results:
        if sr.status.name == "FAILED":
            print(f"Failed at: {sr.stage} — {sr.details}")
```

## Pause, Resume, and Cancel

The pipeline supports human-in-the-loop controls between stages.

```python
# Start deployment in background
import asyncio

async def controlled_deploy(pipeline, ecm_id):
    deploy_task = asyncio.create_task(
        pipeline.deploy(ecm_id=ecm_id, new_version="2.0.0", old_version="1.0.0")
    )

    # Pause for human review
    deployment_id = ...  # captured from pipeline internals
    await pipeline.pause(deployment_id)

    # Resume after approval
    await pipeline.resume(deployment_id)

    # Or cancel
    await pipeline.cancel(deployment_id)

    result = await deploy_task
    return result
```

## Custom Stages

Extend `PipelineStage` to implement project-specific gates.

```python
from aeros.evolution.gated import PipelineStage
from aeros.evolution.types import (
    DeploymentContext,
    DeploymentStageResult,
    FailureMode,
    StageStatus,
)

class SecurityScanStage(PipelineStage):
    name: str = "security_scan"
    on_failure: FailureMode = FailureMode.BLOCK

    def __init__(self, scanner) -> None:
        self._scanner = scanner

    async def execute(self, ctx: DeploymentContext) -> DeploymentStageResult:
        passed = await self._scanner.scan(ctx.new_contract)
        return DeploymentStageResult(
            stage=self.name,
            status=StageStatus.PASSED if passed else StageStatus.FAILED,
            details="scan passed" if passed else "vulnerabilities found",
        )
```

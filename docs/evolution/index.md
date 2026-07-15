# Evolution Engine

The AEROS Evolution Engine is a runtime upgrade and lifecycle management layer for Embodied Capability Modules (ECMs). It coordinates safe version promotion through a multi-stage gated pipeline, behavioral shadow testing, automated rollback, and a tamper-evident version registry — without requiring agent downtime.

## Subsystems

| Subsystem | Purpose |
|-----------|---------|
| **Version Registry** | Persistent SQLite store for ECM version metadata and lifecycle status |
| **ECM Publisher** | Orchestrates validate, diff, impact-check, and register steps for new versions |
| **Diff Engine** | Computes structural (contract) and behavioral diffs between ECM versions |
| **Gated Pipeline** | Six-stage deployment pipeline with BLOCK/WARN failure modes |
| **Shadow Mode** | Runs old and new versions in parallel to detect behavioral regressions |
| **Rollback Orchestrator** | Reverts active version with audit trail and condition-based auto-trigger |

## Architecture

```mermaid
graph TB
    Developer -->|ecm_package_path| ECMPublisher
    ECMPublisher -->|validate + diff| DiffEngine
    ECMPublisher -->|register + publish| VersionRegistry

    VersionRegistry --> GatedPipeline
    GatedPipeline --> Stage1ContractCheck
    GatedPipeline --> Stage2PolicyCheck
    GatedPipeline --> Stage3ShadowMode
    GatedPipeline --> Stage4CanaryDeploy
    GatedPipeline --> Stage5FullActivation
    GatedPipeline --> Stage6OldVersionRetention

    Stage3ShadowMode --> ShadowRunner
    ShadowRunner --> DiffEngine

    GatedPipeline -->|failure or manual| RollbackOrchestrator
    RollbackOrchestrator --> VersionRegistry
    RollbackOrchestrator --> AuditLog
```

## Quick Start

```python
import asyncio
from pathlib import Path
from aeros.evolution.registry import VersionRegistry
from aeros.evolution.publisher import ECMPublisher
from aeros.evolution.diff import DiffEngine

async def main() -> None:
    async with VersionRegistry("ecm_versions.db") as registry:
        publisher = ECMPublisher(
            registry=registry,
            diff_engine=DiffEngine(),
            audit_logger=None,
        )
        result = await publisher.publish(
            ecm_id="robot-arm",
            version="2.0.0",
            ecm_package_path=Path("ecm_packages/robot-arm-2.0.0"),
            changelog="Added release skill",
            author="engineering-team",
            tags=("stable", "production"),
        )
        if result.success:
            print(f"Published {result.ecm_id} v{result.version}")
            if result.contract_diff:
                print(f"Change type: {result.contract_diff.change_type.value}")

asyncio.run(main())
```

## Data Flow

1. Developer calls `ECMPublisher.publish()` with a path to an ECM package directory.
2. Publisher validates the package, computes a SHA-256 checksum, and calls `DiffEngine.contract_diff()` against the previous version.
3. The new `VersionMetadata` is registered as `DRAFT` then transitioned to `PUBLISHED`.
4. `GatedPipeline.deploy()` runs six sequential stages; a `BLOCK` failure halts further progress.
5. `Stage3ShadowMode` invokes `ShadowSession` to run both versions in parallel and detect behavioral regressions.
6. On success, the new version is fully activated. On failure, `RollbackOrchestrator.rollback()` reverts to the previous version.

## Documents in Reading Order

Read in this order to understand the full ECM upgrade lifecycle:

1. [Version Registry](registry.md) -- API and CLI commands for managing ECM version records; start here to understand how versions are stored and queried
2. [Gated Pipeline](pipeline.md) -- six-stage deployment pipeline with BLOCK/WARN failure modes; covers how a DRAFT version advances to full activation
3. [Shadow Mode](shadow.md) -- behavioral regression detection by running old and new versions in parallel; covers the pipeline's shadow stage in depth
4. [Rollback](rollback.md) -- manual and automated rollback with condition-based triggers and audit trail

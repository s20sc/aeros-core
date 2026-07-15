"""End-to-end integration tests for the AEROS evolution engine.

Each scenario exercises a complete vertical slice: publish, diff, pipeline,
shadow mode, and rollback — using real SQLite databases and in-memory objects.
"""

from __future__ import annotations

import pathlib
from typing import Any
from unittest.mock import MagicMock

import pytest

from aeros.evolution.diff import DiffEngine
from aeros.evolution.gated import (
    GatedPipeline,
    PipelineStage,
    Stage4CanaryDeploy,
    Stage6OldVersionRetention,
)
from aeros.evolution.publisher import ECMPublisher
from aeros.evolution.registry import VersionRegistry
from aeros.evolution.rollback import RollbackOrchestrator
from aeros.evolution.shadow import ShadowRunner, ShadowSession
from aeros.evolution.types import (
    ChangeType,
    DeploymentContext,
    DeploymentStageResult,
    DeploymentStatus,
    FailureMode,
    PipelineConfig,
    RollbackTrigger,
    ShadowRunResult,
    StageStatus,
    VersionStatus,
)
from aeros.governance.contracts.model import (
    BehavioralAssumption,
    ECMContract,
    FunctionalSignature,
    PermissionBoundary,
    ResourceRequirement,
    VersionCompatibility,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_ecm_package(tmp_path: pathlib.Path, ecm_id: str, version: str) -> pathlib.Path:
    """Create a minimal on-disk ECM package directory for publisher tests."""
    pkg = tmp_path / f"{ecm_id}-{version}"
    pkg.mkdir(parents=True, exist_ok=True)
    contract = pkg / "ecm-contract.yaml"
    contract.write_text(f"name: {ecm_id}\nversion: {version}\n")
    return pkg


def _make_contract(
    name: str,
    version: str,
    skills: tuple[str, ...] = ("grasp", "move"),
) -> ECMContract:
    """Build an ECMContract with a minimal skill set for diff testing."""
    return ECMContract(
        name=name,
        version=version,
        functional=FunctionalSignature(
            skills=skills,
            inputs={"target": "str"},
            outputs={"success": "bool"},
        ),
        behavioral=BehavioralAssumption(
            preconditions=("arm_ready",),
            postconditions=("object_grasped",),
        ),
        resources=ResourceRequirement(cpu="low", memory_mb=256),
        permissions=PermissionBoundary(allowed_ops=("read",)),
        compatibility=VersionCompatibility(compatible_range=">=1.0.0"),
    )


class AlwaysPassStage(PipelineStage):
    """Pipeline stage mock that always returns PASSED."""

    name: str = "always_pass"
    on_failure: FailureMode = FailureMode.BLOCK

    async def execute(self, ctx: DeploymentContext) -> DeploymentStageResult:
        """Unconditionally return PASSED to simulate a successful stage."""
        return DeploymentStageResult(stage=self.name, status=StageStatus.PASSED)


class AlwaysFailStage(PipelineStage):
    """Pipeline stage mock that always returns FAILED with BLOCK mode."""

    name: str = "always_fail"
    on_failure: FailureMode = FailureMode.BLOCK

    async def execute(self, ctx: DeploymentContext) -> DeploymentStageResult:
        """Unconditionally return FAILED to exercise pipeline halting logic."""
        return DeploymentStageResult(
            stage=self.name,
            status=StageStatus.FAILED,
            details="injected failure",
        )


async def _old_skill(**_kwargs: Any) -> dict[str, Any]:
    """Stable old-version skill that returns consistent outputs."""
    return {"status": "ok", "value": 42}


async def _new_skill_clean(**_kwargs: Any) -> dict[str, Any]:
    """New-version skill with identical outputs — no regression."""
    return {"status": "ok", "value": 42}


async def _new_skill_regressed(**_kwargs: Any) -> dict[str, Any]:
    """New-version skill that returns a changed value — triggers regression."""
    return {"status": "ok", "value": 99}


# ---------------------------------------------------------------------------
# Scenario 1: First publish records correct registry entry
# ---------------------------------------------------------------------------


@pytest.mark.integration
async def test_scenario_1_first_publish_registry_record(tmp_path: pathlib.Path) -> None:
    """First publish of an ECM stores a PUBLISHED record in the registry.

    Verifies that ECMPublisher.publish() creates the version entry and
    transitions its status from DRAFT to PUBLISHED in a real SQLite database.
    """
    db_path = tmp_path / "registry.db"
    pkg = _make_ecm_package(tmp_path, "robot-arm", "1.0.0")

    async with VersionRegistry(db_path) as reg:
        publisher = ECMPublisher(registry=reg, diff_engine=None, audit_logger=None)
        result = await publisher.publish(
            ecm_id="robot-arm",
            version="1.0.0",
            ecm_package_path=pkg,
            changelog="Initial release",
            author="eng-team",
            tags=("stable",),
        )

    assert result.success is True
    assert result.ecm_id == "robot-arm"
    assert result.version == "1.0.0"

    # Verify persisted record
    async with VersionRegistry(db_path) as reg2:
        stored = await reg2.get("robot-arm", "1.0.0")

    assert stored is not None
    assert stored.status == VersionStatus.PUBLISHED
    assert stored.author == "eng-team"
    assert stored.changelog == "Initial release"
    assert "stable" in stored.tags


# ---------------------------------------------------------------------------
# Scenario 2: Publish v2 auto-computes a MINOR ContractDiff
# ---------------------------------------------------------------------------


@pytest.mark.integration
async def test_scenario_2_publish_v2_contract_diff_minor(tmp_path: pathlib.Path) -> None:
    """Publishing a v2 with an added skill produces a MINOR ContractDiff.

    DiffEngine.contract_diff detects an added skill as a MINOR change.
    The ContractDiff is attached to the v2 registry record.

    Package layout uses the sibling-directory convention so the publisher's
    ContractParser can locate both old and new contracts:
      base/1.0.0/ecm-contract.yaml  ← old contract
      base/2.0.0/ecm-contract.yaml  ← new contract (published)
      base/2.0.0/../1.0.0/ecm-contract.yaml = base/1.0.0/ecm-contract.yaml ✓
    """
    db_path = tmp_path / "registry.db"
    base = tmp_path / "pkgs"

    # v1 package at base/1.0.0/ with minimal contract (grasp + move skills)
    pkg_v1 = base / "1.0.0"
    pkg_v1.mkdir(parents=True, exist_ok=True)
    (pkg_v1 / "ecm-contract.yaml").write_text(
        "name: robot-arm\nversion: '1.0.0'\nfunctional:\n  skills:\n    - grasp\n    - move\n"
    )
    (pkg_v1 / "manifest.json").write_text("{}")

    # v2 package at base/2.0.0/ with release skill added
    pkg_v2 = base / "2.0.0"
    pkg_v2.mkdir(parents=True, exist_ok=True)
    (pkg_v2 / "ecm-contract.yaml").write_text(
        "name: robot-arm\nversion: '2.0.0'\n"
        "functional:\n  skills:\n    - grasp\n    - move\n    - release\n"
    )
    (pkg_v2 / "manifest.json").write_text("{}")

    diff_engine = DiffEngine()

    async with VersionRegistry(db_path) as reg:
        publisher = ECMPublisher(
            registry=reg,
            diff_engine=diff_engine,
            audit_logger=None,
        )
        await publisher.publish(
            ecm_id="robot-arm",
            version="1.0.0",
            ecm_package_path=pkg_v1,
            changelog="v1",
            author="eng",
        )
        result = await publisher.publish(
            ecm_id="robot-arm",
            version="2.0.0",
            ecm_package_path=pkg_v2,
            changelog="Added release skill",
            author="eng",
        )

    assert result.success is True
    assert result.contract_diff is not None
    assert result.contract_diff.change_type == ChangeType.MINOR
    assert "release" in result.contract_diff.additions


# ---------------------------------------------------------------------------
# Scenario 3: Gated pipeline all stages pass
# ---------------------------------------------------------------------------


@pytest.mark.integration
async def test_scenario_3_gated_pipeline_all_pass() -> None:
    """A gated pipeline with all AlwaysPassStage mocks completes successfully.

    Exercises the full pipeline orchestration loop: stage sequencing,
    audit emission, and final COMPLETED status.
    """
    audit = MagicMock()
    audit.log = MagicMock()

    stages = [AlwaysPassStage(), AlwaysPassStage(), AlwaysPassStage()]
    pipeline = GatedPipeline(stages=stages, audit_logger=audit)

    result = await pipeline.deploy(
        ecm_id="arm-ecm",
        new_version="2.0.0",
        old_version="1.0.0",
    )

    assert result.final_status == DeploymentStatus.COMPLETED
    assert len(result.stage_results) == 3
    assert all(s.status == StageStatus.PASSED for s in result.stage_results)
    assert audit.log.call_count == 3


# ---------------------------------------------------------------------------
# Scenario 4: Gated pipeline stage failure causes BLOCKED/FAILED result
# ---------------------------------------------------------------------------


@pytest.mark.integration
async def test_scenario_4_gated_pipeline_stage_fails_blocked() -> None:
    """A BLOCK-mode stage failure halts the pipeline and returns FAILED status.

    Remaining stages after the failing stage must not be executed.
    """
    stages = [AlwaysPassStage(), AlwaysFailStage(), AlwaysPassStage()]
    pipeline = GatedPipeline(stages=stages)

    result = await pipeline.deploy(
        ecm_id="arm-ecm",
        new_version="2.0.0",
        old_version="1.0.0",
    )

    assert result.final_status == DeploymentStatus.FAILED
    # Only two stages executed: pass then fail; third must not run
    assert len(result.stage_results) == 2
    assert result.stage_results[1].status == StageStatus.FAILED


# ---------------------------------------------------------------------------
# Scenario 5: Shadow mode detects behavioral regression
# ---------------------------------------------------------------------------


@pytest.mark.integration
async def test_scenario_5_shadow_mode_detects_regression() -> None:
    """ShadowSession reports a regression when the new skill returns different values.

    The old skill returns value=42; the new returns value=99. All 5 runs
    diverge, producing a regression_rate of 1.0 (above the 0.1 threshold),
    so passed must be False.
    """
    diff_engine = DiffEngine()
    runner = ShadowRunner(diff_engine=diff_engine)
    session = ShadowSession(
        runner=runner,
        diff_engine=diff_engine,
        n_runs=5,
        regression_threshold=0.1,
    )

    session_result = await session.execute(
        old_skill_fn=_old_skill,
        new_skill_fn=_new_skill_regressed,
        skill_name="grasp",
        args_sequence=({"item": "cup"},),
    )

    assert session_result.passed is False
    assert session_result.behavioral_diff.regression_count > 0
    assert session_result.behavioral_diff.regression_rate > 0.0


# ---------------------------------------------------------------------------
# Scenario 6: Manual rollback reactivates old version
# ---------------------------------------------------------------------------


@pytest.mark.integration
async def test_scenario_6_manual_rollback_reactivates_old_version(
    tmp_path: pathlib.Path,
) -> None:
    """Manual rollback from v2 back to v1 results in v1 being PUBLISHED again.

    After rollback, the registry must show v1 as PUBLISHED and v2 as DEPRECATED.
    """
    db_path = tmp_path / "rollback_test.db"
    pkg_v1 = _make_ecm_package(tmp_path, "gripper", "1.0.0")
    pkg_v2 = _make_ecm_package(tmp_path, "gripper", "2.0.0")

    async with VersionRegistry(db_path) as reg:
        publisher = ECMPublisher(registry=reg, diff_engine=None, audit_logger=None)
        await publisher.publish(
            ecm_id="gripper",
            version="1.0.0",
            ecm_package_path=pkg_v1,
            changelog="v1",
            author="eng",
        )
        # Deprecate v1 so rollback can find it as a previous version
        await reg.update_status("gripper", "1.0.0", VersionStatus.DEPRECATED)

        await publisher.publish(
            ecm_id="gripper",
            version="2.0.0",
            ecm_package_path=pkg_v2,
            changelog="v2",
            author="eng",
        )

        orchestrator = RollbackOrchestrator(registry=reg, audit_logger=None)
        rb_result = await orchestrator.rollback(
            ecm_id="gripper",
            target_version="1.0.0",
            reason="manual rollback test",
            trigger=RollbackTrigger.MANUAL,
        )

        assert rb_result.success is True
        assert rb_result.from_version == "2.0.0"
        assert rb_result.to_version == "1.0.0"

        v1 = await reg.get("gripper", "1.0.0")
        v2 = await reg.get("gripper", "2.0.0")

    assert v1 is not None
    assert v1.status == VersionStatus.PUBLISHED
    assert v2 is not None
    assert v2.status == VersionStatus.DEPRECATED


# ---------------------------------------------------------------------------
# Scenario 7: DiffEngine contract_diff + behavioral_diff combined
# ---------------------------------------------------------------------------


@pytest.mark.integration
async def test_scenario_7_diff_engine_combined_validation() -> None:
    """DiffEngine computes both contract_diff and behavioral_diff correctly.

    Validates that a skill addition causes a MINOR contract change and that
    clean shadow runs produce a CLEAN behavioral diff with passed=True.
    """
    engine = DiffEngine()

    old_contract = _make_contract("nav-ecm", "1.0.0", skills=("move",))
    new_contract = _make_contract("nav-ecm", "2.0.0", skills=("move", "scan"))

    c_diff = engine.contract_diff(old_contract, new_contract)
    assert c_diff.change_type == ChangeType.MINOR
    assert "scan" in c_diff.additions

    # Behavioral diff with clean shadow results
    shadow_results = tuple(
        ShadowRunResult(
            run_id=str(i),
            skill="move",
            old_output={"done": True},
            new_output={"done": True},
        )
        for i in range(5)
    )
    b_diff = engine.behavioral_diff(shadow_results)
    assert b_diff.regression_count == 0
    assert b_diff.regression_rate == 0.0

    # Verify combined: MINOR contract change + clean behavior = safe upgrade
    assert c_diff.change_type != ChangeType.MAJOR
    assert b_diff.regression_rate < 0.1


# ---------------------------------------------------------------------------
# Scenario 8: Full chain — publish -> pipeline -> rollback -> audit
# ---------------------------------------------------------------------------


@pytest.mark.integration
async def test_scenario_8_full_chain_publish_pipeline_rollback_audit(
    tmp_path: pathlib.Path,
) -> None:
    """Full evolution chain: publish v1+v2, run pipeline, rollback, verify audit.

    This is the broadest integration scenario. It confirms that all three
    major subsystems (publisher, pipeline, rollback) interoperate correctly
    with a shared VersionRegistry instance.
    """
    db_path = tmp_path / "full_chain.db"
    pkg_v1 = _make_ecm_package(tmp_path, "manipulator", "1.0.0")
    pkg_v2 = _make_ecm_package(tmp_path, "manipulator", "2.0.0")

    audit_events: list[Any] = []

    class _ListAuditLogger:
        """Audit logger that captures events to a list, compatible with publisher and rollback."""

        def log(self, event: Any = None, **kwargs: Any) -> None:
            """Receive audit events from ECMPublisher (positional) or GatedPipeline (keyword)."""
            audit_events.append(event if event is not None else kwargs)

        def __call__(self, event: Any) -> None:
            """Receive positional audit events from RollbackOrchestrator."""
            audit_events.append(event)

    audit_logger = _ListAuditLogger()

    async with VersionRegistry(db_path) as reg:
        # Step 1: Publish v1
        publisher = ECMPublisher(registry=reg, diff_engine=None, audit_logger=audit_logger)
        r1 = await publisher.publish(
            ecm_id="manipulator",
            version="1.0.0",
            ecm_package_path=pkg_v1,
            changelog="initial",
            author="team",
        )
        assert r1.success is True

        # Step 2: Deprecate v1 to simulate v2 being the active version
        await reg.update_status("manipulator", "1.0.0", VersionStatus.DEPRECATED)

        # Step 3: Publish v2
        r2 = await publisher.publish(
            ecm_id="manipulator",
            version="2.0.0",
            ecm_package_path=pkg_v2,
            changelog="improvements",
            author="team",
        )
        assert r2.success is True

        # Step 4: Run a minimal pipeline (pass stages only)
        config = PipelineConfig(skip_shadow=True, skip_canary=True)
        stages = [
            AlwaysPassStage(),
            Stage4CanaryDeploy(config=config),
            Stage6OldVersionRetention(config=config),
        ]
        pipeline = GatedPipeline(stages=stages)
        deploy_result = await pipeline.deploy(
            ecm_id="manipulator",
            new_version="2.0.0",
            old_version="1.0.0",
        )
        assert deploy_result.final_status == DeploymentStatus.COMPLETED

        # Step 5: Roll back from v2 to v1
        orchestrator = RollbackOrchestrator(registry=reg, audit_logger=audit_logger)
        rb = await orchestrator.rollback(
            ecm_id="manipulator",
            target_version="1.0.0",
            reason="scenario 8 integration test",
            trigger=RollbackTrigger.MANUAL,
        )
        assert rb.success is True

        # Step 6: Verify audit trail has rollback record
        history = await orchestrator.get_rollback_history("manipulator")

    assert len(history) == 1
    assert history[0].from_version == "2.0.0"
    assert history[0].to_version == "1.0.0"
    assert history[0].trigger == RollbackTrigger.MANUAL

    # Publisher emits audit for each publish; rollback also emits one
    # At minimum 3 audit events: publish v1, publish v2, rollback
    assert len(audit_events) >= 3

"""Tests for GatedPipeline and PipelineStage orchestration."""

from __future__ import annotations

import asyncio
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest

from aeros.evolution.gated import (
    GatedPipeline,
    PipelineStage,
    Stage2PolicyCheck,
    Stage3ShadowMode,
    Stage4CanaryDeploy,
    Stage5FullActivation,
    Stage6OldVersionRetention,
)
from aeros.evolution.types import (
    DeploymentContext,
    DeploymentStageResult,
    DeploymentStatus,
    FailureMode,
    PipelineConfig,
    PolicyImpact,
    StageStatus,
)

# ---------------------------------------------------------------------------
# Helpers: mock stages
# ---------------------------------------------------------------------------


class AlwaysPassStage(PipelineStage):
    """Pipeline stage that always returns PASSED."""

    name: str = "always_pass"
    on_failure: FailureMode = FailureMode.BLOCK

    async def execute(self, ctx: DeploymentContext) -> DeploymentStageResult:
        return DeploymentStageResult(stage=self.name, status=StageStatus.PASSED)


class AlwaysFailStage(PipelineStage):
    """Pipeline stage that always returns FAILED with BLOCK mode."""

    name: str = "always_fail"
    on_failure: FailureMode = FailureMode.BLOCK

    async def execute(self, ctx: DeploymentContext) -> DeploymentStageResult:
        return DeploymentStageResult(stage=self.name, status=StageStatus.FAILED)


class WarnFailStage(PipelineStage):
    """Pipeline stage that always returns FAILED with WARN mode."""

    name: str = "warn_fail"
    on_failure: FailureMode = FailureMode.WARN

    async def execute(self, ctx: DeploymentContext) -> DeploymentStageResult:
        return DeploymentStageResult(stage=self.name, status=StageStatus.FAILED)


def make_ctx(ecm_id: str = "ecm-1", old: str = "1.0.0", new: str = "2.0.0") -> DeploymentContext:
    """Build a minimal DeploymentContext for testing."""
    return DeploymentContext(
        deployment_id="test-deploy",
        ecm_id=ecm_id,
        old_version=old,
        new_version=new,
    )


def make_pipeline(
    stages: list[PipelineStage] | None = None,
    audit: Any = None,
) -> GatedPipeline:
    """Build a GatedPipeline with optional stages and audit logger."""
    return GatedPipeline(stages=stages, audit_logger=audit)


# ---------------------------------------------------------------------------
# Core orchestration tests
# ---------------------------------------------------------------------------


@pytest.mark.unit
async def test_all_stages_pass_returns_completed() -> None:
    """When all stages pass, pipeline final status is COMPLETED."""
    stages = [AlwaysPassStage(), AlwaysPassStage()]
    pipeline = make_pipeline(stages)
    result = await pipeline.deploy("ecm-1", "2.0.0", ctx=make_ctx())
    assert result.final_status == DeploymentStatus.COMPLETED


@pytest.mark.unit
async def test_empty_stages_returns_completed() -> None:
    """With no stages, pipeline completes immediately with COMPLETED."""
    pipeline = make_pipeline(stages=[])
    result = await pipeline.deploy("ecm-1", "2.0.0", ctx=make_ctx())
    assert result.final_status == DeploymentStatus.COMPLETED
    assert result.stage_results == ()


@pytest.mark.unit
async def test_block_failure_stops_pipeline() -> None:
    """A BLOCK failure stage stops execution and returns FAILED."""
    recorder: list[str] = []

    class TrackingPassStage(PipelineStage):
        name: str = "after_fail"
        on_failure: FailureMode = FailureMode.BLOCK

        async def execute(self, ctx: DeploymentContext) -> DeploymentStageResult:
            recorder.append("executed")
            return DeploymentStageResult(stage=self.name, status=StageStatus.PASSED)

    stages = [AlwaysFailStage(), TrackingPassStage()]
    pipeline = make_pipeline(stages)
    result = await pipeline.deploy("ecm-1", "2.0.0", ctx=make_ctx())

    assert result.final_status == DeploymentStatus.FAILED
    # Stage after the failing one must NOT have executed
    assert recorder == []
    assert len(result.stage_results) == 1
    assert result.stage_results[0].status == StageStatus.FAILED


@pytest.mark.unit
async def test_warn_failure_continues_pipeline() -> None:
    """A WARN failure stage allows subsequent stages to run."""
    stages = [WarnFailStage(), AlwaysPassStage()]
    pipeline = make_pipeline(stages)
    result = await pipeline.deploy("ecm-1", "2.0.0", ctx=make_ctx())

    assert result.final_status == DeploymentStatus.COMPLETED
    assert len(result.stage_results) == 2
    assert result.stage_results[0].status == StageStatus.FAILED
    assert result.stage_results[1].status == StageStatus.PASSED


@pytest.mark.unit
async def test_stage_results_recorded_in_order() -> None:
    """Stage results are appended in execution order."""

    class NamedStage(PipelineStage):
        def __init__(self, n: str) -> None:
            self.name = n
            self.on_failure = FailureMode.BLOCK

        async def execute(self, ctx: DeploymentContext) -> DeploymentStageResult:
            return DeploymentStageResult(stage=self.name, status=StageStatus.PASSED)

    stages = [NamedStage("a"), NamedStage("b"), NamedStage("c")]
    pipeline = make_pipeline(stages)
    result = await pipeline.deploy("ecm-1", "2.0.0", ctx=make_ctx())

    names = [r.stage for r in result.stage_results]
    assert names == ["a", "b", "c"]


@pytest.mark.unit
async def test_deployment_result_is_frozen() -> None:
    """DeploymentResult is a frozen dataclass and cannot be mutated."""
    pipeline = make_pipeline(stages=[AlwaysPassStage()])
    result = await pipeline.deploy("ecm-1", "2.0.0", ctx=make_ctx())
    with pytest.raises((AttributeError, TypeError)):
        result.final_status = DeploymentStatus.FAILED  # type: ignore[misc]


@pytest.mark.unit
async def test_audit_logger_called_per_stage() -> None:
    """Audit logger receives a log call for each completed stage."""
    audit = MagicMock()
    stages = [AlwaysPassStage(), AlwaysPassStage()]
    pipeline = make_pipeline(stages, audit=audit)
    await pipeline.deploy("ecm-1", "2.0.0", ctx=make_ctx())

    assert audit.log.call_count == 2


@pytest.mark.unit
async def test_audit_logger_called_on_block_failure() -> None:
    """Audit logger is called for the failing stage before pipeline stops."""
    audit = MagicMock()
    stages = [AlwaysFailStage()]
    pipeline = make_pipeline(stages, audit=audit)
    await pipeline.deploy("ecm-1", "2.0.0", ctx=make_ctx())

    assert audit.log.call_count == 1


@pytest.mark.unit
async def test_cancel_stops_pipeline_before_next_stage() -> None:
    """Cancelling a deployment prevents further stages from running."""
    pipeline_ref: list[GatedPipeline] = []
    deploy_id_ref: list[str] = []

    class CancellingStage(PipelineStage):
        name: str = "cancelling"
        on_failure: FailureMode = FailureMode.BLOCK

        async def execute(self, ctx: DeploymentContext) -> DeploymentStageResult:
            # Cancel the running deployment from within the stage
            dep_id = deploy_id_ref[0]
            await pipeline_ref[0].cancel(dep_id)
            return DeploymentStageResult(stage=self.name, status=StageStatus.PASSED)

    class ShouldNotRun(PipelineStage):
        name: str = "should_not_run"
        on_failure: FailureMode = FailureMode.BLOCK

        async def execute(self, ctx: DeploymentContext) -> DeploymentStageResult:
            pytest.fail("This stage should not have run after cancel")
            return DeploymentStageResult(stage=self.name, status=StageStatus.PASSED)

    pipeline = GatedPipeline(stages=[CancellingStage(), ShouldNotRun()])
    pipeline_ref.append(pipeline)

    # Intercept deploy_id by patching uuid
    import uuid as _uuid

    original_uuid4 = _uuid.uuid4
    fixed_id = "fixed-cancel-id"

    class FakeUUID:
        def __str__(self) -> str:
            return fixed_id

    _uuid.uuid4 = lambda: FakeUUID()  # type: ignore[assignment]
    deploy_id_ref.append(fixed_id)

    try:
        result = await pipeline.deploy("ecm-1", "2.0.0", ctx=make_ctx())
    finally:
        _uuid.uuid4 = original_uuid4

    assert result.final_status == DeploymentStatus.CANCELLED


@pytest.mark.unit
async def test_pause_and_resume_pipeline() -> None:
    """Pausing then resuming a deployment allows it to complete."""
    pipeline_ref: list[GatedPipeline] = []
    deploy_id_ref: list[str] = []
    resumed = asyncio.Event()

    class PausingStage(PipelineStage):
        name: str = "pausing"
        on_failure: FailureMode = FailureMode.BLOCK

        async def execute(self, ctx: DeploymentContext) -> DeploymentStageResult:
            dep_id = deploy_id_ref[0]
            await pipeline_ref[0].pause(dep_id)

            # Schedule resume after a tiny delay so we can observe the pause
            async def do_resume() -> None:
                await asyncio.sleep(0.05)
                await pipeline_ref[0].resume(dep_id)
                resumed.set()

            asyncio.create_task(do_resume())
            return DeploymentStageResult(stage=self.name, status=StageStatus.PASSED)

    pipeline = GatedPipeline(stages=[PausingStage(), AlwaysPassStage()])
    pipeline_ref.append(pipeline)

    import uuid as _uuid

    original_uuid4 = _uuid.uuid4
    fixed_id = "fixed-pause-id"

    class FakeUUID2:
        def __str__(self) -> str:
            return fixed_id

    _uuid.uuid4 = lambda: FakeUUID2()  # type: ignore[assignment]
    deploy_id_ref.append(fixed_id)

    try:
        result = await pipeline.deploy("ecm-1", "2.0.0", ctx=make_ctx())
    finally:
        _uuid.uuid4 = original_uuid4

    assert result.final_status == DeploymentStatus.COMPLETED
    assert resumed.is_set()


# ---------------------------------------------------------------------------
# Built-in stage tests
# ---------------------------------------------------------------------------


async def _noop_skill(**_kwargs: Any) -> dict[str, Any]:
    """No-op async skill function for testing."""
    return {}


@pytest.mark.unit
async def test_stage3_shadow_skip_config() -> None:
    """Stage3ShadowMode returns SKIPPED when config.skip_shadow is True."""
    config = PipelineConfig(skip_shadow=True)
    stage = Stage3ShadowMode(
        shadow_session=MagicMock(),
        old_skill_fn=_noop_skill,
        new_skill_fn=_noop_skill,
        config=config,
    )
    result = await stage.execute(make_ctx())
    assert result.status == StageStatus.SKIPPED
    assert "skipped" in result.details


@pytest.mark.unit
async def test_stage3_shadow_calls_session_when_not_skipped() -> None:
    """Stage3ShadowMode calls shadow_session.execute with correct args."""
    from aeros.evolution.types import (
        BehavioralDiffReport,
        BehavioralDiffStatus,
        ShadowSessionResult,
    )

    mock_session = MagicMock()
    diff_report = BehavioralDiffReport(
        total_runs=5,
        regression_count=0,
        regression_rate=0.0,
        status=BehavioralDiffStatus.CLEAN,
    )
    session_result = ShadowSessionResult(
        ecm_id="ecm-1",
        old_version="1.0.0",
        new_version="2.0.0",
        n_runs=5,
        behavioral_diff=diff_report,
        passed=True,
        summary="all good",
    )
    mock_session.execute = AsyncMock(return_value=session_result)

    config = PipelineConfig(skip_shadow=False)
    stage = Stage3ShadowMode(
        shadow_session=mock_session,
        old_skill_fn=_noop_skill,
        new_skill_fn=_noop_skill,
        skill_name="my_skill",
        config=config,
    )

    ctx = make_ctx()
    result = await stage.execute(ctx)
    assert result.status == StageStatus.PASSED
    # Verify called with positional args: old_fn, new_fn, skill_name, args_sequence
    mock_session.execute.assert_called_once_with(_noop_skill, _noop_skill, "my_skill", ())


@pytest.mark.unit
async def test_stage4_canary_skipped_when_configured() -> None:
    """Stage4CanaryDeploy returns SKIPPED when skip_canary=True."""
    config = PipelineConfig(skip_canary=True)
    stage = Stage4CanaryDeploy(config=config)
    result = await stage.execute(make_ctx())
    assert result.status == StageStatus.SKIPPED


@pytest.mark.unit
async def test_stage4_canary_records_details() -> None:
    """Stage4CanaryDeploy records canary percentage in details."""
    config = PipelineConfig(skip_canary=False, canary_percentage=0.1)
    stage = Stage4CanaryDeploy(config=config)
    result = await stage.execute(make_ctx())
    assert result.status == StageStatus.PASSED
    assert "10.0%" in result.details


@pytest.mark.unit
async def test_stage5_full_activation_calls_registry() -> None:
    """Stage5FullActivation calls registry.update_status with PUBLISHED."""
    from aeros.evolution.types import VersionStatus

    mock_registry = MagicMock()
    mock_registry.update_status = AsyncMock(return_value=None)

    stage = Stage5FullActivation(registry=mock_registry)
    result = await stage.execute(make_ctx(new="2.0.0"))

    assert result.status == StageStatus.PASSED
    mock_registry.update_status.assert_called_once_with("ecm-1", "2.0.0", VersionStatus.PUBLISHED)


@pytest.mark.unit
async def test_stage6_old_version_retention_passes() -> None:
    """Stage6OldVersionRetention always passes and records retention period."""
    config = PipelineConfig(old_version_retention_days=14)
    stage = Stage6OldVersionRetention(config=config)
    result = await stage.execute(make_ctx(old="1.0.0"))
    assert result.status == StageStatus.PASSED
    assert "14" in result.details
    assert "1.0.0" in result.details


@pytest.mark.unit
async def test_stage2_policy_check_blocks_forbidden_permissions() -> None:
    """Stage2PolicyCheck fails when new permissions are in the blocked set."""
    blocked = {"write:filesystem", "network:external"}
    stage = Stage2PolicyCheck(blocked_permissions=blocked)

    # Build a context where new_contract has a policy_impact with blocked perms
    mock_contract = MagicMock()
    mock_contract.policy_impact = PolicyImpact(new_permissions_required=("write:filesystem",))

    ctx = DeploymentContext(
        deployment_id="d1",
        ecm_id="ecm-1",
        old_version="1.0.0",
        new_version="2.0.0",
        new_contract=mock_contract,
    )
    result = await stage.execute(ctx)
    assert result.status == StageStatus.FAILED
    assert "write:filesystem" in result.details


@pytest.mark.unit
async def test_stage2_policy_check_passes_with_allowed_permissions() -> None:
    """Stage2PolicyCheck passes when new permissions are not blocked."""
    blocked: set[str] = {"write:filesystem"}
    stage = Stage2PolicyCheck(blocked_permissions=blocked)

    mock_contract = MagicMock()
    mock_contract.policy_impact = PolicyImpact(new_permissions_required=("read:sensors",))

    ctx = DeploymentContext(
        deployment_id="d1",
        ecm_id="ecm-1",
        old_version="1.0.0",
        new_version="2.0.0",
        new_contract=mock_contract,
    )
    result = await stage.execute(ctx)
    assert result.status == StageStatus.PASSED


@pytest.mark.unit
async def test_deploy_result_contains_ecm_and_versions() -> None:
    """DeploymentResult echoes back the ecm_id, old and new versions."""
    pipeline = make_pipeline(stages=[AlwaysPassStage()])
    result = await pipeline.deploy("my-ecm", "3.0.0", old_version="2.0.0")
    assert result.ecm_id == "my-ecm"
    assert result.new_version == "3.0.0"
    assert result.old_version == "2.0.0"

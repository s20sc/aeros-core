"""Regression tests pinning previously-fixed defects.

Covers six regressions:
1. Stage3ShadowMode API compatibility with ShadowSession
2. ECMPublisher passes ECMContract objects to DiffEngine
3. Publish deprecates old version, enabling rollback
4. ShadowRunner parallel execution
5. Unified audit interface
6. RollbackMonitor trigger type accuracy
"""

from __future__ import annotations

import asyncio
import pathlib
import time
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest

from aeros.evolution.diff import DiffEngine
from aeros.evolution.gated import Stage3ShadowMode
from aeros.evolution.publisher import ECMPublisher
from aeros.evolution.registry import VersionRegistry
from aeros.evolution.rollback import (
    BehavioralRegressionCondition,
    PerformanceDegradationCondition,
    PolicyViolationCondition,
    RollbackMonitor,
    RollbackOrchestrator,
)
from aeros.evolution.shadow import ShadowRunner, ShadowSession
from aeros.evolution.types import (
    BehavioralDiffReport,
    BehavioralDiffStatus,
    DeploymentContext,
    DeploymentMetrics,
    PipelineConfig,
    RollbackTrigger,
    ShadowSessionResult,
    StageStatus,
    VersionStatus,
)
from aeros.governance.contracts.model import ECMContract

# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------

_MINIMAL_CONTRACT = """\
name: ecm-test
version: '1.0.0'
"""


async def good_skill(**_kwargs: Any) -> dict[str, Any]:
    """Always returns a well-formed result."""
    return {"status": "ok", "value": 42}


async def different_skill(**_kwargs: Any) -> dict[str, Any]:
    """Returns a different value — triggers behavioral regression."""
    return {"status": "ok", "value": 99}


def make_package_dir(
    base: pathlib.Path,
    contract_content: str = _MINIMAL_CONTRACT,
) -> pathlib.Path:
    """Create a minimal valid ECM package directory."""
    base.mkdir(parents=True, exist_ok=True)
    (base / "ecm-contract.yaml").write_text(contract_content)
    (base / "manifest.json").write_text('{"name": "test"}\n')
    return base


def make_metrics(
    success_rate: float = 1.0,
    policy_violation_count: int = 0,
) -> DeploymentMetrics:
    """Build DeploymentMetrics with defaults."""
    return DeploymentMetrics(
        ecm_id="ecm-001",
        version="2.0.0",
        success_rate=success_rate,
        policy_violation_count=policy_violation_count,
    )


async def setup_two_published(reg: VersionRegistry, ecm_id: str = "ecm-001") -> None:
    """Register v1 (deprecated) and v2 (published) — precondition for rollback tests."""
    from aeros.evolution.types import VersionMetadata

    await reg.register(
        VersionMetadata(ecm_id=ecm_id, version="1.0.0", status=VersionStatus.DRAFT, author="tester")
    )
    await reg.register(
        VersionMetadata(ecm_id=ecm_id, version="2.0.0", status=VersionStatus.DRAFT, author="tester")
    )
    await reg.update_status(ecm_id, "1.0.0", VersionStatus.PUBLISHED)
    await reg.update_status(ecm_id, "1.0.0", VersionStatus.DEPRECATED)
    await reg.update_status(ecm_id, "2.0.0", VersionStatus.PUBLISHED)


# ---------------------------------------------------------------------------
# Regression 1: Stage3ShadowMode API compatibility with ShadowSession
# ---------------------------------------------------------------------------


@pytest.mark.unit
async def test_stage3_uses_real_shadow_session_api() -> None:
    """Stage3ShadowMode calls ShadowSession.execute with correct positional args.

    Regression for: shadow session error: ShadowSession.execute() got an
    unexpected keyword argument 'ecm_id'
    """
    diff_engine = DiffEngine()
    runner = ShadowRunner(diff_engine=diff_engine, shadow_timeout_seconds=0.1)
    session = ShadowSession(runner=runner, diff_engine=diff_engine, n_runs=2)

    config = PipelineConfig(skip_shadow=False, shadow_mode_runs=2)
    stage = Stage3ShadowMode(
        shadow_session=session,
        old_skill_fn=good_skill,
        new_skill_fn=good_skill,
        skill_name="test_skill",
        config=config,
    )

    ctx = DeploymentContext(
        deployment_id="d1",
        ecm_id="ecm-1",
        old_version="1.0.0",
        new_version="2.0.0",
        skill_samples=({"x": 1}, {"x": 2}),
    )

    # Must not raise "unexpected keyword argument 'ecm_id'"
    result = await stage.execute(ctx)
    assert result.status in (StageStatus.PASSED, StageStatus.FAILED)
    assert "shadow session error" not in result.details


@pytest.mark.unit
async def test_stage3_skill_functions_called_with_sample_args() -> None:
    """Stage3 forwards ctx.skill_samples as args_sequence to ShadowSession."""
    received: list[dict[str, Any]] = []

    async def capturing_skill(**kwargs: Any) -> dict[str, Any]:
        received.append(dict(kwargs))
        return {"status": "ok"}

    mock_session = MagicMock()
    mock_result = ShadowSessionResult(
        ecm_id="ecm-1",
        old_version="old",
        new_version="new",
        n_runs=1,
        behavioral_diff=BehavioralDiffReport(
            total_runs=1,
            regression_count=0,
            regression_rate=0.0,
            status=BehavioralDiffStatus.CLEAN,
        ),
        passed=True,
        summary="ok",
    )
    mock_session.execute = AsyncMock(return_value=mock_result)

    stage = Stage3ShadowMode(
        shadow_session=mock_session,
        old_skill_fn=capturing_skill,
        new_skill_fn=capturing_skill,
        skill_name="cap_skill",
    )

    ctx = DeploymentContext(
        deployment_id="d1",
        ecm_id="ecm-1",
        old_version="1.0.0",
        new_version="2.0.0",
        skill_samples=({"a": 10},),
    )

    await stage.execute(ctx)

    # Verify execute was called with (old_fn, new_fn, skill_name, samples_tuple)
    call_args = mock_session.execute.call_args
    assert call_args[0][2] == "cap_skill"  # skill_name positional
    assert call_args[0][3] == ({"a": 10},)  # args_sequence positional


# ---------------------------------------------------------------------------
# Regression 2: ECMPublisher passes ECMContract objects to DiffEngine
# ---------------------------------------------------------------------------


@pytest.mark.unit
async def test_publisher_passes_ecmcontract_objects_to_diff_engine(
    tmp_path: pathlib.Path,
) -> None:
    """DiffEngine.contract_diff must receive ECMContract instances, not strings.

    Regression for: DiffEngine.contract_diff failed because it received
    version strings instead of ECMContract objects.
    """
    captured_args: list[tuple[Any, Any]] = []

    def capturing_contract_diff(old: Any, new: Any) -> Any:
        captured_args.append((old, new))
        from aeros.evolution.types import ChangeType, ContractDiff

        return ContractDiff(
            ecm_id="ecm-001",
            old_version="1.0.0",
            new_version="2.0.0",
            change_type=ChangeType.NONE,
        )

    mock_engine = MagicMock()
    mock_engine.contract_diff.side_effect = capturing_contract_diff

    reg = VersionRegistry()
    await reg.initialize()
    pub = ECMPublisher(registry=reg, diff_engine=mock_engine, audit_logger=None)

    # Create sibling-layout packages so old contract can be found.
    base = tmp_path / "pkgs"
    pkg1 = make_package_dir(base / "1.0.0")
    pkg2 = make_package_dir(base / "2.0.0")
    # Place old contract at the path the publisher expects.
    old_contract_sib = pkg2.parent / "1.0.0"
    old_contract_sib.mkdir(parents=True, exist_ok=True)
    (old_contract_sib / "ecm-contract.yaml").write_text(_MINIMAL_CONTRACT)

    await pub.publish("ecm-001", "1.0.0", pkg1, "initial", "alice")
    await pub.publish("ecm-001", "2.0.0", pkg2, "update", "alice")

    await reg.aclose()

    # contract_diff should have been called once (for the second publish)
    assert mock_engine.contract_diff.call_count == 1
    old_arg, new_arg = captured_args[0]
    # Both args must be ECMContract instances, not strings
    assert isinstance(old_arg, ECMContract), f"Expected ECMContract, got {type(old_arg)}"
    assert isinstance(new_arg, ECMContract), f"Expected ECMContract, got {type(new_arg)}"


# ---------------------------------------------------------------------------
# Regression 3: Publish deprecates old version, enabling rollback
# ---------------------------------------------------------------------------


@pytest.mark.unit
async def test_publish_second_version_deprecates_first(tmp_path: pathlib.Path) -> None:
    """Publishing v2 must mark v1 as DEPRECATED so rollback has a target.

    Regression for: after publishing 1.0.0 and 2.0.0, both remained
    'published' and rollback returned 'No previous version to roll back to'.
    """
    reg = VersionRegistry()
    await reg.initialize()
    pub = ECMPublisher(registry=reg, diff_engine=None, audit_logger=None)

    pkg1 = make_package_dir(tmp_path / "v1")
    pkg2 = make_package_dir(tmp_path / "v2")

    await pub.publish("ecm-001", "1.0.0", pkg1, "initial", "alice")
    await pub.publish("ecm-001", "2.0.0", pkg2, "update", "alice")

    v1 = await reg.get("ecm-001", "1.0.0")
    v2 = await reg.get("ecm-001", "2.0.0")

    assert v2 is not None and v2.status == VersionStatus.PUBLISHED
    assert v1 is not None and v1.status == VersionStatus.DEPRECATED

    await reg.aclose()


@pytest.mark.unit
async def test_rollback_succeeds_after_two_publishes(tmp_path: pathlib.Path) -> None:
    """Rollback without explicit target works after two sequential publishes.

    Regression for: rollback('ecm') returned 'No previous version to roll back to'
    because both versions stayed in PUBLISHED state.
    """
    reg = VersionRegistry()
    await reg.initialize()
    pub = ECMPublisher(registry=reg, diff_engine=None, audit_logger=None)
    orch = RollbackOrchestrator(reg)

    pkg1 = make_package_dir(tmp_path / "v1")
    pkg2 = make_package_dir(tmp_path / "v2")

    await pub.publish("ecm-001", "1.0.0", pkg1, "initial", "alice")
    await pub.publish("ecm-001", "2.0.0", pkg2, "update", "alice")

    result = await orch.rollback("ecm-001")

    assert result.success is True, f"Rollback failed: {result.error}"
    assert result.from_version == "2.0.0"
    assert result.to_version == "1.0.0"

    await reg.aclose()


# ---------------------------------------------------------------------------
# Regression 4: ShadowRunner parallel execution
# ---------------------------------------------------------------------------


@pytest.mark.unit
async def test_shadow_runner_executes_old_and_new_concurrently() -> None:
    """Old and new skills must run concurrently, not serially.

    Regression for: two 200ms coroutines taking ~403ms (serial) instead of
    ~200ms (parallel).
    """
    delay = 0.08  # 80ms each

    async def slow_old(**_kwargs: Any) -> dict[str, Any]:
        await asyncio.sleep(delay)
        return {"status": "ok"}

    async def slow_new(**_kwargs: Any) -> dict[str, Any]:
        await asyncio.sleep(delay)
        return {"status": "ok"}

    diff_engine = DiffEngine()
    runner = ShadowRunner(diff_engine=diff_engine, shadow_timeout_seconds=1.0)

    t_start = time.monotonic()
    result = await runner.run_once(slow_old, slow_new, "skill", {})
    elapsed = time.monotonic() - t_start

    # Serial would take ~160ms; parallel should be ~80ms.
    # Allow generous tolerance (1.5x delay) to avoid flakiness.
    assert elapsed < delay * 1.5, (
        f"Parallel execution took {elapsed:.3f}s, expected < {delay * 1.5:.3f}s "
        "(suggests serial execution)"
    )
    assert result.old_output == {"status": "ok"}
    assert result.new_output == {"status": "ok"}


@pytest.mark.unit
async def test_shadow_runner_old_exception_propagates_when_new_also_running() -> None:
    """Old skill exceptions still propagate when both tasks run concurrently."""

    async def failing_old(**_kwargs: Any) -> dict[str, Any]:
        await asyncio.sleep(0.01)
        raise RuntimeError("old skill failed")

    async def slow_new(**_kwargs: Any) -> dict[str, Any]:
        await asyncio.sleep(0.05)
        return {"status": "ok"}

    diff_engine = DiffEngine()
    runner = ShadowRunner(diff_engine=diff_engine, shadow_timeout_seconds=1.0)

    with pytest.raises(RuntimeError, match="old skill failed"):
        await runner.run_once(failing_old, slow_new, "skill", {})


# ---------------------------------------------------------------------------
# Regression 5: Unified audit interface
# ---------------------------------------------------------------------------


@pytest.mark.unit
async def test_rollback_audit_supports_log_method() -> None:
    """RollbackOrchestrator calls audit_logger.log() if available.

    Regression for: rollback calling audit_logger as a plain function,
    missing any object with a .log() method.
    """

    class LogCapture:
        def __init__(self) -> None:
            self.records: list[Any] = []

        def log(self, record: Any) -> None:
            self.records.append(record)

    log_capture = LogCapture()

    async with VersionRegistry() as reg:
        await setup_two_published(reg)
        orch = RollbackOrchestrator(reg, audit_logger=log_capture)
        result = await orch.rollback("ecm-001")

    assert result.success is True
    assert len(log_capture.records) == 1


@pytest.mark.unit
async def test_rollback_audit_supports_callable() -> None:
    """RollbackOrchestrator falls back to calling audit_logger as a function."""
    captured: list[Any] = []

    async with VersionRegistry() as reg:
        await setup_two_published(reg)
        orch = RollbackOrchestrator(reg, audit_logger=captured.append)
        result = await orch.rollback("ecm-001")

    assert result.success is True
    assert len(captured) == 1


# ---------------------------------------------------------------------------
# Regression 6: RollbackMonitor trigger type accuracy
# ---------------------------------------------------------------------------


@pytest.mark.unit
async def test_monitor_uses_performance_trigger_for_performance_condition() -> None:
    """PerformanceDegradationCondition rollback records AUTO_PERFORMANCE trigger."""
    async with VersionRegistry() as reg:
        await setup_two_published(reg)
        orch = RollbackOrchestrator(reg)
        cond = PerformanceDegradationCondition(success_rate_threshold=0.05)
        monitor = RollbackMonitor(orch, (cond,), check_interval_seconds=0.01)

        bad_metrics = make_metrics(success_rate=0.80)
        await monitor.start("ecm-001", "2.0.0", lambda: bad_metrics)
        await asyncio.sleep(0.05)
        await monitor.stop()

        history = await orch.get_rollback_history("ecm-001")
        assert len(history) == 1
        assert history[0].trigger == RollbackTrigger.AUTO_PERFORMANCE


@pytest.mark.unit
async def test_monitor_uses_policy_trigger_for_policy_condition() -> None:
    """PolicyViolationCondition rollback records AUTO_POLICY trigger (not AUTO_PERFORMANCE).

    Regression for: all conditions produced AUTO_PERFORMANCE regardless of type.
    """
    async with VersionRegistry() as reg:
        await setup_two_published(reg)
        orch = RollbackOrchestrator(reg)
        cond = PolicyViolationCondition(max_violations=0)
        monitor = RollbackMonitor(orch, (cond,), check_interval_seconds=0.01)

        bad_metrics = make_metrics(policy_violation_count=1)
        await monitor.start("ecm-001", "2.0.0", lambda: bad_metrics)
        await asyncio.sleep(0.05)
        await monitor.stop()

        history = await orch.get_rollback_history("ecm-001")
        assert len(history) == 1
        assert history[0].trigger == RollbackTrigger.AUTO_POLICY


@pytest.mark.unit
async def test_monitor_uses_regression_trigger_for_regression_condition() -> None:
    """BehavioralRegressionCondition rollback records AUTO_REGRESSION trigger.

    Regression for: all conditions produced AUTO_PERFORMANCE regardless of type.
    """
    async with VersionRegistry() as reg:
        await setup_two_published(reg)
        orch = RollbackOrchestrator(reg)
        cond = BehavioralRegressionCondition(regression_rate_threshold=0.1)
        monitor = RollbackMonitor(orch, (cond,), check_interval_seconds=0.01)

        bad_metrics = make_metrics(success_rate=0.80)
        await monitor.start("ecm-001", "2.0.0", lambda: bad_metrics)
        await asyncio.sleep(0.05)
        await monitor.stop()

        history = await orch.get_rollback_history("ecm-001")
        assert len(history) == 1
        assert history[0].trigger == RollbackTrigger.AUTO_REGRESSION

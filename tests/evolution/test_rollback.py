"""Tests for RollbackOrchestrator, RollbackCondition subclasses, and RollbackMonitor."""

from __future__ import annotations

import asyncio
from typing import Any

import pytest

from aeros.evolution.registry import VersionRegistry
from aeros.evolution.rollback import (
    BehavioralRegressionCondition,
    PerformanceDegradationCondition,
    PolicyViolationCondition,
    RollbackMonitor,
    RollbackOrchestrator,
)
from aeros.evolution.types import (
    DeploymentMetrics,
    RollbackRecord,
    RollbackTrigger,
    VersionMetadata,
    VersionStatus,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def make_meta(
    ecm_id: str = "ecm-001",
    version: str = "1.0.0",
    status: VersionStatus = VersionStatus.DRAFT,
    published_at: str = "",
) -> VersionMetadata:
    """Build a minimal VersionMetadata for tests."""
    return VersionMetadata(
        ecm_id=ecm_id,
        version=version,
        status=status,
        published_at=published_at,
        author="tester",
    )


async def setup_two_versions(reg: VersionRegistry, ecm_id: str = "ecm-001") -> None:
    """Register v1 (deprecated) and v2 (published) for rollback tests."""
    await reg.register(make_meta(ecm_id=ecm_id, version="1.0.0", published_at="2024-01-01"))
    await reg.register(make_meta(ecm_id=ecm_id, version="2.0.0", published_at="2024-06-01"))
    await reg.update_status(ecm_id, "1.0.0", VersionStatus.PUBLISHED)
    await reg.update_status(ecm_id, "1.0.0", VersionStatus.DEPRECATED)
    await reg.update_status(ecm_id, "2.0.0", VersionStatus.PUBLISHED)


def make_metrics(
    ecm_id: str = "ecm-001",
    version: str = "2.0.0",
    success_rate: float = 1.0,
    policy_violation_count: int = 0,
) -> DeploymentMetrics:
    """Build DeploymentMetrics with sensible defaults."""
    return DeploymentMetrics(
        ecm_id=ecm_id,
        version=version,
        success_rate=success_rate,
        policy_violation_count=policy_violation_count,
    )


# ---------------------------------------------------------------------------
# RollbackOrchestrator — manual rollback
# ---------------------------------------------------------------------------


@pytest.mark.unit
async def test_rollback_success_deprecates_current_and_republishes_target() -> None:
    """Rollback marks the current version as DEPRECATED and re-publishes the target."""
    async with VersionRegistry() as reg:
        await setup_two_versions(reg)
        orch = RollbackOrchestrator(reg)
        result = await orch.rollback("ecm-001")

        assert result.success is True
        assert result.from_version == "2.0.0"
        assert result.to_version == "1.0.0"

        v2 = await reg.get("ecm-001", "2.0.0")
        v1 = await reg.get("ecm-001", "1.0.0")
        assert v2 is not None and v2.status == VersionStatus.DEPRECATED
        assert v1 is not None and v1.status == VersionStatus.PUBLISHED


@pytest.mark.unit
async def test_rollback_no_previous_version_returns_failure() -> None:
    """Rollback returns success=False when there is no previous version to restore."""
    async with VersionRegistry() as reg:
        await reg.register(make_meta(version="1.0.0"))
        await reg.update_status("ecm-001", "1.0.0", VersionStatus.PUBLISHED)

        orch = RollbackOrchestrator(reg)
        result = await orch.rollback("ecm-001")

        assert result.success is False
        assert result.error is not None
        assert "No previous version" in result.error


@pytest.mark.unit
async def test_rollback_no_published_version_returns_failure() -> None:
    """Rollback returns success=False when no version is currently published."""
    async with VersionRegistry() as reg:
        await reg.register(make_meta(version="1.0.0"))

        orch = RollbackOrchestrator(reg)
        result = await orch.rollback("ecm-001")

        assert result.success is False
        assert result.error == "No published version found"


@pytest.mark.unit
async def test_rollback_to_specific_version() -> None:
    """Rollback with an explicit target_version rolls back to that version."""
    async with VersionRegistry() as reg:
        await setup_two_versions(reg)
        orch = RollbackOrchestrator(reg)
        result = await orch.rollback("ecm-001", target_version="1.0.0")

        assert result.success is True
        assert result.to_version == "1.0.0"


@pytest.mark.unit
async def test_rollback_to_nonexistent_version_returns_failure() -> None:
    """Rollback to a non-existent target_version returns success=False."""
    async with VersionRegistry() as reg:
        await reg.register(make_meta(version="1.0.0"))
        await reg.update_status("ecm-001", "1.0.0", VersionStatus.PUBLISHED)

        orch = RollbackOrchestrator(reg)
        result = await orch.rollback("ecm-001", target_version="9.9.9")

        assert result.success is False
        assert result.error is not None
        assert "9.9.9" in result.error


@pytest.mark.unit
async def test_rollback_audit_logged() -> None:
    """Rollback emits an audit event via emit_audit on success.

    The callable path in emit_audit passes a formatted string
    ``"{event_type}: {action}"`` to the logger.
    """
    logged: list[Any] = []

    async with VersionRegistry() as reg:
        await setup_two_versions(reg)
        orch = RollbackOrchestrator(reg, audit_logger=logged.append)
        result = await orch.rollback("ecm-001", reason="test rollback")

    assert result.success is True
    assert len(logged) == 1
    # emit_audit callable path produces a formatted string
    entry: str = logged[0]
    assert isinstance(entry, str)
    assert "rollback" in entry


@pytest.mark.unit
async def test_rollback_result_contains_duration() -> None:
    """Successful rollback result has a non-negative duration."""
    async with VersionRegistry() as reg:
        await setup_two_versions(reg)
        orch = RollbackOrchestrator(reg)
        result = await orch.rollback("ecm-001")

    assert result.success is True
    assert result.duration >= 0.0


# ---------------------------------------------------------------------------
# RollbackOrchestrator — history
# ---------------------------------------------------------------------------


@pytest.mark.unit
async def test_rollback_history_returns_records() -> None:
    """get_rollback_history returns one RollbackRecord after one rollback."""
    async with VersionRegistry() as reg:
        await setup_two_versions(reg)
        orch = RollbackOrchestrator(reg)
        await orch.rollback("ecm-001", reason="history test")

        history = await orch.get_rollback_history("ecm-001")

    assert len(history) == 1
    assert history[0].reason == "history test"


@pytest.mark.unit
async def test_rollback_history_is_filtered_by_ecm_id() -> None:
    """get_rollback_history only returns records for the requested ecm_id."""
    async with VersionRegistry() as reg:
        # Set up ecm-001 with two versions for rollback
        await setup_two_versions(reg, ecm_id="ecm-001")
        orch = RollbackOrchestrator(reg)
        await orch.rollback("ecm-001")

        history_001 = await orch.get_rollback_history("ecm-001")
        history_999 = await orch.get_rollback_history("ecm-999")

    assert len(history_001) == 1
    assert history_999 == []


# ---------------------------------------------------------------------------
# RollbackRecord is frozen
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_rollback_record_is_frozen() -> None:
    """RollbackRecord is a frozen dataclass — mutation raises an error."""
    record = RollbackRecord(
        id="abc",
        ecm_id="ecm-001",
        from_version="2.0.0",
        to_version="1.0.0",
    )
    with pytest.raises((AttributeError, TypeError)):
        record.reason = "mutated"  # type: ignore[misc]


# ---------------------------------------------------------------------------
# PerformanceDegradationCondition
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_performance_degradation_below_threshold_triggers() -> None:
    """Condition fires when success_rate is below the acceptable level."""
    cond = PerformanceDegradationCondition(success_rate_threshold=0.05)
    # 90% success rate → 10% error rate, above 5% threshold → trigger
    metrics = make_metrics(success_rate=0.90)
    assert cond.evaluate(metrics) is True


@pytest.mark.unit
def test_performance_degradation_above_threshold_does_not_trigger() -> None:
    """Condition does not fire when success_rate is within acceptable bounds."""
    cond = PerformanceDegradationCondition(success_rate_threshold=0.05)
    # 98% success rate → 2% error rate, below 5% threshold → no trigger
    metrics = make_metrics(success_rate=0.98)
    assert cond.evaluate(metrics) is False


@pytest.mark.unit
def test_performance_degradation_at_boundary_does_not_trigger() -> None:
    """Condition does not fire when success_rate exactly meets the threshold."""
    cond = PerformanceDegradationCondition(success_rate_threshold=0.05)
    # Exactly 95% → 5% error = threshold, not strictly below
    metrics = make_metrics(success_rate=0.95)
    assert cond.evaluate(metrics) is False


# ---------------------------------------------------------------------------
# PolicyViolationCondition
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_policy_violation_above_max_triggers() -> None:
    """Condition fires when violation count exceeds the maximum."""
    cond = PolicyViolationCondition(max_violations=0)
    metrics = make_metrics(policy_violation_count=1)
    assert cond.evaluate(metrics) is True


@pytest.mark.unit
def test_policy_violation_at_max_does_not_trigger() -> None:
    """Condition does not fire when violation count equals the maximum."""
    cond = PolicyViolationCondition(max_violations=2)
    metrics = make_metrics(policy_violation_count=2)
    assert cond.evaluate(metrics) is False


@pytest.mark.unit
def test_policy_violation_zero_with_nonzero_max_does_not_trigger() -> None:
    """Condition does not fire when there are no violations."""
    cond = PolicyViolationCondition(max_violations=5)
    metrics = make_metrics(policy_violation_count=0)
    assert cond.evaluate(metrics) is False


# ---------------------------------------------------------------------------
# BehavioralRegressionCondition
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_behavioral_regression_low_success_rate_triggers() -> None:
    """Condition fires when success_rate indicates high regression."""
    cond = BehavioralRegressionCondition(regression_rate_threshold=0.1)
    # 85% success rate → 15% regression, above 10% threshold → trigger
    metrics = make_metrics(success_rate=0.85)
    assert cond.evaluate(metrics) is True


@pytest.mark.unit
def test_behavioral_regression_high_success_rate_does_not_trigger() -> None:
    """Condition does not fire when success_rate is healthy."""
    cond = BehavioralRegressionCondition(regression_rate_threshold=0.1)
    metrics = make_metrics(success_rate=0.95)
    assert cond.evaluate(metrics) is False


# ---------------------------------------------------------------------------
# RollbackMonitor
# ---------------------------------------------------------------------------


@pytest.mark.unit
async def test_monitor_triggers_rollback_when_condition_met() -> None:
    """Monitor issues a rollback when a condition fires."""
    async with VersionRegistry() as reg:
        await setup_two_versions(reg)
        orch = RollbackOrchestrator(reg)
        cond = PerformanceDegradationCondition(success_rate_threshold=0.05)
        monitor = RollbackMonitor(orch, (cond,), check_interval_seconds=0.01)

        bad_metrics = make_metrics(success_rate=0.80)

        await monitor.start("ecm-001", "2.0.0", lambda: bad_metrics)
        # Allow the loop to run and roll back
        await asyncio.sleep(0.05)
        await monitor.stop()

        history = await orch.get_rollback_history("ecm-001")
        assert len(history) == 1
        assert history[0].trigger == RollbackTrigger.AUTO_PERFORMANCE


@pytest.mark.unit
async def test_monitor_stops_cleanly() -> None:
    """Monitor can be stopped without hanging."""
    async with VersionRegistry() as reg:
        await setup_two_versions(reg)
        orch = RollbackOrchestrator(reg)
        monitor = RollbackMonitor(orch, (), check_interval_seconds=10.0)

        good_metrics = make_metrics(success_rate=1.0)
        await monitor.start("ecm-001", "2.0.0", lambda: good_metrics)
        # Stop immediately — should not hang
        await asyncio.wait_for(monitor.stop(), timeout=1.0)

        assert monitor._running is False  # noqa: SLF001


@pytest.mark.unit
async def test_monitor_does_nothing_when_metrics_are_fine() -> None:
    """Monitor does not roll back when all conditions pass."""
    async with VersionRegistry() as reg:
        await setup_two_versions(reg)
        orch = RollbackOrchestrator(reg)
        cond = PerformanceDegradationCondition(success_rate_threshold=0.05)
        monitor = RollbackMonitor(orch, (cond,), check_interval_seconds=0.01)

        good_metrics = make_metrics(success_rate=1.0)
        await monitor.start("ecm-001", "2.0.0", lambda: good_metrics)
        # Let it run a few ticks
        await asyncio.sleep(0.05)
        await monitor.stop()

        history = await orch.get_rollback_history("ecm-001")
        assert history == []

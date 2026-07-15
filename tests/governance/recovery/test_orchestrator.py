"""Integration tests for RecoveryOrchestrator."""

from __future__ import annotations

from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest

from aeros.governance.recovery.orchestrator import (
    DegradeStrategy,
    FallbackStrategy,
    RecoveryConfig,
    RecoveryOrchestrator,
    RetryStrategy,
    SafeStopStrategy,
)
from aeros.governance.types import FailureEvent, RecoveryLevel

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def make_failure(attempt: int = 1) -> FailureEvent:
    """Build a minimal FailureEvent for testing."""
    return FailureEvent(
        skill_name="test_skill",
        ecm_id="ecm-001",
        error="test error",
        attempt=attempt,
    )


class AlwaysSucceedStrategy:
    """Stub strategy that always returns True."""

    async def execute(self, failure: FailureEvent, context: dict[str, Any]) -> bool:
        """Always succeed."""
        return True


class AlwaysFailStrategy:
    """Stub strategy that always returns False."""

    async def execute(self, failure: FailureEvent, context: dict[str, Any]) -> bool:
        """Always fail."""
        return False


# ---------------------------------------------------------------------------
# Default orchestrator
# ---------------------------------------------------------------------------


class TestDefaultOrchestrator:
    """Tests for the default four-level orchestrator configuration."""

    def test_config_count_is_four(self) -> None:
        """Default orchestrator should have exactly 4 recovery levels."""
        orch = RecoveryOrchestrator()
        assert orch.config_count == 4

    @pytest.mark.asyncio
    async def test_l1_retry_succeeds_stops_escalation(self) -> None:
        """When L1 (retry) succeeds, orchestrator should not escalate further."""
        # attempt=1 <= max_retries=3, so RetryStrategy returns True
        orch = RecoveryOrchestrator(
            configs=[
                RecoveryConfig(
                    level=RecoveryLevel.LOCAL_RETRY,
                    strategy=RetryStrategy(max_retries=3, base_delay=0.0),
                ),
                RecoveryConfig(
                    level=RecoveryLevel.PEER_RECOVERY,
                    strategy=FallbackStrategy(fallback_skill="backup"),
                ),
            ]
        )
        result = await orch.handle_failure(make_failure(attempt=1))
        assert result.success is True
        assert result.level_reached == RecoveryLevel.LOCAL_RETRY
        # Only one action taken (L1), L2 not attempted
        assert len(result.actions_taken) == 1
        assert result.actions_taken[0].level == RecoveryLevel.LOCAL_RETRY

    @pytest.mark.asyncio
    async def test_l1_fails_escalates_to_l2(self) -> None:
        """When L1 fails, orchestrator should escalate to L2."""
        orch = RecoveryOrchestrator(
            configs=[
                RecoveryConfig(
                    level=RecoveryLevel.LOCAL_RETRY,
                    strategy=RetryStrategy(max_retries=3, base_delay=0.0),
                ),
                RecoveryConfig(
                    level=RecoveryLevel.PEER_RECOVERY,
                    strategy=FallbackStrategy(fallback_skill="backup"),
                ),
            ]
        )
        # attempt=4 exceeds max_retries=3, so L1 fails → L2 should run
        result = await orch.handle_failure(make_failure(attempt=4))
        assert result.success is True
        assert result.level_reached == RecoveryLevel.PEER_RECOVERY
        assert len(result.actions_taken) == 2
        assert result.actions_taken[0].level == RecoveryLevel.LOCAL_RETRY
        assert result.actions_taken[0].success is False
        assert result.actions_taken[1].level == RecoveryLevel.PEER_RECOVERY
        assert result.actions_taken[1].success is True

    @pytest.mark.asyncio
    async def test_l1_l2_fail_escalates_to_l3(self) -> None:
        """When L1 and L2 both fail, orchestrator should escalate to L3."""
        orch = RecoveryOrchestrator(
            configs=[
                RecoveryConfig(
                    level=RecoveryLevel.LOCAL_RETRY,
                    strategy=RetryStrategy(max_retries=3, base_delay=0.0),
                ),
                RecoveryConfig(
                    level=RecoveryLevel.PEER_RECOVERY,
                    strategy=FallbackStrategy(fallback_skill=""),  # no fallback → fails
                ),
                RecoveryConfig(
                    level=RecoveryLevel.FLEET_ESCALATION,
                    strategy=DegradeStrategy(),
                ),
            ]
        )
        result = await orch.handle_failure(make_failure(attempt=4))
        assert result.success is True
        assert result.level_reached == RecoveryLevel.FLEET_ESCALATION
        assert len(result.actions_taken) == 3

    @pytest.mark.asyncio
    async def test_all_levels_fail_returns_failure(self) -> None:
        """When all strategies return False, result should be success=False."""
        orch = RecoveryOrchestrator(
            configs=[
                RecoveryConfig(
                    level=RecoveryLevel.LOCAL_RETRY,
                    strategy=RetryStrategy(max_retries=0, base_delay=0.0),  # always fails
                ),
                RecoveryConfig(
                    level=RecoveryLevel.PEER_RECOVERY,
                    strategy=FallbackStrategy(fallback_skill=""),
                ),
            ]
        )
        result = await orch.handle_failure(make_failure(attempt=1))
        # attempt=1 > max_retries=0 → L1 fails; no fallback → L2 fails
        assert result.success is False
        assert result.level_reached == RecoveryLevel.PEER_RECOVERY
        assert len(result.actions_taken) == 2

    @pytest.mark.asyncio
    async def test_safe_stop_at_l4_always_succeeds(self) -> None:
        """Full escalation to L4 (SafeStop) should succeed because stop always works."""
        orch = RecoveryOrchestrator(
            configs=[
                RecoveryConfig(
                    level=RecoveryLevel.LOCAL_RETRY,
                    strategy=RetryStrategy(max_retries=0, base_delay=0.0),
                ),
                RecoveryConfig(
                    level=RecoveryLevel.PEER_RECOVERY,
                    strategy=FallbackStrategy(fallback_skill=""),
                ),
                RecoveryConfig(
                    level=RecoveryLevel.FLEET_ESCALATION,
                    strategy=FallbackStrategy(fallback_skill=""),  # also fails
                ),
                RecoveryConfig(
                    level=RecoveryLevel.HUMAN_ESCALATION,
                    strategy=SafeStopStrategy(),
                ),
            ]
        )
        result = await orch.handle_failure(make_failure(attempt=1))
        assert result.success is True
        assert result.level_reached == RecoveryLevel.HUMAN_ESCALATION
        assert len(result.actions_taken) == 4


# ---------------------------------------------------------------------------
# Monotonic ordering
# ---------------------------------------------------------------------------


class TestMonotonicOrder:
    """Ensure levels are never skipped and always ascend."""

    @pytest.mark.asyncio
    async def test_levels_are_monotonically_ascending(self) -> None:
        """actions_taken levels should appear in strictly ascending order."""
        orch = RecoveryOrchestrator(
            configs=[
                RecoveryConfig(
                    level=RecoveryLevel.LOCAL_RETRY,
                    strategy=RetryStrategy(max_retries=0, base_delay=0.0),
                ),
                RecoveryConfig(
                    level=RecoveryLevel.PEER_RECOVERY,
                    strategy=FallbackStrategy(fallback_skill=""),
                ),
                RecoveryConfig(
                    level=RecoveryLevel.FLEET_ESCALATION,
                    strategy=DegradeStrategy(),
                ),
            ]
        )
        result = await orch.handle_failure(make_failure(attempt=1))
        levels = [a.level.value for a in result.actions_taken]
        assert levels == sorted(levels), f"Levels not monotonically ascending: {levels}"

    @pytest.mark.asyncio
    async def test_custom_configs_reordered_ascending(self) -> None:
        """Configs provided out of order should be sorted before execution."""
        orch = RecoveryOrchestrator(
            configs=[
                RecoveryConfig(
                    level=RecoveryLevel.HUMAN_ESCALATION,
                    strategy=SafeStopStrategy(),
                ),
                RecoveryConfig(
                    level=RecoveryLevel.LOCAL_RETRY,
                    strategy=RetryStrategy(max_retries=3, base_delay=0.0),
                ),
            ]
        )
        # attempt=1, L1 should run first and succeed
        result = await orch.handle_failure(make_failure(attempt=1))
        assert result.level_reached == RecoveryLevel.LOCAL_RETRY


# ---------------------------------------------------------------------------
# actions_taken chain
# ---------------------------------------------------------------------------


class TestActionsTaken:
    """Verify that actions_taken correctly records the full execution chain."""

    @pytest.mark.asyncio
    async def test_actions_taken_records_all_attempts(self) -> None:
        """Each level attempted should appear in actions_taken."""
        orch = RecoveryOrchestrator(
            configs=[
                RecoveryConfig(
                    level=RecoveryLevel.LOCAL_RETRY,
                    strategy=RetryStrategy(max_retries=0, base_delay=0.0),
                ),
                RecoveryConfig(
                    level=RecoveryLevel.PEER_RECOVERY,
                    strategy=FallbackStrategy(fallback_skill="backup"),
                ),
            ]
        )
        result = await orch.handle_failure(make_failure(attempt=1))
        assert len(result.actions_taken) == 2
        assert result.actions_taken[0].strategy == "RetryStrategy"
        assert result.actions_taken[1].strategy == "FallbackStrategy"

    @pytest.mark.asyncio
    async def test_actions_taken_strategy_names(self) -> None:
        """Strategy names in actions_taken should match class names."""
        orch = RecoveryOrchestrator(
            configs=[
                RecoveryConfig(
                    level=RecoveryLevel.LOCAL_RETRY,
                    strategy=RetryStrategy(max_retries=0, base_delay=0.0),
                ),
                RecoveryConfig(
                    level=RecoveryLevel.PEER_RECOVERY,
                    strategy=FallbackStrategy(fallback_skill=""),
                ),
                RecoveryConfig(
                    level=RecoveryLevel.FLEET_ESCALATION,
                    strategy=DegradeStrategy(),
                ),
            ]
        )
        result = await orch.handle_failure(make_failure(attempt=1))
        names = [a.strategy for a in result.actions_taken]
        assert names == ["RetryStrategy", "FallbackStrategy", "DegradeStrategy"]


# ---------------------------------------------------------------------------
# Duration
# ---------------------------------------------------------------------------


class TestDuration:
    """Verify that duration is recorded and is non-negative."""

    @pytest.mark.asyncio
    async def test_duration_is_non_negative(self) -> None:
        """Total duration should be >= 0.0."""
        orch = RecoveryOrchestrator(
            configs=[
                RecoveryConfig(
                    level=RecoveryLevel.LOCAL_RETRY,
                    strategy=RetryStrategy(max_retries=3, base_delay=0.0),
                ),
            ]
        )
        result = await orch.handle_failure(make_failure(attempt=1))
        assert result.duration >= 0.0

    @pytest.mark.asyncio
    async def test_per_action_duration_is_non_negative(self) -> None:
        """Each action's duration should be >= 0.0."""
        orch = RecoveryOrchestrator(
            configs=[
                RecoveryConfig(
                    level=RecoveryLevel.LOCAL_RETRY,
                    strategy=RetryStrategy(max_retries=0, base_delay=0.0),
                ),
                RecoveryConfig(
                    level=RecoveryLevel.PEER_RECOVERY,
                    strategy=DegradeStrategy(),
                ),
            ]
        )
        result = await orch.handle_failure(make_failure(attempt=1))
        for action in result.actions_taken:
            assert action.duration >= 0.0


# ---------------------------------------------------------------------------
# Custom configs
# ---------------------------------------------------------------------------


class TestCustomConfigs:
    """Verify that custom config lists work correctly."""

    @pytest.mark.asyncio
    async def test_single_config_success(self) -> None:
        """Single-level config that succeeds should return success=True."""
        orch = RecoveryOrchestrator(
            configs=[
                RecoveryConfig(
                    level=RecoveryLevel.LOCAL_RETRY,
                    strategy=DegradeStrategy(),
                ),
            ]
        )
        result = await orch.handle_failure(make_failure())
        assert result.success is True
        assert result.config_count == 1 if hasattr(result, "config_count") else True

    def test_config_count_reflects_custom_configs(self) -> None:
        """config_count should match the number of provided configs."""
        orch = RecoveryOrchestrator(
            configs=[
                RecoveryConfig(level=RecoveryLevel.LOCAL_RETRY, strategy=DegradeStrategy()),
                RecoveryConfig(level=RecoveryLevel.PEER_RECOVERY, strategy=DegradeStrategy()),
            ]
        )
        assert orch.config_count == 2


# ---------------------------------------------------------------------------
# AuditLogger integration
# ---------------------------------------------------------------------------


class TestAuditLoggerIntegration:
    """Verify that AuditLogger.log_recovery_action is called for each action."""

    @pytest.mark.asyncio
    async def test_audit_logger_called_for_each_level(self) -> None:
        """Each recovery level should produce an audit log entry."""
        mock_logger = MagicMock()
        mock_logger.log_recovery_action = AsyncMock(return_value=None)

        orch = RecoveryOrchestrator(
            configs=[
                RecoveryConfig(
                    level=RecoveryLevel.LOCAL_RETRY,
                    strategy=RetryStrategy(max_retries=0, base_delay=0.0),
                ),
                RecoveryConfig(
                    level=RecoveryLevel.PEER_RECOVERY,
                    strategy=DegradeStrategy(),
                ),
            ],
            audit_logger=mock_logger,
        )
        await orch.handle_failure(make_failure(attempt=1))

        # Both levels should be logged
        assert mock_logger.log_recovery_action.call_count == 2

    @pytest.mark.asyncio
    async def test_audit_logger_receives_correct_action(self) -> None:
        """Audit logger should receive RecoveryAction with correct level."""
        from aeros.governance.types import RecoveryAction

        captured: list[RecoveryAction] = []

        async def capture_action(action: RecoveryAction) -> None:
            captured.append(action)

        mock_logger = MagicMock()
        mock_logger.log_recovery_action = capture_action

        orch = RecoveryOrchestrator(
            configs=[
                RecoveryConfig(
                    level=RecoveryLevel.LOCAL_RETRY,
                    strategy=DegradeStrategy(),
                ),
            ],
            audit_logger=mock_logger,
        )
        await orch.handle_failure(make_failure())
        assert len(captured) == 1
        assert captured[0].level == RecoveryLevel.LOCAL_RETRY
        assert captured[0].success is True

    @pytest.mark.asyncio
    async def test_no_audit_logger_works_fine(self) -> None:
        """Orchestrator without audit logger should work without errors."""
        orch = RecoveryOrchestrator(
            configs=[
                RecoveryConfig(
                    level=RecoveryLevel.LOCAL_RETRY,
                    strategy=DegradeStrategy(),
                ),
            ]
        )
        result = await orch.handle_failure(make_failure())
        assert result.success is True


# ---------------------------------------------------------------------------
# max_retries enforcement (regression)
# ---------------------------------------------------------------------------


class TestMaxRetries:
    """Verify that RecoveryConfig.max_retries is honoured by the orchestrator."""

    @pytest.mark.asyncio
    async def test_max_retries_zero_means_single_attempt(self) -> None:
        """max_retries=0 should call the strategy exactly once per level."""
        call_count = 0

        class CountingFailStrategy:
            """Strategy that counts calls and always fails."""

            async def execute(self, failure: FailureEvent, context: dict[str, Any]) -> bool:
                nonlocal call_count
                call_count += 1
                return False

        orch = RecoveryOrchestrator(
            configs=[
                RecoveryConfig(
                    level=RecoveryLevel.LOCAL_RETRY,
                    strategy=CountingFailStrategy(),  # type: ignore[arg-type]
                    max_retries=0,
                ),
                RecoveryConfig(
                    level=RecoveryLevel.PEER_RECOVERY,
                    strategy=DegradeStrategy(),
                    max_retries=0,
                ),
            ]
        )
        result = await orch.handle_failure(make_failure())
        # L1 tried once (max_retries=0), failed → escalated to L2
        assert call_count == 1
        assert result.success is True
        assert result.level_reached == RecoveryLevel.PEER_RECOVERY

    @pytest.mark.asyncio
    async def test_max_retries_two_retries_strategy_before_escalation(self) -> None:
        """max_retries=2 should call strategy up to 3 times before escalating."""
        call_count = 0

        class CountingFailStrategy:
            """Strategy that counts calls and always fails."""

            async def execute(self, failure: FailureEvent, context: dict[str, Any]) -> bool:
                nonlocal call_count
                call_count += 1
                return False

        orch = RecoveryOrchestrator(
            configs=[
                RecoveryConfig(
                    level=RecoveryLevel.LOCAL_RETRY,
                    strategy=CountingFailStrategy(),  # type: ignore[arg-type]
                    max_retries=2,  # 1 initial attempt + 2 retries = 3 total
                ),
                RecoveryConfig(
                    level=RecoveryLevel.PEER_RECOVERY,
                    strategy=SafeStopStrategy(),
                    max_retries=0,
                ),
            ]
        )
        result = await orch.handle_failure(make_failure())
        assert call_count == 3, f"Expected 3 strategy calls, got {call_count}"
        assert result.success is True
        assert result.level_reached == RecoveryLevel.PEER_RECOVERY

    @pytest.mark.asyncio
    async def test_max_retries_succeeds_on_second_attempt(self) -> None:
        """Strategy that fails first but succeeds on retry should stop escalation."""
        call_count = 0

        class FailThenSucceedStrategy:
            """Strategy that fails on the first call and succeeds thereafter."""

            async def execute(self, failure: FailureEvent, context: dict[str, Any]) -> bool:
                nonlocal call_count
                call_count += 1
                return call_count > 1  # fail first, succeed from second call onward

        orch = RecoveryOrchestrator(
            configs=[
                RecoveryConfig(
                    level=RecoveryLevel.LOCAL_RETRY,
                    strategy=FailThenSucceedStrategy(),  # type: ignore[arg-type]
                    max_retries=2,
                ),
                RecoveryConfig(
                    level=RecoveryLevel.PEER_RECOVERY,
                    strategy=SafeStopStrategy(),
                    max_retries=0,
                ),
            ]
        )
        result = await orch.handle_failure(make_failure())
        # Should succeed at L1 on the second attempt (one retry used)
        assert call_count == 2
        assert result.success is True
        assert result.level_reached == RecoveryLevel.LOCAL_RETRY

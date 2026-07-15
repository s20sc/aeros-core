"""Unit tests for individual recovery strategies."""

from __future__ import annotations

import pytest

from aeros.governance.recovery.orchestrator import (
    DegradeStrategy,
    FallbackStrategy,
    RetryStrategy,
    SafeStopStrategy,
)
from aeros.governance.types import FailureEvent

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


# ---------------------------------------------------------------------------
# RetryStrategy
# ---------------------------------------------------------------------------


class TestRetryStrategy:
    """Tests for exponential-backoff retry strategy."""

    @pytest.mark.asyncio
    async def test_attempt_within_max_returns_true(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Attempt <= max_retries should succeed (return True)."""

        async def noop_sleep(_: float) -> None:
            pass

        monkeypatch.setattr("asyncio.sleep", noop_sleep)
        strategy = RetryStrategy(max_retries=3, base_delay=1.0)
        ctx: dict = {}
        result = await strategy.execute(make_failure(attempt=1), ctx)
        assert result is True

    @pytest.mark.asyncio
    async def test_attempt_at_max_returns_true(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Attempt == max_retries should still succeed."""

        async def noop_sleep(_: float) -> None:
            pass

        monkeypatch.setattr("asyncio.sleep", noop_sleep)
        strategy = RetryStrategy(max_retries=3, base_delay=1.0)
        ctx: dict = {}
        result = await strategy.execute(make_failure(attempt=3), ctx)
        assert result is True

    @pytest.mark.asyncio
    async def test_attempt_exceeds_max_returns_false(self) -> None:
        """Attempt > max_retries should fail (return False)."""
        strategy = RetryStrategy(max_retries=3, base_delay=0.0)
        ctx: dict = {}
        result = await strategy.execute(make_failure(attempt=4), ctx)
        assert result is False

    @pytest.mark.asyncio
    async def test_no_sleep_at_zero_delay(self) -> None:
        """base_delay=0 should complete without actual sleep."""
        strategy = RetryStrategy(max_retries=5, base_delay=0.0)
        ctx: dict = {}
        result = await strategy.execute(make_failure(attempt=2), ctx)
        assert result is True


# ---------------------------------------------------------------------------
# FallbackStrategy
# ---------------------------------------------------------------------------


class TestFallbackStrategy:
    """Tests for fallback skill switch strategy."""

    @pytest.mark.asyncio
    async def test_with_fallback_skill_sets_context_and_returns_true(self) -> None:
        """Configured fallback_skill should be stored in context."""
        strategy = FallbackStrategy(fallback_skill="backup_skill")
        ctx: dict = {}
        result = await strategy.execute(make_failure(), ctx)
        assert result is True
        assert ctx["fallback_skill"] == "backup_skill"

    @pytest.mark.asyncio
    async def test_without_fallback_skill_returns_false(self) -> None:
        """Empty fallback_skill should return False."""
        strategy = FallbackStrategy(fallback_skill="")
        ctx: dict = {}
        result = await strategy.execute(make_failure(), ctx)
        assert result is False
        assert "fallback_skill" not in ctx


# ---------------------------------------------------------------------------
# DegradeStrategy
# ---------------------------------------------------------------------------


class TestDegradeStrategy:
    """Tests for degraded mode strategy."""

    @pytest.mark.asyncio
    async def test_sets_degraded_flag_and_returns_true(self) -> None:
        """DegradeStrategy should mark context degraded and succeed."""
        strategy = DegradeStrategy()
        ctx: dict = {}
        result = await strategy.execute(make_failure(), ctx)
        assert result is True
        assert ctx["degraded"] is True


# ---------------------------------------------------------------------------
# SafeStopStrategy
# ---------------------------------------------------------------------------


class TestSafeStopStrategy:
    """Tests for safe stop (human escalation) strategy."""

    @pytest.mark.asyncio
    async def test_sets_stopped_flag_and_returns_true(self) -> None:
        """SafeStopStrategy should mark robot as stopped and always succeed."""
        strategy = SafeStopStrategy()
        ctx: dict = {}
        result = await strategy.execute(make_failure(), ctx)
        assert result is True
        assert ctx["stopped"] is True

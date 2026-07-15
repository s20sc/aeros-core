"""Tests for shadow mode execution engine (ShadowRunner and ShadowSession)."""

from __future__ import annotations

import asyncio
from typing import Any
from unittest.mock import MagicMock

import pytest

from aeros.evolution.diff import DiffEngine
from aeros.evolution.shadow import ShadowRunner, ShadowSession
from aeros.evolution.types import ShadowRunResult, ShadowSessionResult

# ---------------------------------------------------------------------------
# Helpers — simple async skill functions used across tests
# ---------------------------------------------------------------------------

GOOD_OUTPUT: dict[str, Any] = {"status": "ok", "value": 42}
DIFFERENT_OUTPUT: dict[str, Any] = {"status": "ok", "value": 99}


async def good_skill(**kwargs: Any) -> dict[str, Any]:
    """Return a well-formed output."""
    return {"status": "ok", "value": 42}


async def bad_skill(**kwargs: Any) -> dict[str, Any]:
    """Always raises — simulates a broken new version."""
    raise RuntimeError("crash")


async def slow_skill(**kwargs: Any) -> dict[str, Any]:
    """Sleeps forever — simulates a timed-out new version."""
    await asyncio.sleep(100)
    return {}


async def different_skill(**kwargs: Any) -> dict[str, Any]:
    """Returns a different value — triggers behavioral regression."""
    return {"status": "ok", "value": 99}


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture()
def diff_engine() -> DiffEngine:
    """Create a fresh DiffEngine."""
    return DiffEngine()


@pytest.fixture()
def runner(diff_engine: DiffEngine) -> ShadowRunner:
    """Create a ShadowRunner with a very short timeout for test speed."""
    return ShadowRunner(diff_engine=diff_engine, shadow_timeout_seconds=0.05)


@pytest.fixture()
def session(runner: ShadowRunner, diff_engine: DiffEngine) -> ShadowSession:
    """Create a ShadowSession with 5 runs and 10% regression threshold."""
    return ShadowSession(runner=runner, diff_engine=diff_engine, n_runs=5)


# ---------------------------------------------------------------------------
# ShadowRunner.run_once tests
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_run_once_both_succeed_captures_outputs(runner: ShadowRunner) -> None:
    """When both old and new succeed, both outputs are captured correctly."""
    result = await runner.run_once(good_skill, good_skill, "test_skill", {})

    assert result.old_output == GOOD_OUTPUT
    assert result.new_output == GOOD_OUTPUT


@pytest.mark.asyncio
async def test_run_once_new_times_out_captures_error(runner: ShadowRunner) -> None:
    """When new version times out, new_output contains timeout error sentinel."""
    result = await runner.run_once(good_skill, slow_skill, "test_skill", {})

    assert result.old_output == GOOD_OUTPUT
    assert result.new_output == {"error": "timeout"}


@pytest.mark.asyncio
async def test_run_once_new_raises_exception_captures_error(runner: ShadowRunner) -> None:
    """When new version raises, new_output contains the exception message."""
    result = await runner.run_once(good_skill, bad_skill, "test_skill", {})

    assert result.old_output == GOOD_OUTPUT
    assert "error" in result.new_output
    assert "crash" in result.new_output["error"]


@pytest.mark.asyncio
async def test_run_once_old_version_is_truth_unaffected_by_new(
    runner: ShadowRunner,
) -> None:
    """Old output must equal what old_skill returns regardless of new_skill failure."""
    result = await runner.run_once(good_skill, bad_skill, "test_skill", {})

    # Old output must be the direct return value of good_skill
    assert result.old_output == GOOD_OUTPUT


@pytest.mark.asyncio
async def test_run_once_new_timeout_does_not_raise(runner: ShadowRunner) -> None:
    """Timeout in new version must not propagate to the caller."""
    # If this raises asyncio.TimeoutError the test fails automatically
    result = await runner.run_once(good_skill, slow_skill, "test_skill", {})
    assert result is not None


@pytest.mark.asyncio
async def test_run_once_returns_valid_shadow_run_result(runner: ShadowRunner) -> None:
    """run_once returns a proper ShadowRunResult with all required fields populated."""
    result = await runner.run_once(good_skill, good_skill, "my_skill", {"x": 1})

    assert isinstance(result, ShadowRunResult)
    assert result.skill == "my_skill"
    assert result.run_id != ""
    assert result.timestamp != ""


@pytest.mark.asyncio
async def test_run_once_args_forwarded_to_both_skills(runner: ShadowRunner) -> None:
    """Args are forwarded to both old and new skill functions."""
    received_old: list[dict[str, Any]] = []
    received_new: list[dict[str, Any]] = []

    async def capturing_old(**kwargs: Any) -> dict[str, Any]:
        received_old.append(dict(kwargs))
        return {"status": "ok"}

    async def capturing_new(**kwargs: Any) -> dict[str, Any]:
        received_new.append(dict(kwargs))
        return {"status": "ok"}

    await runner.run_once(capturing_old, capturing_new, "skill", {"key": "val"})

    assert received_old == [{"key": "val"}]
    assert received_new == [{"key": "val"}]


@pytest.mark.asyncio
async def test_run_once_audit_logger_called(diff_engine: DiffEngine) -> None:
    """If audit_logger is provided it is called once per run_once invocation."""
    audit_mock = MagicMock()
    runner_with_audit = ShadowRunner(
        diff_engine=diff_engine,
        audit_logger=audit_mock,
        shadow_timeout_seconds=0.05,
    )

    result = await runner_with_audit.run_once(good_skill, good_skill, "skill", {})

    audit_mock.assert_called_once_with(result)


# ---------------------------------------------------------------------------
# ShadowSession.execute tests
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_session_executes_n_runs(runner: ShadowRunner, diff_engine: DiffEngine) -> None:
    """Session executes exactly n_runs invocations."""
    call_count = 0

    async def counting_skill(**kwargs: Any) -> dict[str, Any]:
        nonlocal call_count
        call_count += 1
        return {"status": "ok"}

    session = ShadowSession(runner=runner, diff_engine=diff_engine, n_runs=4)
    await session.execute(counting_skill, counting_skill, "skill", ({"a": 1},))

    # old + new each called 4 times = 8 total calls
    assert call_count == 8  # 4 old + 4 new


@pytest.mark.asyncio
async def test_session_aggregates_behavioral_diff(
    runner: ShadowRunner, diff_engine: DiffEngine
) -> None:
    """Session result includes a populated BehavioralDiffReport."""
    session = ShadowSession(runner=runner, diff_engine=diff_engine, n_runs=3)
    result = await session.execute(good_skill, good_skill, "skill", ({"x": 1}, {"x": 2}, {"x": 3}))

    assert result.behavioral_diff is not None
    assert result.behavioral_diff.total_runs == 3


@pytest.mark.asyncio
async def test_session_passes_when_regression_rate_below_threshold(
    runner: ShadowRunner, diff_engine: DiffEngine
) -> None:
    """Session passes when no regressions exist (rate = 0 < threshold = 0.1)."""
    session = ShadowSession(runner=runner, diff_engine=diff_engine, n_runs=5)
    result = await session.execute(good_skill, good_skill, "skill", ({"x": 1},))

    assert result.passed is True


@pytest.mark.asyncio
async def test_session_fails_when_regression_rate_at_or_above_threshold(
    runner: ShadowRunner, diff_engine: DiffEngine
) -> None:
    """Session fails when all runs have regressions (rate = 1.0 >= threshold = 0.1)."""
    session = ShadowSession(runner=runner, diff_engine=diff_engine, n_runs=5)
    result = await session.execute(good_skill, different_skill, "skill", ({"x": 1},))

    # different_skill returns value=99 vs old value=42 → value_change regression
    assert result.passed is False
    assert result.behavioral_diff.regression_rate >= 0.1


@pytest.mark.asyncio
async def test_session_result_is_frozen(
    session: ShadowSession,
) -> None:
    """ShadowSessionResult is a frozen dataclass — no mutation allowed."""
    result = await session.execute(good_skill, good_skill, "skill", ({"x": 1},))

    assert isinstance(result, ShadowSessionResult)
    # frozen=True raises FrozenInstanceError (a subclass of AttributeError)
    with pytest.raises((AttributeError, TypeError)):
        result.passed = not result.passed  # type: ignore[misc]


@pytest.mark.asyncio
async def test_session_handles_empty_args_sequence(
    runner: ShadowRunner, diff_engine: DiffEngine
) -> None:
    """Empty args_sequence results in zero runs and a clean diff report."""
    session = ShadowSession(runner=runner, diff_engine=diff_engine, n_runs=5)
    result = await session.execute(good_skill, good_skill, "skill", ())

    assert result.n_runs == 0
    assert result.behavioral_diff.total_runs == 0
    assert result.behavioral_diff.regression_rate == 0.0


@pytest.mark.asyncio
async def test_session_cycles_args_sequence_when_shorter_than_n_runs(
    runner: ShadowRunner, diff_engine: DiffEngine
) -> None:
    """Args sequence shorter than n_runs is cycled to fill all runs."""
    received_args: list[dict[str, Any]] = []

    async def capturing(**kwargs: Any) -> dict[str, Any]:
        received_args.append(dict(kwargs))
        return {"status": "ok"}

    session = ShadowSession(runner=runner, diff_engine=diff_engine, n_runs=4)
    await session.execute(capturing, good_skill, "skill", ({"i": 0}, {"i": 1}))

    # 4 old calls cycling over 2 args → [0, 1, 0, 1]
    assert len(received_args) == 4
    assert received_args[0] == {"i": 0}
    assert received_args[1] == {"i": 1}
    assert received_args[2] == {"i": 0}
    assert received_args[3] == {"i": 1}


@pytest.mark.asyncio
async def test_session_truncates_args_sequence_when_longer_than_n_runs(
    runner: ShadowRunner, diff_engine: DiffEngine
) -> None:
    """Args sequence longer than n_runs is truncated to exactly n_runs."""
    call_count = 0

    async def counting(**kwargs: Any) -> dict[str, Any]:
        nonlocal call_count
        call_count += 1
        return {"status": "ok"}

    args = tuple({"i": i} for i in range(20))
    session = ShadowSession(runner=runner, diff_engine=diff_engine, n_runs=3)
    result = await session.execute(counting, good_skill, "skill", args)

    assert result.n_runs == 3
    assert call_count == 3  # only old calls (new is good_skill)


@pytest.mark.asyncio
async def test_session_no_audit_logger_does_not_raise(
    diff_engine: DiffEngine,
) -> None:
    """ShadowRunner without audit_logger runs without error."""
    runner_no_audit = ShadowRunner(diff_engine=diff_engine, shadow_timeout_seconds=0.05)
    session = ShadowSession(runner=runner_no_audit, diff_engine=diff_engine, n_runs=2)
    result = await session.execute(good_skill, good_skill, "skill", ({"x": 1},))

    assert result is not None


@pytest.mark.asyncio
async def test_run_once_new_exception_does_not_affect_old_output(
    runner: ShadowRunner,
) -> None:
    """Exception in new version must not corrupt or alter old_output."""
    result = await runner.run_once(good_skill, bad_skill, "skill", {})

    # old_output is purely from good_skill
    assert result.old_output == {"status": "ok", "value": 42}
    # new_output has the error, not good_skill's output
    assert result.new_output != {"status": "ok", "value": 42}


@pytest.mark.asyncio
async def test_session_passed_true_exact_threshold_boundary(
    runner: ShadowRunner, diff_engine: DiffEngine
) -> None:
    """Regression rate strictly less than threshold → passed=True (boundary check)."""
    # With n_runs=10 and threshold=0.1, we need 0 regressions (rate=0.0 < 0.1)
    session = ShadowSession(
        runner=runner, diff_engine=diff_engine, n_runs=10, regression_threshold=0.1
    )
    result = await session.execute(good_skill, good_skill, "skill", ({"x": 1},))

    assert result.passed is True
    assert result.behavioral_diff.regression_rate < 0.1

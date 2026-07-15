"""Tests for ExecutorBridge."""

from __future__ import annotations

import pytest

from bridge.app.aeros.executor_bridge import ExecutorBridge
from bridge.tests._helpers import make_intent


class _SuccessECM:
    """Always succeeds with a fixed result."""

    async def execute(self, *, skill, world_state) -> dict:  # noqa: ANN001
        return {"ok": True}


class _FailureECM:
    """Always raises RuntimeError to simulate ECM failure."""

    async def execute(self, *, skill, world_state) -> dict:  # noqa: ANN001
        raise RuntimeError("ECM error")


@pytest.fixture()
def registry() -> dict:
    return {
        "capability.a": _SuccessECM(),
        "capability.b": _SuccessECM(),
        "capability.fail": _FailureECM(),
    }


@pytest.fixture()
def executor(registry: dict) -> ExecutorBridge:
    return ExecutorBridge(ecm_registry=registry)


@pytest.mark.asyncio
async def test_execute_valid_intent_success(executor: ExecutorBridge) -> None:
    """All capabilities present and succeed → success=True."""
    intent = make_intent(["capability.a", "capability.b"])
    result = await executor.execute(intent, execution_id="exec-001")

    assert result.success is True


@pytest.mark.asyncio
async def test_execute_records_trace_events(executor: ExecutorBridge) -> None:
    """Each successful capability produces a pass event in the trace."""
    intent = make_intent(["capability.a", "capability.b"])
    result = await executor.execute(intent, execution_id="exec-002")

    assert len(result.trace) == 2
    assert all(e.event_type == "pass" for e in result.trace)
    assert all(e.stage == "execution" for e in result.trace)


@pytest.mark.asyncio
async def test_execute_ecm_failure_returns_false(executor: ExecutorBridge) -> None:
    """ECM that raises → success=False."""
    intent = make_intent(["capability.a", "capability.fail"])
    result = await executor.execute(intent, execution_id="exec-003")

    assert result.success is False


@pytest.mark.asyncio
async def test_execute_ecm_failure_appends_error_to_trace(executor: ExecutorBridge) -> None:
    """ECM failure produces an error event in the trace."""
    intent = make_intent(["capability.fail"])
    result = await executor.execute(intent, execution_id="exec-004")

    assert result.success is False
    assert any(e.event_type == "error" for e in result.trace)
    assert any("ECM error" in e.message for e in result.trace)


@pytest.mark.asyncio
async def test_execute_unknown_capability_returns_false(executor: ExecutorBridge) -> None:
    """Unknown capability not in registry → success=False with error event."""
    intent = make_intent(["capability.unknown"])
    result = await executor.execute(intent, execution_id="exec-005")

    assert result.success is False
    assert any(e.event_type == "error" for e in result.trace)
    assert any("capability.unknown" in e.message for e in result.trace)


@pytest.mark.asyncio
async def test_execute_stops_on_first_failure(executor: ExecutorBridge) -> None:
    """Execution stops after first failure; later capabilities are not run."""
    # capability.fail comes before capability.b — capability.b should not produce a trace event
    intent = make_intent(["capability.fail", "capability.b"])
    result = await executor.execute(intent, execution_id="exec-006")

    assert result.success is False
    # Only one event for the failed capability; capability.b never ran
    cap_b_events = [e for e in result.trace if "capability.b" in e.message]
    assert len(cap_b_events) == 0


@pytest.mark.asyncio
async def test_execute_single_capability_success(executor: ExecutorBridge) -> None:
    """Single capability that succeeds → success=True with one trace event."""
    intent = make_intent(["capability.a"])
    result = await executor.execute(intent, execution_id="exec-007")

    assert result.success is True
    assert len(result.trace) == 1
    assert result.trace[0].stage == "execution"
    assert result.trace[0].event_type == "pass"

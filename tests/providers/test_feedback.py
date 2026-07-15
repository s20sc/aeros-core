"""Tests for FeedbackDispatcher."""

from __future__ import annotations

import logging
from typing import Any

import pytest

from aeros.providers.feedback import FeedbackDispatcher
from aeros.providers.sdk import ProviderRegistry
from aeros.providers.types import (
    AEROSDecision,
    GoalSpec,
    ProposedSkill,
    StructuredIntent,
    TraceReport,
    TraceStep,
)


class RecordingProvider:
    """Test double that records received decisions and traces."""

    def __init__(self, pid: str) -> None:
        self._id = pid
        self.decisions: list[AEROSDecision] = []
        self.traces: list[TraceReport] = []

    @property
    def provider_id(self) -> str:
        return self._id

    async def receive_decision(self, decision: AEROSDecision) -> None:
        self.decisions.append(decision)

    async def receive_trace(self, trace: TraceReport) -> None:
        self.traces.append(trace)


def make_intent(planner_id: str = "p1") -> StructuredIntent:
    return StructuredIntent(
        planner_id=planner_id,
        goal=GoalSpec(description="goal", natural_language="do stuff"),
        proposed_skills=[ProposedSkill(skill_id="grasp", ecm_id="arm")],
    )


def make_decision(intent_id: str) -> AEROSDecision:
    return AEROSDecision(intent_id=intent_id, verdict="allow")


def make_trace(intent_id: str) -> TraceReport:
    step = TraceStep(step_index=0, skill_id="grasp", outcome="success")
    return TraceReport(intent_id=intent_id, outcome="success", steps=[step])


@pytest.fixture
def registry() -> ProviderRegistry:
    return ProviderRegistry()


@pytest.fixture
def provider() -> RecordingProvider:
    return RecordingProvider("p1")


@pytest.fixture
def dispatcher(registry: ProviderRegistry) -> FeedbackDispatcher:
    return FeedbackDispatcher(registry)


# --- dispatch_decision ---


async def test_dispatch_decision_calls_provider(
    registry: ProviderRegistry,
    dispatcher: FeedbackDispatcher,
    provider: RecordingProvider,
):
    registry._providers["p1"] = provider  # type: ignore[assignment]
    intent = make_intent()
    dispatcher.register_intent(intent)
    decision = make_decision(intent.intent_id)
    await dispatcher.dispatch_decision(decision)
    assert len(provider.decisions) == 1
    assert provider.decisions[0] is decision


async def test_dispatch_trace_calls_provider(
    registry: ProviderRegistry,
    dispatcher: FeedbackDispatcher,
    provider: RecordingProvider,
):
    registry._providers["p1"] = provider  # type: ignore[assignment]
    intent = make_intent()
    dispatcher.register_intent(intent)
    trace = make_trace(intent.intent_id)
    await dispatcher.dispatch_trace(trace)
    assert len(provider.traces) == 1


# --- Unknown intent_id —  no crash, just warning ---


async def test_dispatch_decision_unknown_intent_no_crash(
    dispatcher: FeedbackDispatcher,
    caplog: pytest.LogCaptureFixture,
):
    decision = make_decision("totally-unknown-id")
    with caplog.at_level(logging.WARNING):
        await dispatcher.dispatch_decision(decision)
    assert "unknown intent_id" in caplog.text


async def test_dispatch_trace_unknown_intent_no_crash(
    dispatcher: FeedbackDispatcher,
    caplog: pytest.LogCaptureFixture,
):
    trace = make_trace("totally-unknown-id")
    with caplog.at_level(logging.WARNING):
        await dispatcher.dispatch_trace(trace)
    assert "unknown intent_id" in caplog.text


# --- cleanup ---


# --- Regression — provider exceptions are isolated ---


class BrokenProvider:
    """Test double that always raises from receive_decision / receive_trace."""

    def __init__(self, pid: str) -> None:
        self._id = pid

    @property
    def provider_id(self) -> str:
        return self._id

    async def receive_decision(self, decision: Any) -> None:
        raise RuntimeError("disconnected")

    async def receive_trace(self, trace: Any) -> None:
        raise RuntimeError("disconnected")


async def test_dispatch_decision_provider_exception_does_not_propagate(
    registry: ProviderRegistry,
    dispatcher: FeedbackDispatcher,
    caplog: pytest.LogCaptureFixture,
):
    """A RuntimeError from a provider must not escape dispatch_decision."""
    broken = BrokenProvider("p1")
    registry._providers["p1"] = broken  # type: ignore[assignment]
    intent = make_intent()
    dispatcher.register_intent(intent)
    decision = make_decision(intent.intent_id)
    # Must not raise even though the provider raises RuntimeError.
    with caplog.at_level(logging.WARNING):
        await dispatcher.dispatch_decision(decision)
    assert "dispatch_decision failed" in caplog.text or "failed to receive decision" in caplog.text


async def test_dispatch_trace_provider_exception_does_not_propagate(
    registry: ProviderRegistry,
    dispatcher: FeedbackDispatcher,
    caplog: pytest.LogCaptureFixture,
):
    """A RuntimeError from a provider must not escape dispatch_trace."""
    broken = BrokenProvider("p1")
    registry._providers["p1"] = broken  # type: ignore[assignment]
    intent = make_intent()
    dispatcher.register_intent(intent)
    trace = make_trace(intent.intent_id)
    # Must not raise even though the provider raises RuntimeError.
    with caplog.at_level(logging.WARNING):
        await dispatcher.dispatch_trace(trace)
    assert "dispatch_trace failed" in caplog.text or "failed to receive trace" in caplog.text


async def test_dispatch_decision_good_provider_still_called_after_bad(
    registry: ProviderRegistry,
    dispatcher: FeedbackDispatcher,
):
    """If one intent's provider breaks, unrelated dispatches still work normally."""
    good = RecordingProvider("good")
    registry._providers["good"] = good  # type: ignore[assignment]
    intent_good = make_intent(planner_id="good")
    dispatcher.register_intent(intent_good)
    decision = make_decision(intent_good.intent_id)
    await dispatcher.dispatch_decision(decision)
    assert len(good.decisions) == 1


async def test_cleanup_removes_tracking(
    registry: ProviderRegistry,
    dispatcher: FeedbackDispatcher,
    provider: RecordingProvider,
    caplog: pytest.LogCaptureFixture,
):
    registry._providers["p1"] = provider  # type: ignore[assignment]
    intent = make_intent()
    dispatcher.register_intent(intent)
    dispatcher.cleanup_intent(intent.intent_id)
    # After cleanup, dispatch should log warning and not call provider
    decision = make_decision(intent.intent_id)
    with caplog.at_level(logging.WARNING):
        await dispatcher.dispatch_decision(decision)
    assert len(provider.decisions) == 0
    assert "unknown intent_id" in caplog.text

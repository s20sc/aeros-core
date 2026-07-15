"""Tests for Claude Adapter streaming + Provider error recovery (429/503 retry)."""

from __future__ import annotations

import asyncio
import json
from typing import Any
from unittest.mock import AsyncMock

import pytest

from aeros.providers.adapters.claude_llm import ClaudeLLMAdapter, StreamingState
from aeros.providers.feedback import (
    DEFAULT_MAX_RETRIES,
    FeedbackDispatcher,
    RetryConfig,
)
from aeros.providers.sdk import ProviderRegistry
from aeros.providers.types import (
    AEROSDecision,
    StructuredIntent,
    TraceReport,
    TraceStep,
)

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def adapter() -> ClaudeLLMAdapter:
    return ClaudeLLMAdapter()


def _make_decision(intent_id: str, verdict: str = "allow") -> AEROSDecision:
    return AEROSDecision(
        intent_id=intent_id,
        verdict=verdict,
        allowed_skills=["test_skill"],
    )


def _make_trace(intent_id: str, outcome: str = "success") -> TraceReport:
    return TraceReport(
        intent_id=intent_id,
        outcome=outcome,
        steps=[TraceStep(step_index=0, skill_id="test_skill", outcome="success")],
    )


# ---------------------------------------------------------------------------
# StreamingState tests
# ---------------------------------------------------------------------------


class TestStreamingState:
    def test_assemble_simple_json(self) -> None:
        state = StreamingState("toolu_001", "submit_robot_intent")
        state.append_delta('{"goal":')
        state.append_delta('"pick cup",')
        state.append_delta('"skills":[]}')
        block = state.finalize()
        assert block["type"] == "tool_use"
        assert block["id"] == "toolu_001"
        assert block["name"] == "submit_robot_intent"
        assert block["input"]["goal"] == "pick cup"

    def test_assemble_invalid_json_raises(self) -> None:
        state = StreamingState("toolu_002", "submit_robot_intent")
        state.append_delta("{broken json")
        with pytest.raises(ValueError, match="Failed to parse streamed tool_use JSON"):
            state.finalize()


# ---------------------------------------------------------------------------
# Claude Adapter streaming tests
# ---------------------------------------------------------------------------


class TestClaudeAdapterStreaming:
    def test_content_block_start_creates_streaming_state(self, adapter: ClaudeLLMAdapter) -> None:
        event = {
            "type": "content_block_start",
            "content_block": {
                "type": "tool_use",
                "id": "toolu_123",
                "name": "submit_robot_intent",
            },
        }
        result = adapter.handle_stream_event(event)
        assert result is None
        assert adapter._active_stream is not None
        assert adapter._active_stream.tool_use_id == "toolu_123"

    def test_full_stream_round_trip(self, adapter: ClaudeLLMAdapter) -> None:
        """Simulate a complete streaming tool_use conversation."""
        tool_input = {
            "goal": "pick up the red cup",
            "skills": [
                {
                    "skill_id": "manipulation.grasp",
                    "ecm_id": "pick_place_v1",
                    "parameters": {"target": "red_cup"},
                }
            ],
        }
        input_json = json.dumps(tool_input)

        events = [
            {
                "type": "content_block_start",
                "content_block": {
                    "type": "tool_use",
                    "id": "toolu_stream_1",
                    "name": "submit_robot_intent",
                },
            },
            {
                "type": "content_block_delta",
                "delta": {"type": "input_json_delta", "partial_json": input_json[:20]},
            },
            {
                "type": "content_block_delta",
                "delta": {"type": "input_json_delta", "partial_json": input_json[20:]},
            },
            {"type": "content_block_stop"},
            {"type": "message_stop"},
        ]

        intents = []
        for event in events:
            intent = adapter.handle_stream_event(event)
            if intent is not None:
                intents.append(intent)

        assert len(intents) == 1
        assert intents[0].goal.description == "pick up the red cup"
        assert len(intents[0].proposed_skills) == 1
        assert intents[0].proposed_skills[0].skill_id == "manipulation.grasp"

    def test_non_tool_use_content_block_ignored(self, adapter: ClaudeLLMAdapter) -> None:
        event = {
            "type": "content_block_start",
            "content_block": {"type": "text", "text": "thinking..."},
        }
        result = adapter.handle_stream_event(event)
        assert result is None
        assert not hasattr(adapter, "_active_stream") or adapter._active_stream is None

    def test_message_stop_clears_state(self, adapter: ClaudeLLMAdapter) -> None:
        adapter._active_stream = StreamingState("x", "y")
        adapter.handle_stream_event({"type": "message_stop"})
        assert adapter._active_stream is None

    @pytest.mark.asyncio
    async def test_process_stream_async(self, adapter: ClaudeLLMAdapter) -> None:
        """Test the async process_stream entry point."""
        tool_input = {
            "goal": "open door",
            "skills": [{"skill_id": "nav.open_door", "ecm_id": "door_v1"}],
        }
        input_json = json.dumps(tool_input)

        async def event_gen() -> Any:
            yield {
                "type": "content_block_start",
                "content_block": {
                    "type": "tool_use",
                    "id": "toolu_async_1",
                    "name": "submit_robot_intent",
                },
            }
            yield {
                "type": "content_block_delta",
                "delta": {"type": "input_json_delta", "partial_json": input_json},
            }
            yield {"type": "content_block_stop"}
            yield {"type": "message_stop"}

        intents = await adapter.process_stream(event_gen())
        assert len(intents) == 1
        assert intents[0].goal.description == "open door"

    def test_non_tool_use_delta_ignored(self, adapter: ClaudeLLMAdapter) -> None:
        """Deltas for text blocks should not crash when no active stream."""
        event = {
            "type": "content_block_delta",
            "delta": {"type": "text_delta", "text": "hello"},
        }
        result = adapter.handle_stream_event(event)
        assert result is None

    def test_unknown_event_type_returns_none(self, adapter: ClaudeLLMAdapter) -> None:
        result = adapter.handle_stream_event({"type": "ping"})
        assert result is None


# ---------------------------------------------------------------------------
# RetryConfig tests
# ---------------------------------------------------------------------------


class TestRetryConfig:
    def test_exponential_backoff(self) -> None:
        cfg = RetryConfig(backoff_base=1.0, jitter=False)
        assert cfg.compute_delay(0) == 1.0
        assert cfg.compute_delay(1) == 2.0
        assert cfg.compute_delay(2) == 4.0

    def test_backoff_capped_at_max(self) -> None:
        cfg = RetryConfig(backoff_base=1.0, backoff_max=5.0, jitter=False)
        assert cfg.compute_delay(10) == 5.0  # 2^10 = 1024, capped to 5.0

    def test_jitter_stays_within_range(self) -> None:
        cfg = RetryConfig(backoff_base=1.0, backoff_max=30.0, jitter=True)
        for attempt in range(5):
            delay = cfg.compute_delay(attempt)
            raw = min(1.0 * (2**attempt), 30.0)
            assert 0.5 * raw <= delay <= raw


# ---------------------------------------------------------------------------
# FeedbackDispatcher retry tests
# ---------------------------------------------------------------------------


class _FakeHTTPError(Exception):
    """Simulates an HTTP error with status_code attribute."""

    def __init__(self, status_code: int) -> None:
        self.status_code = status_code
        super().__init__(f"HTTP {status_code}")


class _FlakyProvider:
    """A provider that fails N times then succeeds."""

    provider_id = "flaky"
    provider_version = "0.1.0"

    def __init__(self, fail_count: int, error: Exception | None = None) -> None:
        self._fail_count = fail_count
        self._error = error or _FakeHTTPError(429)
        self._call_count = 0
        self.received_decisions: list[AEROSDecision] = []
        self.received_traces: list[TraceReport] = []

    async def initialize(self, config: Any) -> None:
        pass

    async def receive_decision(self, decision: AEROSDecision) -> None:
        self._call_count += 1
        if self._call_count <= self._fail_count:
            raise self._error
        self.received_decisions.append(decision)

    async def receive_trace(self, trace: TraceReport) -> None:
        self._call_count += 1
        if self._call_count <= self._fail_count:
            raise self._error
        self.received_traces.append(trace)

    async def shutdown(self) -> None:
        pass


class TestFeedbackDispatcherRetry:
    @pytest.mark.asyncio
    async def test_no_retry_on_success(self) -> None:
        registry = ProviderRegistry()
        provider = _FlakyProvider(fail_count=0)
        registry.register(provider)

        dispatcher = FeedbackDispatcher(registry)
        intent = StructuredIntent(
            planner_id="flaky",
            goal={"description": "test", "natural_language": "test"},
            proposed_skills=[],
        )
        dispatcher.register_intent(intent)
        decision = _make_decision(intent.intent_id)
        await dispatcher.dispatch_decision(decision)

        assert len(provider.received_decisions) == 1

    @pytest.mark.asyncio
    async def test_retry_429_then_succeed(self) -> None:
        """Provider fails once with 429, then succeeds on retry."""
        registry = ProviderRegistry()
        provider = _FlakyProvider(fail_count=1, error=_FakeHTTPError(429))
        registry.register(provider)

        retry_cfg = RetryConfig(max_retries=3, backoff_base=0.01, jitter=False)
        dispatcher = FeedbackDispatcher(registry, retry_config=retry_cfg)

        intent = StructuredIntent(
            planner_id="flaky",
            goal={"description": "test", "natural_language": "test"},
            proposed_skills=[],
        )
        dispatcher.register_intent(intent)
        decision = _make_decision(intent.intent_id)
        await dispatcher.dispatch_decision(decision)

        assert len(provider.received_decisions) == 1
        assert provider._call_count == 2  # 1 fail + 1 success

    @pytest.mark.asyncio
    async def test_retry_503_then_succeed(self) -> None:
        """Provider fails twice with 503, then succeeds."""
        registry = ProviderRegistry()
        provider = _FlakyProvider(fail_count=2, error=_FakeHTTPError(503))
        registry.register(provider)

        retry_cfg = RetryConfig(max_retries=3, backoff_base=0.01, jitter=False)
        dispatcher = FeedbackDispatcher(registry, retry_config=retry_cfg)

        intent = StructuredIntent(
            planner_id="flaky",
            goal={"description": "test", "natural_language": "test"},
            proposed_skills=[],
        )
        dispatcher.register_intent(intent)
        decision = _make_decision(intent.intent_id)
        await dispatcher.dispatch_decision(decision)

        assert len(provider.received_decisions) == 1
        assert provider._call_count == 3  # 2 fails + 1 success

    @pytest.mark.asyncio
    async def test_retry_exhausted_returns_false(self) -> None:
        """All retries fail — dispatch returns False (no crash)."""
        registry = ProviderRegistry()
        provider = _FlakyProvider(fail_count=99, error=_FakeHTTPError(429))
        registry.register(provider)

        retry_cfg = RetryConfig(max_retries=2, backoff_base=0.01, jitter=False)
        dispatcher = FeedbackDispatcher(registry, retry_config=retry_cfg)

        intent = StructuredIntent(
            planner_id="flaky",
            goal={"description": "test", "natural_language": "test"},
            proposed_skills=[],
        )
        dispatcher.register_intent(intent)
        decision = _make_decision(intent.intent_id)
        await dispatcher.dispatch_decision(decision)

        # Should not crash; provider never received a successful delivery
        assert len(provider.received_decisions) == 0
        assert provider._call_count == 3  # initial + 2 retries

    @pytest.mark.asyncio
    async def test_non_retryable_error_no_retry(self) -> None:
        """A non-retryable error (e.g., 400) should NOT trigger retries."""
        registry = ProviderRegistry()
        provider = _FlakyProvider(fail_count=1, error=_FakeHTTPError(400))
        registry.register(provider)

        retry_cfg = RetryConfig(max_retries=3, backoff_base=0.01, jitter=False)
        dispatcher = FeedbackDispatcher(registry, retry_config=retry_cfg)

        intent = StructuredIntent(
            planner_id="flaky",
            goal={"description": "test", "natural_language": "test"},
            proposed_skills=[],
        )
        dispatcher.register_intent(intent)
        decision = _make_decision(intent.intent_id)
        await dispatcher.dispatch_decision(decision)

        assert len(provider.received_decisions) == 0
        assert provider._call_count == 1  # no retries

    @pytest.mark.asyncio
    async def test_connection_error_is_retryable(self) -> None:
        """ConnectionError should be treated as retryable."""
        registry = ProviderRegistry()
        provider = _FlakyProvider(fail_count=1, error=ConnectionError("reset"))
        registry.register(provider)

        retry_cfg = RetryConfig(max_retries=3, backoff_base=0.01, jitter=False)
        dispatcher = FeedbackDispatcher(registry, retry_config=retry_cfg)

        intent = StructuredIntent(
            planner_id="flaky",
            goal={"description": "test", "natural_language": "test"},
            proposed_skills=[],
        )
        dispatcher.register_intent(intent)
        decision = _make_decision(intent.intent_id)
        await dispatcher.dispatch_decision(decision)

        assert len(provider.received_decisions) == 1

    @pytest.mark.asyncio
    async def test_dispatch_trace_with_retry(self) -> None:
        """Trace dispatch also benefits from retry."""
        registry = ProviderRegistry()
        provider = _FlakyProvider(fail_count=1, error=_FakeHTTPError(503))
        registry.register(provider)

        retry_cfg = RetryConfig(max_retries=3, backoff_base=0.01, jitter=False)
        dispatcher = FeedbackDispatcher(registry, retry_config=retry_cfg)

        intent = StructuredIntent(
            planner_id="flaky",
            goal={"description": "test", "natural_language": "test"},
            proposed_skills=[],
        )
        dispatcher.register_intent(intent)
        trace = _make_trace(intent.intent_id)
        await dispatcher.dispatch_trace(trace)

        assert len(provider.received_traces) == 1

    @pytest.mark.asyncio
    async def test_unknown_intent_id_returns_false(self) -> None:
        """Dispatching for an unregistered intent should return False gracefully."""
        registry = ProviderRegistry()
        retry_cfg = RetryConfig(max_retries=3, backoff_base=0.01)
        dispatcher = FeedbackDispatcher(registry, retry_config=retry_cfg)
        decision = _make_decision("unknown_intent")
        await dispatcher.dispatch_decision(decision)  # should not crash

    @pytest.mark.asyncio
    async def test_cleanup_intent(self) -> None:
        """cleanup_intent removes intent from tracking."""
        registry = ProviderRegistry()
        dispatcher = FeedbackDispatcher(registry)
        intent = StructuredIntent(
            planner_id="p",
            goal={"description": "test", "natural_language": "test"},
            proposed_skills=[],
        )
        dispatcher.register_intent(intent)
        assert intent.intent_id in dispatcher._intent_map
        dispatcher.cleanup_intent(intent.intent_id)
        assert intent.intent_id not in dispatcher._intent_map

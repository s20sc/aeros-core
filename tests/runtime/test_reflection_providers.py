"""Real ReflectionProvider implementations — v0.15.0.

Tests cover the OpenAI-compat + Anthropic providers behind their
:class:`httpx.MockTransport` test seam, plus the
``construct_reflection_provider`` factory's env-var routing. The
providers are tested at the unit level — no live API calls.
"""

from __future__ import annotations

import asyncio
import json
from typing import Any

import httpx
import pytest

from aeros.runtime.active_dreamer import DeterministicMockProvider
from aeros.runtime.reflection_providers import (
    ANTHROPIC_DEFAULT_MODEL,
    OPENAI_COMPAT_DEFAULT_MODEL,
    AnthropicReflectionProvider,
    OpenAICompatReflectionProvider,
    ReflectionProviderError,
    construct_reflection_provider,
)

# --------------------------------------------------------------------- #
# OpenAI-compat
# --------------------------------------------------------------------- #


def _openai_chat_response(content: str) -> dict[str, Any]:
    return {
        "id": "chatcmpl-test",
        "model": OPENAI_COMPAT_DEFAULT_MODEL,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": content},
                "finish_reason": "stop",
            }
        ],
    }


def _mock_openai_transport(
    body: dict[str, Any] | None = None,
    *,
    status: int = 200,
    captured_request: dict[str, Any] | None = None,
) -> httpx.MockTransport:
    payload = body if body is not None else _openai_chat_response('{"events":[]}')

    def handler(request: httpx.Request) -> httpx.Response:
        if captured_request is not None:
            captured_request["url"] = str(request.url)
            captured_request["headers"] = dict(request.headers)
            captured_request["body"] = json.loads(request.content)
        return httpx.Response(status, json=payload)

    return httpx.MockTransport(handler)


def test_openai_provider_rejects_missing_key() -> None:
    with pytest.raises(ValueError, match="AEROS_LLM_API_KEY"):
        OpenAICompatReflectionProvider(api_key="")


def test_openai_provider_round_trips_response_content() -> None:
    captured: dict[str, Any] = {}
    transport = _mock_openai_transport(captured_request=captured)
    client = httpx.AsyncClient(transport=transport)

    async def _go() -> str:
        provider = OpenAICompatReflectionProvider(
            api_key="sk-test", client=client, model="custom-model"
        )
        try:
            return await provider.reflect(prompt="rendered prompt", max_tokens=200)
        finally:
            await provider.aclose()

    out = asyncio.run(_go())
    assert out == '{"events":[]}'

    # Verify the request shape matches the v0.15.0 contract.
    assert captured["headers"]["authorization"] == "Bearer sk-test"
    assert captured["url"].endswith("/chat/completions")
    body = captured["body"]
    assert body["model"] == "custom-model"
    assert body["temperature"] == 0.0  # determinism contract
    assert body["max_tokens"] == 200
    assert body["response_format"] == {"type": "json_object"}
    assert body["messages"] == [{"role": "user", "content": "rendered prompt"}]


def test_openai_provider_raises_on_non_string_content() -> None:
    bad = {
        "id": "x",
        "choices": [{"message": {"role": "assistant", "content": ["not a string"]}}],
    }
    transport = _mock_openai_transport(body=bad)
    client = httpx.AsyncClient(transport=transport)

    async def _go() -> None:
        provider = OpenAICompatReflectionProvider(api_key="sk-test", client=client)
        with pytest.raises(ReflectionProviderError, match="not a string"):
            await provider.reflect(prompt="rendered prompt", max_tokens=100)
        await provider.aclose()

    asyncio.run(_go())


def test_openai_provider_propagates_http_status_errors() -> None:
    transport = _mock_openai_transport(body={"error": "rate limited"}, status=429)
    client = httpx.AsyncClient(transport=transport)

    async def _go() -> None:
        provider = OpenAICompatReflectionProvider(api_key="sk-test", client=client)
        with pytest.raises(httpx.HTTPStatusError):
            await provider.reflect(prompt="x", max_tokens=100)
        await provider.aclose()

    asyncio.run(_go())


# --------------------------------------------------------------------- #
# Anthropic
# --------------------------------------------------------------------- #


def _anthropic_messages_response(text: str) -> dict[str, Any]:
    return {
        "id": "msg-test",
        "model": ANTHROPIC_DEFAULT_MODEL,
        "content": [{"type": "text", "text": text}],
        "stop_reason": "end_turn",
    }


def _mock_anthropic_transport(
    body: dict[str, Any] | None = None,
    *,
    captured_request: dict[str, Any] | None = None,
) -> httpx.MockTransport:
    payload = body if body is not None else _anthropic_messages_response('{"events":[]}')

    def handler(request: httpx.Request) -> httpx.Response:
        if captured_request is not None:
            captured_request["url"] = str(request.url)
            captured_request["headers"] = dict(request.headers)
            captured_request["body"] = json.loads(request.content)
        return httpx.Response(200, json=payload)

    return httpx.MockTransport(handler)


def test_anthropic_provider_rejects_missing_key() -> None:
    with pytest.raises(ValueError, match="AEROS_LLM_API_KEY"):
        AnthropicReflectionProvider(api_key="")


def test_anthropic_provider_round_trips_text_block() -> None:
    captured: dict[str, Any] = {}
    transport = _mock_anthropic_transport(captured_request=captured)
    client = httpx.AsyncClient(transport=transport)

    async def _go() -> str:
        provider = AnthropicReflectionProvider(api_key="sk-ant-test", client=client)
        try:
            return await provider.reflect(prompt="rendered prompt", max_tokens=200)
        finally:
            await provider.aclose()

    out = asyncio.run(_go())
    assert out == '{"events":[]}'

    assert captured["headers"]["x-api-key"] == "sk-ant-test"
    assert captured["headers"]["anthropic-version"] == "2023-06-01"
    assert captured["url"].endswith("/v1/messages")
    body = captured["body"]
    assert body["max_tokens"] == 200
    assert body["temperature"] == 0.0
    assert body["messages"] == [{"role": "user", "content": "rendered prompt"}]


def test_anthropic_provider_concatenates_multiple_text_blocks() -> None:
    """Some Anthropic models emit multiple text blocks; concat them."""
    multi = {
        "id": "x",
        "content": [
            {"type": "text", "text": '{"events":'},
            {"type": "text", "text": "[]}"},
        ],
    }
    transport = _mock_anthropic_transport(body=multi)
    client = httpx.AsyncClient(transport=transport)

    async def _go() -> str:
        provider = AnthropicReflectionProvider(api_key="sk-ant-test", client=client)
        try:
            return await provider.reflect(prompt="x", max_tokens=100)
        finally:
            await provider.aclose()

    assert asyncio.run(_go()) == '{"events":[]}'


def test_anthropic_provider_raises_on_no_text_blocks() -> None:
    bad = {"id": "x", "content": [{"type": "image", "data": "base64..."}]}
    transport = _mock_anthropic_transport(body=bad)
    client = httpx.AsyncClient(transport=transport)

    async def _go() -> None:
        provider = AnthropicReflectionProvider(api_key="sk-ant-test", client=client)
        with pytest.raises(ReflectionProviderError, match="no text blocks"):
            await provider.reflect(prompt="x", max_tokens=100)
        await provider.aclose()

    asyncio.run(_go())


def test_anthropic_provider_raises_on_malformed_content() -> None:
    bad = {"id": "x", "content": "not a list"}
    transport = _mock_anthropic_transport(body=bad)
    client = httpx.AsyncClient(transport=transport)

    async def _go() -> None:
        provider = AnthropicReflectionProvider(api_key="sk-ant-test", client=client)
        with pytest.raises(ReflectionProviderError, match="non-empty list"):
            await provider.reflect(prompt="x", max_tokens=100)
        await provider.aclose()

    asyncio.run(_go())


# --------------------------------------------------------------------- #
# construct_reflection_provider factory
# --------------------------------------------------------------------- #


@pytest.mark.parametrize("name", ["noop", "mock", "", "  "])
def test_construct_returns_mock_for_safe_defaults(
    monkeypatch: pytest.MonkeyPatch, name: str
) -> None:
    monkeypatch.delenv("AEROS_LLM_API_KEY", raising=False)
    provider = construct_reflection_provider(name)
    assert isinstance(provider, DeterministicMockProvider)


def test_construct_returns_openai_compat_for_openai_names(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("AEROS_LLM_API_KEY", "sk-test")
    provider = construct_reflection_provider("openai-compat")
    assert isinstance(provider, OpenAICompatReflectionProvider)
    asyncio.run(provider.aclose())

    provider2 = construct_reflection_provider("openai")
    assert isinstance(provider2, OpenAICompatReflectionProvider)
    asyncio.run(provider2.aclose())


def test_construct_returns_anthropic_for_anthropic_names(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("AEROS_LLM_API_KEY", "sk-ant-test")
    provider = construct_reflection_provider("anthropic")
    assert isinstance(provider, AnthropicReflectionProvider)
    asyncio.run(provider.aclose())

    provider2 = construct_reflection_provider("claude")
    assert isinstance(provider2, AnthropicReflectionProvider)
    asyncio.run(provider2.aclose())


def test_construct_falls_back_to_mock_on_unknown_name(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("AEROS_LLM_API_KEY", raising=False)
    provider = construct_reflection_provider("not-a-real-provider")
    assert isinstance(provider, DeterministicMockProvider)


def test_construct_openai_compat_propagates_env_overrides(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("AEROS_LLM_API_KEY", "sk-test")
    monkeypatch.setenv("AEROS_LLM_BASE_URL", "https://example.com/v1")
    monkeypatch.setenv("AEROS_DREAM_MODEL", "gpt-5-nano")
    provider = construct_reflection_provider("openai-compat")
    assert isinstance(provider, OpenAICompatReflectionProvider)
    assert provider.base_url == "https://example.com/v1"
    assert provider.model == "gpt-5-nano"
    asyncio.run(provider.aclose())


def test_construct_anthropic_propagates_model_override(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("AEROS_LLM_API_KEY", "sk-ant-test")
    monkeypatch.setenv("AEROS_DREAM_ANTHROPIC_MODEL", "claude-opus-4-7")
    provider = construct_reflection_provider("anthropic")
    assert isinstance(provider, AnthropicReflectionProvider)
    assert provider.model == "claude-opus-4-7"
    asyncio.run(provider.aclose())


def test_real_provider_drives_dreamer_end_to_end() -> None:
    """Smoke test: an OpenAICompat provider behind MockTransport drives
    the real ActiveDreamer pipeline cleanly. Proves the v0.14 dreamer
    accepts the v0.15 provider without surface drift."""
    from pathlib import Path

    from aeros.runtime.active_dreamer import (
        REFLECTION_SUMMARY_KIND,
        ActiveDreamer,
        PromptTemplate,
    )
    from aeros.runtime.episodic_db import EpisodicStore

    repo_root = Path(__file__).resolve().parents[2]
    prompt = PromptTemplate.load(
        repo_root / "bridge" / "configs" / "prompts" / "active_dreaming.txt"
    )

    canned = json.dumps(
        {
            "events": [
                {
                    "kind": "skill_confidence_decrease",
                    "capability": "manipulation.grasp",
                    "delta": {"magnitude": 0.1},
                    "triggering_cause_ids": ["1"],
                    "reasoning": "end-to-end smoke test against real provider",
                }
            ]
        }
    )
    transport = _mock_openai_transport(body=_openai_chat_response(canned))
    client = httpx.AsyncClient(transport=transport)
    provider = OpenAICompatReflectionProvider(api_key="sk-test", client=client)

    import tempfile
    from datetime import UTC, datetime

    with tempfile.TemporaryDirectory() as td:
        store = EpisodicStore(Path(td) / "ep.db")
        identity_hash = "0" * 64
        # Seed one valid failure row the LLM can cite.
        store.append(
            identity_hash,
            timestamp=datetime.now(UTC).isoformat(),
            kind="execution_result",
            intent_id=None,
            summary="seeded failure",
            payload={"skill_id": "manipulation.grasp", "outcome": "failure"},
        )
        dreamer = ActiveDreamer(episodic_store=store, provider=provider, prompt_template=prompt)
        result = asyncio.run(dreamer.run_cycle(identity_hash))
        assert result.status == "ok"
        assert result.candidate_event_count == 1
        rs_rows = store.by_kind(identity_hash, REFLECTION_SUMMARY_KIND)
        assert len(rs_rows) == 1
        store.close()
    asyncio.run(provider.aclose())

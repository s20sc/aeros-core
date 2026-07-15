"""Real ReflectionProvider implementations for Active Dreaming.

Three providers ship behind the
:class:`aeros.runtime.active_dreamer.ReflectionProvider` Protocol so
the dreamer can talk to a real LLM in production without coupling its
core path to any single vendor:

* :class:`OpenAICompatReflectionProvider` — calls any
  OpenAI-compatible ``/chat/completions`` endpoint via :mod:`httpx`
  (no ``openai`` SDK — keeps the transitive dependency surface
  small and permissively licensed).
* :class:`AnthropicReflectionProvider` — calls Anthropic's
  ``/v1/messages`` endpoint directly.
* The existing
  :class:`aeros.runtime.active_dreamer.DeterministicMockProvider`
  remains the test + safe-default. The bridge lifespan defaults to it
  when ``AEROS_DREAM_PROVIDER`` is unset / `"noop"`.

Why a dedicated Protocol instead of a tool-call-shaped LLM provider
interface:

* An agentic loop's LLM provider is *tool-call shaped*:
  ``plan(goal, tools, ...) → list[ToolCall]``.
* Active Dreaming's :class:`ReflectionProvider` is *text-in /
  text-out*: ``reflect(prompt, max_tokens) → str`` that the dreamer
  then JSON-schema-validates against the frozen prompt template.

Trying to unify the two would force the dreamer to grow a tool-use
loop it does not need (it sends ONE prompt and gets back ONE
JSON-shaped response) and would force an agentic loop to lose its
``tool_call_id`` correlation handle.

Identity-hash invariance: the
reflection providers are operator-side / runtime-side glue. They
never import :class:`PersistentAgent` or :class:`IdentityManifest`
(the identity-hash invariant); they only see the rendered prompt string and emit a
response string. The dreamer is the one that owns the audit chain.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from typing import Any, Final

import httpx

logger = logging.getLogger(__name__)


# --------------------------------------------------------------------- #
# OpenAI-compatible chat-completions provider
# --------------------------------------------------------------------- #

OPENAI_COMPAT_DEFAULT_BASE_URL: Final[str] = "https://api.openai.com/v1"
OPENAI_COMPAT_DEFAULT_MODEL: Final[str] = "gpt-4o-mini"
OPENAI_COMPAT_DEFAULT_TIMEOUT_S: Final[float] = 60.0

# Temperature is deliberately 0. Active Dreaming runs a strict JSON-
# schema validator against the response; a non-zero temperature would
# trade no real upside (the dreamer wants the model's mode, not a
# sampled trajectory) for parse-failure variance.
OPENAI_COMPAT_TEMPERATURE: Final[float] = 0.0


@dataclass
class OpenAICompatReflectionProvider:
    """OpenAI-compatible ``/chat/completions`` reflection provider.

    Sends the rendered prompt as a single ``role=user`` message (the
    dreamer's prompt template already concatenates the system /
    user / response_schema sections in-line, so we don't split them
    into separate OpenAI roles — that would lose the content-hash
    invariant the gate depends on).

    The ``client`` kwarg is the test seam: pass an
    :class:`httpx.AsyncClient` backed by :class:`httpx.MockTransport`
    and the provider never touches the network. Production callers
    omit it; the provider builds + owns its own client.

    Raises :class:`ValueError` at boot when ``api_key`` is empty so
    operators get a clear failure at bridge startup rather than a 401
    at 03:00 when the first nightly cycle fires.
    """

    api_key: str
    base_url: str = OPENAI_COMPAT_DEFAULT_BASE_URL
    model: str = OPENAI_COMPAT_DEFAULT_MODEL
    timeout_s: float = OPENAI_COMPAT_DEFAULT_TIMEOUT_S
    temperature: float = OPENAI_COMPAT_TEMPERATURE
    client: httpx.AsyncClient | None = None

    _owns_client: bool = field(default=False, init=False)

    def __post_init__(self) -> None:
        if not self.api_key:
            raise ValueError(
                "AEROS_LLM_API_KEY must be set for "
                "AEROS_DREAM_PROVIDER=openai-compat; export it (or fall "
                "back to AEROS_DREAM_PROVIDER=noop for an audit-only "
                "lifespan without LLM calls)."
            )
        if self.client is None:
            self.client = httpx.AsyncClient(timeout=self.timeout_s)
            self._owns_client = True

    async def reflect(self, *, prompt: str, max_tokens: int) -> str:
        assert self.client is not None  # __post_init__ sets it
        payload: dict[str, Any] = {
            "model": self.model,
            "temperature": self.temperature,
            "max_tokens": max_tokens,
            # Hint the model to return raw JSON. Schema enforcement
            # happens dreamer-side; this is a politeness for models
            # that respect the hint.
            "response_format": {"type": "json_object"},
            "messages": [{"role": "user", "content": prompt}],
        }
        response = await self.client.post(
            self.base_url.rstrip("/") + "/chat/completions",
            json=payload,
            headers={"Authorization": f"Bearer {self.api_key}"},
        )
        response.raise_for_status()
        body = response.json()
        content = body["choices"][0]["message"]["content"]
        if not isinstance(content, str):
            raise ReflectionProviderError(
                f"openai-compat response.choices[0].message.content was "
                f"not a string (got {type(content).__name__})"
            )
        return content

    async def aclose(self) -> None:
        if self._owns_client and self.client is not None:
            await self.client.aclose()


# --------------------------------------------------------------------- #
# Anthropic /v1/messages provider
# --------------------------------------------------------------------- #

ANTHROPIC_DEFAULT_BASE_URL: Final[str] = "https://api.anthropic.com"
ANTHROPIC_DEFAULT_MODEL: Final[str] = "claude-haiku-4-5-20251001"
ANTHROPIC_DEFAULT_TIMEOUT_S: Final[float] = 60.0
ANTHROPIC_API_VERSION: Final[str] = "2023-06-01"


@dataclass
class AnthropicReflectionProvider:
    """Anthropic ``/v1/messages`` reflection provider.

    Mirrors the OpenAI-compat shape but adapts to Anthropic's
    messages API. Sends the rendered prompt as a single user message;
    the dreamer's prompt template owns the system / user / schema
    composition + content-hash invariant.

    Defaults to ``claude-haiku-4-5-20251001`` because dreaming is a
    high-volume / low-stakes per-call workload — the reflection is
    audit-only by default, so the cheaper model is the right
    pick. Operators wanting more capability can override
    ``AEROS_DREAM_ANTHROPIC_MODEL``.
    """

    api_key: str
    base_url: str = ANTHROPIC_DEFAULT_BASE_URL
    model: str = ANTHROPIC_DEFAULT_MODEL
    timeout_s: float = ANTHROPIC_DEFAULT_TIMEOUT_S
    temperature: float = OPENAI_COMPAT_TEMPERATURE
    client: httpx.AsyncClient | None = None

    _owns_client: bool = field(default=False, init=False)

    def __post_init__(self) -> None:
        if not self.api_key:
            raise ValueError(
                "AEROS_LLM_API_KEY must be set for "
                "AEROS_DREAM_PROVIDER=anthropic; export it (or fall "
                "back to AEROS_DREAM_PROVIDER=noop for an audit-only "
                "lifespan without LLM calls)."
            )
        if self.client is None:
            self.client = httpx.AsyncClient(timeout=self.timeout_s)
            self._owns_client = True

    async def reflect(self, *, prompt: str, max_tokens: int) -> str:
        assert self.client is not None
        payload: dict[str, Any] = {
            "model": self.model,
            "max_tokens": max_tokens,
            "temperature": self.temperature,
            "messages": [{"role": "user", "content": prompt}],
        }
        response = await self.client.post(
            self.base_url.rstrip("/") + "/v1/messages",
            json=payload,
            headers={
                "x-api-key": self.api_key,
                "anthropic-version": ANTHROPIC_API_VERSION,
            },
        )
        response.raise_for_status()
        body = response.json()
        blocks = body.get("content")
        if not isinstance(blocks, list) or not blocks:
            raise ReflectionProviderError(
                f"anthropic response.content was not a non-empty list (got {type(blocks).__name__})"
            )
        # Concat all text blocks; some models emit multiple. JSON parse
        # happens dreamer-side; here we just produce the text the
        # dreamer will validate against the prompt's response_schema.
        text_parts: list[str] = []
        for block in blocks:
            if isinstance(block, dict) and block.get("type") == "text":
                text = block.get("text")
                if isinstance(text, str):
                    text_parts.append(text)
        if not text_parts:
            raise ReflectionProviderError(
                "anthropic response.content had no text blocks; dreamer "
                "cannot validate an empty response"
            )
        return "".join(text_parts)

    async def aclose(self) -> None:
        if self._owns_client and self.client is not None:
            await self.client.aclose()


# --------------------------------------------------------------------- #
# Errors + factory
# --------------------------------------------------------------------- #


class ReflectionProviderError(RuntimeError):
    """Raised when a real provider's response is structurally wrong.

    Distinct from ``httpx.HTTPStatusError`` (server-side error) and
    from ``aeros.runtime.active_dreamer.ReflectionParseError``
    (response was a string but failed JSON-schema validation). The
    ``ActiveDreamer.run_cycle`` exception handler catches the broad
    ``Exception`` super-type so any of these lands as ``provider_failure``
    on the audit row.
    """


def construct_reflection_provider(provider_name: str) -> Any:
    """Build a reflection provider per ``AEROS_DREAM_PROVIDER``.

    Returns one of:

    * ``DeterministicMockProvider`` — when ``provider_name`` is
      ``"noop"`` / ``"mock"`` / empty. Default + safe path: the
      lifespan still runs, the audit row still lands, but no LLM
      traffic is generated.
    * ``OpenAICompatReflectionProvider`` — ``"openai-compat"`` /
      ``"openai"``. Reads ``AEROS_LLM_API_KEY`` +
      ``AEROS_LLM_BASE_URL`` + ``AEROS_DREAM_MODEL``.
    * ``AnthropicReflectionProvider`` — ``"anthropic"`` /
      ``"claude"``. Reads ``AEROS_LLM_API_KEY`` +
      ``AEROS_DREAM_ANTHROPIC_MODEL``.

    Unknown names log a warning and fall back to the noop provider —
    a bridge that misconfigures dreaming should not refuse to start.
    """
    # Local import so the dreamer module itself stays free of the
    # mock-provider symbol (the mock lives there for the test path).
    from aeros.runtime.active_dreamer import DeterministicMockProvider

    name = (provider_name or "").strip().lower()
    if name in ("", "noop", "mock"):
        return DeterministicMockProvider(scripts=[])
    if name in ("openai-compat", "openai"):
        api_key = os.environ.get("AEROS_LLM_API_KEY", "")
        base_url = os.environ.get("AEROS_LLM_BASE_URL", OPENAI_COMPAT_DEFAULT_BASE_URL)
        model = os.environ.get("AEROS_DREAM_MODEL", OPENAI_COMPAT_DEFAULT_MODEL)
        return OpenAICompatReflectionProvider(api_key=api_key, base_url=base_url, model=model)
    if name in ("anthropic", "claude"):
        api_key = os.environ.get("AEROS_LLM_API_KEY", "")
        model = os.environ.get("AEROS_DREAM_ANTHROPIC_MODEL", ANTHROPIC_DEFAULT_MODEL)
        return AnthropicReflectionProvider(api_key=api_key, model=model)
    logger.warning("Unknown AEROS_DREAM_PROVIDER=%r; falling back to noop", provider_name)
    return DeterministicMockProvider(scripts=[])


__all__ = [
    "ANTHROPIC_API_VERSION",
    "ANTHROPIC_DEFAULT_BASE_URL",
    "ANTHROPIC_DEFAULT_MODEL",
    "AnthropicReflectionProvider",
    "OPENAI_COMPAT_DEFAULT_BASE_URL",
    "OPENAI_COMPAT_DEFAULT_MODEL",
    "OpenAICompatReflectionProvider",
    "ReflectionProviderError",
    "construct_reflection_provider",
]

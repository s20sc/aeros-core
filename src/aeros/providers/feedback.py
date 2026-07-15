"""FeedbackDispatcher: routes AEROS decisions and trace reports to providers.

Includes automatic retry with exponential backoff for transient HTTP errors
(429 Rate Limit, 503 Service Unavailable) and provider call failures.
"""

from __future__ import annotations

import asyncio
import logging
import random
from typing import Any

from aeros.providers.sdk import ProviderRegistry
from aeros.providers.types import AEROSDecision, StructuredIntent, TraceReport

logger = logging.getLogger(__name__)

# Default retry configuration
DEFAULT_MAX_RETRIES = 3
DEFAULT_BACKOFF_BASE = 1.0  # seconds
DEFAULT_BACKOFF_MAX = 30.0  # seconds
RETRYABLE_HTTP_CODES = {429, 503}


class RetryExhaustedError(Exception):
    """Raised when all retry attempts have been exhausted."""

    def __init__(self, intent_id: str, attempts: int, last_error: BaseException) -> None:
        self.intent_id = intent_id
        self.attempts = attempts
        self.last_error = last_error
        super().__init__(
            f"Retry exhausted for intent {intent_id!r} after {attempts} attempts: {last_error}"
        )


class RetryConfig:
    """Configuration for automatic retry behaviour."""

    def __init__(
        self,
        max_retries: int = DEFAULT_MAX_RETRIES,
        backoff_base: float = DEFAULT_BACKOFF_BASE,
        backoff_max: float = DEFAULT_BACKOFF_MAX,
        jitter: bool = True,
        retryable_http_codes: set[int] | None = None,
    ) -> None:
        self.max_retries = max_retries
        self.backoff_base = backoff_base
        self.backoff_max = backoff_max
        self.jitter = jitter
        self.retryable_http_codes = retryable_http_codes or RETRYABLE_HTTP_CODES

    def compute_delay(self, attempt: int) -> float:
        """Compute delay for the given attempt (0-indexed) with exponential backoff."""
        delay = min(self.backoff_base * (2**attempt), self.backoff_max)
        if self.jitter:
            delay *= random.uniform(0.5, 1.0)  # noqa: S311
        return float(delay)


class FeedbackDispatcher:
    """Tracks in-flight intents and dispatches feedback to the originating provider.

    Supports automatic retry with exponential backoff for transient failures
    (HTTP 429 / 503 and provider call exceptions).
    """

    def __init__(
        self,
        registry: ProviderRegistry,
        retry_config: RetryConfig | None = None,
    ) -> None:
        # Map intent_id -> planner_id for routing decisions and traces.
        self._registry = registry
        self._intent_map: dict[str, str] = {}
        self._retry_config = retry_config or RetryConfig()

    def register_intent(self, intent: StructuredIntent) -> None:
        """Record an intent so decisions and traces can be routed correctly."""
        self._intent_map[intent.intent_id] = intent.planner_id
        logger.debug(
            "Registered intent %r -> provider %r",
            intent.intent_id,
            intent.planner_id,
        )

    def _is_retryable_error(self, exc: BaseException) -> bool:
        """Determine if an exception is retryable."""
        # Check for HTTP status code attribute
        status_code = getattr(exc, "status_code", None) or getattr(exc, "status", None)
        if isinstance(status_code, int) and status_code in self._retry_config.retryable_http_codes:
            return True
        # Check for common transient error types
        exc_name = type(exc).__name__
        if exc_name in (
            "ConnectionError",
            "TimeoutError",
            "ClientOSError",
            "ServerDisconnectedError",
        ):
            return True
        return False

    async def _dispatch_with_retry(
        self,
        intent_id: str,
        dispatch_fn: Any,  # noqa: ANN401 — callable
        operation_name: str,
    ) -> bool:
        """Execute dispatch_fn with automatic retry on transient errors.

        Returns True if dispatch succeeded, False otherwise.
        Raises RetryExhaustedError only if caller chooses to propagate.
        """
        planner_id = self._intent_map.get(intent_id)
        if planner_id is None:
            logger.warning(
                "%s: unknown intent_id %r — no provider to notify",
                operation_name,
                intent_id,
            )
            return False

        provider = self._registry.get(planner_id)
        if provider is None:
            logger.warning(
                "%s: provider %r not found in registry",
                operation_name,
                planner_id,
            )
            return False

        for attempt in range(self._retry_config.max_retries + 1):
            try:
                await dispatch_fn(provider)
                if attempt > 0:
                    logger.info(
                        "%s succeeded on attempt %d for intent %r",
                        operation_name,
                        attempt + 1,
                        intent_id,
                    )
                return True
            except Exception as exc:
                is_retryable = self._is_retryable_error(exc)

                if not is_retryable or attempt >= self._retry_config.max_retries:
                    logger.error(
                        "%s failed for intent %r: %s (attempt %d/%d, retryable=%s)",
                        operation_name,
                        intent_id,
                        exc,
                        attempt + 1,
                        self._retry_config.max_retries + 1,
                        is_retryable,
                    )
                    break

                delay = self._retry_config.compute_delay(attempt)
                logger.warning(
                    "%s transient error for intent %r, retrying in %.1fs (attempt %d/%d): %s",
                    operation_name,
                    intent_id,
                    delay,
                    attempt + 1,
                    self._retry_config.max_retries + 1,
                    exc,
                )
                await asyncio.sleep(delay)

        logger.error(
            "%s exhausted retries for intent %r after %d attempts",
            operation_name,
            intent_id,
            self._retry_config.max_retries + 1,
        )
        return False

    async def dispatch_decision(self, decision: AEROSDecision) -> None:
        """Forward a governance decision to the provider with automatic retry."""
        success = await self._dispatch_with_retry(
            decision.intent_id,
            lambda provider: provider.receive_decision(decision),
            "dispatch_decision",
        )
        if success:
            logger.debug(
                "Dispatched decision %r for intent %r",
                decision.decision_id,
                decision.intent_id,
            )

    async def dispatch_trace(self, trace: TraceReport) -> None:
        """Forward an execution trace report with automatic retry."""
        success = await self._dispatch_with_retry(
            trace.intent_id,
            lambda provider: provider.receive_trace(trace),
            "dispatch_trace",
        )
        if success:
            logger.debug(
                "Dispatched trace %r for intent %r",
                trace.trace_id,
                trace.intent_id,
            )

    def cleanup_intent(self, intent_id: str) -> None:
        """Remove an intent from tracking after it has been fully processed."""
        removed = self._intent_map.pop(intent_id, None)
        if removed is not None:
            logger.debug("Cleaned up tracking for intent %r", intent_id)
        else:
            logger.debug(
                "cleanup_intent: intent %r was not tracked (already removed?)",
                intent_id,
            )

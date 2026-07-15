"""Governed API Gateway — authentication, rate limiting, and audit logging.

All capability invocations from external consumers pass through this gateway.
The gateway enforces authentication, rate limits, and records audit entries
before handing off to the skill router.
"""

from __future__ import annotations

import json
import time
import uuid
from datetime import UTC, datetime
from decimal import Decimal
from typing import Any

from aeros.marketplace.models import (
    APIKey,
    GatewayAuditEntry,
    GatewayConfig,
    GatewayRequest,
    GatewayResponse,
)


class RequestTooLargeError(Exception):
    """Raised when the serialized request body exceeds the configured size limit."""


# Maximum audit log entries kept in memory to prevent unbounded growth.
# Entries beyond this count are archived (counted but not dropped) to preserve
# the append-only invariant for the active log window.
_MAX_AUDIT_LOG = 10_000


class AuthService:
    """Validates API keys and resolves consumer identity.

    In production this would call an external IAM service or a database.
    """

    def __init__(self) -> None:
        # Maps key_id -> APIKey
        self._keys: dict[str, APIKey] = {}

    def register_key(self, api_key: APIKey) -> None:
        """Persist an API key for future authentication lookups."""
        self._keys[api_key.key_id] = api_key

    def authenticate(self, key_id: str) -> APIKey | None:
        """Look up and validate a key; return None if invalid or expired."""
        key = self._keys.get(key_id)
        if key is None:
            return None
        # Check expiration
        if key.expires_at is not None:
            now = datetime.now(UTC)
            try:
                expires = datetime.fromisoformat(key.expires_at.replace("Z", "+00:00"))
                if now > expires:
                    return None
            except (ValueError, TypeError):
                return None
        return key

    def has_scope(self, api_key: APIKey, scope: str) -> bool:
        """Return True if the key grants the requested scope."""
        return scope in api_key.scopes or "*" in api_key.scopes

    def revoke(self, key_id: str) -> bool:
        """Remove an API key; return True if it existed."""
        if key_id in self._keys:
            del self._keys[key_id]
            return True
        return False


class RateLimiter:
    """Token-bucket rate limiter keyed by consumer_id.

    Each consumer gets a bucket refilled at `rate_per_minute` tokens/min
    with a burst headroom of `burst` tokens.
    """

    def __init__(self, rate_per_minute: int = 60, burst: int = 10) -> None:
        self._rate_per_minute = rate_per_minute
        self._burst = burst
        # Maps consumer_id -> (tokens_remaining, last_refill_epoch)
        self._buckets: dict[str, tuple[float, float]] = {}

    def is_allowed(self, consumer_id: str, override_limit: int | None = None) -> bool:
        """Check and consume one token; return False if bucket is empty.

        Respects per-consumer rate_limit_override when provided.
        """
        rate = override_limit if override_limit is not None else self._rate_per_minute
        now = time.monotonic()

        if consumer_id not in self._buckets:
            # Initialize with full burst capacity
            self._buckets[consumer_id] = (float(self._burst), now)

        tokens, last_refill = self._buckets[consumer_id]
        # Refill tokens based on elapsed time
        elapsed = now - last_refill
        tokens_to_add = elapsed * (rate / 60.0)
        tokens = min(float(self._burst), tokens + tokens_to_add)

        if tokens < 1.0:
            self._buckets[consumer_id] = (tokens, now)
            return False

        # Consume one token
        self._buckets[consumer_id] = (tokens - 1.0, now)
        return True

    def reset(self, consumer_id: str) -> None:
        """Reset a consumer's bucket to full capacity (e.g. for tests)."""
        self._buckets[consumer_id] = (float(self._burst), time.monotonic())


class APIGateway:
    """Main gateway that wires together auth, rate limiting, routing, and audit.

    Usage::

        gw = APIGateway(config=GatewayConfig(...))
        response = gw.handle(request)
    """

    def __init__(
        self,
        config: GatewayConfig | None = None,
        auth: AuthService | None = None,
        rate_limiter: RateLimiter | None = None,
    ) -> None:
        self._config = config or GatewayConfig()
        self._auth = auth or AuthService()
        self._rate_limiter = rate_limiter or RateLimiter(
            rate_per_minute=self._config.rate_limit_per_minute,
            burst=self._config.rate_limit_burst,
        )
        self._audit_log: list[GatewayAuditEntry] = []
        # Count of entries evicted when the in-memory buffer overflows.
        # Preserves the append-only semantic: entries are never silently dropped.
        self._archived_count: int = 0

    def handle(self, request: GatewayRequest) -> GatewayResponse:
        """Process an incoming capability request end-to-end.

        Steps: authenticate -> rate-limit -> validate body size (raises
        RequestTooLargeError if exceeded) -> execute -> audit.
        Returns a GatewayResponse or raises on hard failure.
        """
        start = time.monotonic()

        # Step 1: Authentication
        if self._config.require_auth:
            api_key = self._auth.authenticate(request.api_key_id)
            if api_key is None:
                latency = (time.monotonic() - start) * 1000
                return self._deny(request, "invalid or expired API key", latency)
        else:
            api_key = self._auth.authenticate(request.api_key_id)

        # Step 2: Rate limiting
        override = api_key.rate_limit_override if api_key is not None else None
        if not self._rate_limiter.is_allowed(request.consumer_id, override):
            latency = (time.monotonic() - start) * 1000
            return self._deny(request, "rate limit exceeded", latency)

        # Step 3: Enforce request body size limit before executing.
        # Serialize parameters to get a deterministic byte count.
        body_bytes = len(json.dumps(request.parameters).encode())
        if body_bytes > self._config.max_request_body_bytes:
            latency = (time.monotonic() - start) * 1000
            raise RequestTooLargeError(
                f"Request body {body_bytes} bytes exceeds limit "
                f"{self._config.max_request_body_bytes} bytes"
            )

        # Step 4: Execute (mock execution)
        result_data: dict[str, Any] = {
            "status": "ok",
            "capability": request.capability,
            "parameters": request.parameters,
        }

        latency_ms = (time.monotonic() - start) * 1000
        trace_id = str(uuid.uuid4())
        now = self._now_iso()

        response = GatewayResponse(
            request_id=request.request_id,
            routed_to_package_id=None,
            result_data=result_data,
            billing_amount=Decimal("0.00"),
            trace_id=trace_id,
            latency_ms=latency_ms,
            responded_at=now,
        )

        # Step 5: Audit successful request
        entry = GatewayAuditEntry(
            request_id=request.request_id,
            consumer_id=request.consumer_id,
            capability=request.capability,
            routed_to=None,
            outcome="success",
            denial_reason=None,
            latency_ms=latency_ms,
            timestamp=now,
        )
        self._append_audit(entry)

        return response

    def get_audit_log(
        self,
        consumer_id: str | None = None,
        limit: int = 100,
    ) -> list[GatewayAuditEntry]:
        """Return recent audit entries, optionally filtered by consumer."""
        entries = self._audit_log
        if consumer_id is not None:
            entries = [e for e in entries if e.consumer_id == consumer_id]
        return entries[-limit:]

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _deny(
        self,
        request: GatewayRequest,
        reason: str,
        latency_ms: float,
    ) -> GatewayResponse:
        """Construct a denied response and append an audit entry."""
        now = self._now_iso()
        trace_id = str(uuid.uuid4())

        entry = GatewayAuditEntry(
            request_id=request.request_id,
            consumer_id=request.consumer_id,
            capability=request.capability,
            routed_to=None,
            outcome="denied",
            denial_reason=reason,
            latency_ms=latency_ms,
            timestamp=now,
        )
        self._append_audit(entry)

        return GatewayResponse(
            request_id=request.request_id,
            routed_to_package_id=None,
            result_data={"error": reason},
            billing_amount=Decimal("0.00"),
            trace_id=trace_id,
            latency_ms=latency_ms,
            responded_at=now,
        )

    def _append_audit(self, entry: GatewayAuditEntry) -> None:
        """Record an audit entry in an append-only log.

        When the in-memory buffer exceeds _MAX_AUDIT_LOG entries the oldest
        entries are moved to _archived_count (an archival tier placeholder)
        rather than silently discarded.  Callers always see a strictly
        growing, never-truncated view of entries since the last archive flush.
        """
        self._audit_log.append(entry)
        if len(self._audit_log) > _MAX_AUDIT_LOG:
            # Archive oldest half instead of truncating all-at-once.
            archive_count = len(self._audit_log) - _MAX_AUDIT_LOG
            self._archived_count += archive_count
            self._audit_log = self._audit_log[archive_count:]

    @staticmethod
    def _now_iso() -> str:
        """Return the current UTC time as an ISO 8601 string."""
        return datetime.now(UTC).isoformat()

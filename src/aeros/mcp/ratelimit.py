"""Per-client / per-second rate limiter for the AEROS MCP server.

This is the flooding-pre-admission defence. This module ships the
data-structure + public surface that server.py wires to.

Two caps:
    * ``max_concurrent_clients`` — connection-level cap (streamable-http
      only; stdio is one-process-per-client by construction).
    * ``calls_per_second`` — token-bucket per-client cap on tool
      invocations.

Both raise ``McpProtocolError`` with code ``-32003 rate_limited`` and
an optional ``retry_after_s`` payload so well-behaved LLM clients can
back off instead of pounding.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from threading import Lock

from aeros.mcp.errors import McpProtocolError, rate_limited


@dataclass(frozen=True)
class RateLimitConfig:
    """Bounds for one MCP server instance."""

    max_concurrent_clients: int = 8
    """How many distinct client connections may hold the server at once.

    stdio servers are one-process-per-client; the cap matters only for
    streamable-http preview transport. Set to 0 to disable.
    """

    calls_per_second: float = 8.0
    """Maximum sustained tool-call rate per client.

    Token-bucket capacity matches this number so a brief burst is
    allowed but a sustained flood is rejected. Set to 0 to disable.
    """

    burst: int = 16
    """Token-bucket size (transient burst the server tolerates)."""


@dataclass
class _ClientBucket:
    """Per-client token bucket. Mutated under the parent lock."""

    tokens: float
    last_refill: float
    last_seen: float = 0.0


@dataclass
class RateLimiter:
    """Thread-safe rate limiter shared by all tool calls.

    Tools call ``charge(client_id)`` at entry; the limiter either
    returns silently (a token was available) or raises
    ``McpProtocolError(-32003)`` with an optional ``retry_after_s``.

    Connection-level admission goes through ``acquire_client`` /
    ``release_client`` so the streamable-http transport can refuse
    a new connection before any tool runs.
    """

    config: RateLimitConfig = field(default_factory=RateLimitConfig)
    _buckets: dict[str, _ClientBucket] = field(default_factory=dict)
    _active_clients: set[str] = field(default_factory=set)
    _lock: Lock = field(default_factory=Lock)

    def acquire_client(self, client_id: str) -> None:
        """Admit a new client connection or refuse it.

        stdio transport may skip this (one-process-per-client). For
        streamable-http, the server calls this at handshake.
        """
        with self._lock:
            if self.config.max_concurrent_clients <= 0:
                # Cap disabled; just record so release_client stays consistent.
                self._active_clients.add(client_id)
                return
            if client_id in self._active_clients:
                # Idempotent — same client reconnecting under a single id.
                return
            if len(self._active_clients) >= self.config.max_concurrent_clients:
                raise rate_limited(
                    "concurrent client cap reached "
                    f"({len(self._active_clients)}/{self.config.max_concurrent_clients})",
                )
            self._active_clients.add(client_id)

    def release_client(self, client_id: str) -> None:
        """Mark a client disconnected. Idempotent."""
        with self._lock:
            self._active_clients.discard(client_id)
            self._buckets.pop(client_id, None)

    def charge(self, client_id: str = "default") -> None:
        """Subtract one token from ``client_id``'s bucket.

        Raises ``McpProtocolError(-32003)`` when the bucket is empty.
        Refills at ``config.calls_per_second`` tokens/sec.
        """
        if self.config.calls_per_second <= 0:
            return
        now = time.monotonic()
        with self._lock:
            bucket = self._buckets.get(client_id)
            if bucket is None:
                bucket = _ClientBucket(
                    tokens=float(self.config.burst),
                    last_refill=now,
                )
                self._buckets[client_id] = bucket
            elapsed = max(0.0, now - bucket.last_refill)
            bucket.tokens = min(
                float(self.config.burst),
                bucket.tokens + elapsed * self.config.calls_per_second,
            )
            bucket.last_refill = now
            bucket.last_seen = now
            if bucket.tokens >= 1.0:
                bucket.tokens -= 1.0
                return
            shortfall = 1.0 - bucket.tokens
            retry_after = shortfall / self.config.calls_per_second
        raise rate_limited(
            f"per-second tool-call cap exceeded (limit={self.config.calls_per_second}/s)",
            retry_after_s=round(retry_after, 3),
        )

    def snapshot(self) -> dict[str, object]:
        """Test helper: capture the limiter's observable state."""
        with self._lock:
            return {
                "active_clients": sorted(self._active_clients),
                "buckets": {
                    cid: {"tokens": round(b.tokens, 3), "last_refill": b.last_refill}
                    for cid, b in self._buckets.items()
                },
            }


__all__ = ["McpProtocolError", "RateLimitConfig", "RateLimiter"]

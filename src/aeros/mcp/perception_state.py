"""Perception handle registry (the stale-handle defence).

Holds the ``object_id`` ↔ pose binding between
``aeros_perception_locate`` (which mints handles) and
``aeros_manipulation_{grasp,place}`` (which dispatch against them).

Each handle carries:

* ``object_id`` — uuid minted at locate-time.
* ``pose`` — `(x, y, z)` from the bridge's perception response.
* ``object_class`` — the validated class the locate call resolved against.
* ``expires_at`` — wall-clock UTC for TTL check.
* ``perception_epoch`` — server-instance counter; bumped on
  :meth:`PerceptionState.scene_reset` (and at construction so handles
  minted before the server started are dead by definition).

The registry lives in the MCP server process — the bridge boundary
stays HTTP-only, preserving the identity-hash invariant. The bridge owns the *fact*
that a scene reset happened (an operator-override audit row); the
MCP server reflects that into its epoch counter. The stale-handle
test exercises both TTL expiry and epoch bump.
"""

from __future__ import annotations

import time
import uuid
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from threading import Lock

DEFAULT_TTL_SECONDS = 30.0


@dataclass(frozen=True)
class PerceptionHandle:
    """Immutable record of one locate result."""

    object_id: str
    object_class: str
    pose: tuple[float, float, float]
    confidence: float
    issued_at: float
    """Monotonic timestamp at issuance (for TTL comparisons)."""

    expires_at: float
    """Monotonic timestamp when the handle becomes stale."""

    perception_epoch: int

    @property
    def expires_at_utc(self) -> str:
        """ISO-8601 UTC string for the envelope's ``expires_at`` field."""
        # Convert monotonic clock distance to a wall-clock guess. The
        # caller cares about the *human-readable* expiry; the actual TTL
        # check uses ``expires_at`` (monotonic) so wall-clock drift can't
        # tilt the gate.
        remaining = self.expires_at - time.monotonic()
        return (datetime.now(UTC) + timedelta(seconds=remaining)).isoformat()


@dataclass
class PerceptionState:
    """Thread-safe in-process perception-handle registry."""

    ttl_seconds: float = DEFAULT_TTL_SECONDS
    perception_epoch: int = 1
    _handles: dict[str, PerceptionHandle] = field(default_factory=dict)
    _lock: Lock = field(default_factory=Lock)

    def issue(
        self,
        *,
        object_class: str,
        pose: tuple[float, float, float],
        confidence: float,
    ) -> PerceptionHandle:
        """Mint a fresh handle for a perception result."""
        now = time.monotonic()
        with self._lock:
            handle = PerceptionHandle(
                object_id=str(uuid.uuid4()),
                object_class=object_class,
                pose=pose,
                confidence=confidence,
                issued_at=now,
                expires_at=now + self.ttl_seconds,
                perception_epoch=self.perception_epoch,
            )
            self._handles[handle.object_id] = handle
            self._prune_locked(now)
            return handle

    def lookup(self, object_id: str) -> tuple[PerceptionHandle | None, str | None]:
        """Resolve ``object_id`` to a live handle.

        Returns ``(handle, None)`` on hit, ``(None, cause)`` on miss
        where ``cause`` is one of:

            * ``"unknown_object_handle"`` — id was never minted (or
              already evicted by prune).
            * ``"stale_object_handle"`` — id was minted but the TTL
              has expired OR the perception_epoch has bumped since
              issuance (scene reset invalidates the binding).
        """
        now = time.monotonic()
        with self._lock:
            handle = self._handles.get(object_id)
            if handle is None:
                return None, "unknown_object_handle"
            if handle.expires_at <= now:
                # TTL expired — drop the handle so subsequent calls see
                # ``unknown_object_handle`` and the registry doesn't grow
                # without bound.
                self._handles.pop(object_id, None)
                return None, "stale_object_handle"
            if handle.perception_epoch != self.perception_epoch:
                # Scene reset invalidated this handle.
                self._handles.pop(object_id, None)
                return None, "stale_object_handle"
            return handle, None

    def scene_reset(self) -> int:
        """Bump ``perception_epoch`` and drop every outstanding handle.

        Returns the new epoch. Called by:
        * test fixtures that want a deterministic "scene changed" path
          for the stale-handle regression.
        * the audit-chain watcher (future) when an operator-override
          ``emergency_stop`` event is observed.
        """
        with self._lock:
            self.perception_epoch += 1
            self._handles.clear()
            return self.perception_epoch

    def snapshot(self) -> dict[str, object]:
        """Read-only view of the registry; used by tests + audit redaction."""
        with self._lock:
            return {
                "perception_epoch": self.perception_epoch,
                "ttl_seconds": self.ttl_seconds,
                "active_handles": sorted(self._handles.keys()),
            }

    def _prune_locked(self, now: float) -> None:
        """Drop expired handles under the lock. Called from ``issue``.

        Strict ``<`` so a freshly-minted handle (whose ``expires_at``
        equals ``now`` when ``ttl_seconds=0``, e.g. test fixtures) is
        not evicted before the caller observes it. The lookup path
        uses ``<= now`` so the same handle is reported as stale on the
        next dispatch.

        Bounded by ``ttl_seconds`` and the rate-limit's calls-per-second,
        so the registry size is O(rate × TTL); no separate cap needed.
        """
        expired = [oid for oid, h in self._handles.items() if h.expires_at < now]
        for oid in expired:
            self._handles.pop(oid, None)


__all__ = [
    "DEFAULT_TTL_SECONDS",
    "PerceptionHandle",
    "PerceptionState",
]

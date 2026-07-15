"""RecoveryBridge — handles execution failures with 4-level escalation.

Recovery strategy (L1 → L4):
  L1: auto-retry the same skill (up to max_l1_retries, default 1).
  L2: re-plan — select a different skill or change parameters.
  L3: peer/fleet takeover — delegate to another node.
  L4: human escalation — require manual override.

The original 2-level handle_failure() is preserved for backward compatibility.
New handle_failure_leveled() exposes the full 4-level strategy with per-level
trace events and a recovery_level field on RecoveryResult.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime

from pydantic import BaseModel

from bridge.schemas.aeros_decision import ExecutionTraceEvent

logger = logging.getLogger(__name__)

_LEVEL_ORDER = ("L1", "L2", "L3", "L4")


def _now() -> str:
    """Return current UTC time as ISO-8601 string."""
    return datetime.now(UTC).isoformat()


def _recovery_event(
    event_type: str, message: str, metadata: dict[str, str] | None = None
) -> ExecutionTraceEvent:
    """Build a recovery-stage trace event."""
    return ExecutionTraceEvent(
        timestamp=_now(),
        stage="recovery",
        event_type=event_type,  # type: ignore[arg-type]
        message=message,
        metadata=metadata or {},
    )


def _override_event(message: str, metadata: dict[str, str] | None = None) -> ExecutionTraceEvent:
    """Build an override-stage trace event for human actions."""
    return ExecutionTraceEvent(
        timestamp=_now(),
        stage="override",
        event_type="human_action",
        message=message,
        metadata=metadata or {},
    )


class RecoveryResult(BaseModel):
    """Result of a failure recovery attempt."""

    retried: bool = False
    action: str = ""  # "retry" | "require_human_override"
    trace: list[ExecutionTraceEvent] = []
    recovery_level: str = ""  # "L1" | "L2" | "L3" | "L4" (empty for legacy handle_failure)


class OverrideResult(BaseModel):
    """Result of processing a human override action."""

    accepted: bool
    message: str


_VALID_OVERRIDE_ACTIONS = frozenset({"approve", "abort", "retry"})

# Default maximum L1 retries before escalating to L2.
_DEFAULT_MAX_L1_RETRIES = 1


class RecoveryBridge:
    """Handles post-failure recovery with 4-level escalation (L1 → L4).

    Level semantics:
      L1 — auto-retry the same skill (up to max_l1_retries).
      L2 — re-plan: pick a different skill or change parameters.
      L3 — peer/fleet takeover: delegate execution to another node.
      L4 — human escalation: require manual override (final fallback).

    retry_count tracks how many recovery attempts have already been made
    at the *current* level.  current_level indicates which level the
    caller is starting from; the method decides whether to stay at that
    level or escalate.

    The original 2-level handle_failure() is preserved for backward
    compatibility; legacy 2-level path is preserved inline.
    """

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    async def handle_failure(
        self,
        execution_id: str,
        failure_reason: str,
        retry_count: int = 0,
    ) -> RecoveryResult:
        """Legacy 2-level interface (backward compatible).

        First failure (retry_count=0): automatically schedule a retry (L1).
        Subsequent failures: escalate directly to human review (L4).

        This skips L2 (re-plan) and L3 (peer takeover) to preserve the
        original 2-level contract. Use handle_failure_leveled() for the
        full 4-level escalation ladder.
        """
        metadata = {
            "execution_id": execution_id,
            "retry_count": str(retry_count),
        }

        if retry_count < 1:
            logger.info("execution_id=%s recovery=L1/retry reason=%s", execution_id, failure_reason)
            return RecoveryResult(
                retried=True,
                action="retry",
                recovery_level="L1",
                trace=[
                    _recovery_event(
                        "warn",
                        f"Execution {execution_id} failed: {failure_reason}. Scheduling retry.",
                        metadata=metadata,
                    ),
                    _recovery_event(
                        "info",
                        f"Retry scheduled for execution_id={execution_id}",
                        metadata=metadata,
                    ),
                ],
            )

        logger.warning(
            "execution_id=%s recovery=L4/human-escalation reason=%s",
            execution_id,
            failure_reason,
        )
        return RecoveryResult(
            retried=False,
            action="require_human_override",
            recovery_level="L4",
            trace=[
                _recovery_event(
                    "error",
                    f"Execution {execution_id} failed again: {failure_reason}. Escalating to human.",
                    metadata=metadata,
                ),
                _recovery_event(
                    "warn",
                    "Human override required before execution can proceed.",
                    metadata=metadata,
                ),
            ],
        )

    async def handle_failure_leveled(
        self,
        execution_id: str,
        failure_reason: str,
        retry_count: int = 0,
        current_level: str = "L1",
        max_l1_retries: int = _DEFAULT_MAX_L1_RETRIES,
        skip_levels: int = 0,
    ) -> RecoveryResult:
        """Decide recovery strategy using a 4-level escalation policy.

        Parameters
        ----------
        execution_id
            Identifier of the failed execution.
        failure_reason
            Human-readable description of the failure.
        retry_count
            Number of retries already attempted at *current_level*.
        current_level
            The level at which the caller enters the escalation ladder.
            One of "L1", "L2", "L3", "L4".
        max_l1_retries
            Maximum L1 retries before escalating to L2.
        skip_levels
            If >0, immediately jump that many levels up the ladder.
            e.g. current_level="L1", skip_levels=2 → land on L3.
            Capped at L4 (human escalation).

        Returns
        -------
        RecoveryResult with recovery_level set to the chosen level.
        """
        # Resolve the effective level after applying skip_levels.
        level_order = ["L1", "L2", "L3", "L4"]
        if current_level not in level_order:
            current_level = "L1"
        idx = level_order.index(current_level)
        idx = min(idx + max(0, skip_levels), len(level_order) - 1)
        effective_level = level_order[idx]

        metadata = {
            "execution_id": execution_id,
            "retry_count": str(retry_count),
            "current_level": current_level,
            "effective_level": effective_level,
        }

        # ---- L1: auto-retry ----
        if effective_level == "L1" and retry_count < max_l1_retries:
            logger.info(
                "execution_id=%s recovery=L1/retry reason=%s",
                execution_id,
                failure_reason,
            )
            return RecoveryResult(
                retried=True,
                action="retry",
                recovery_level="L1",
                trace=[
                    _recovery_event(
                        "warn",
                        f"Execution {execution_id} failed: {failure_reason}. "
                        f"Scheduling L1 retry (attempt {retry_count + 1}/{max_l1_retries}).",
                        metadata={**metadata, "recovery_level": "L1"},
                    ),
                    _recovery_event(
                        "info",
                        f"L1 retry scheduled for execution_id={execution_id}",
                        metadata={**metadata, "recovery_level": "L1"},
                    ),
                ],
            )

        # ---- L2: re-plan ----
        if effective_level in ("L1", "L2") and effective_level != "L3" and effective_level != "L4":
            # L1 exhausted or entering at L2 → escalate to L2 (re-plan)
            if effective_level == "L2" or (effective_level == "L1" and retry_count >= max_l1_retries):
                logger.info(
                    "execution_id=%s recovery=L2/re-plan reason=%s",
                    execution_id,
                    failure_reason,
                )
                return RecoveryResult(
                    retried=True,
                    action="replan",
                    recovery_level="L2",
                    trace=[
                        _recovery_event(
                            "warn",
                            f"Execution {execution_id}: L1 retries exhausted "
                            f"({retry_count}/{max_l1_retries}). Escalating to L2 (re-plan).",
                            metadata={**metadata, "recovery_level": "L2"},
                        ),
                        _recovery_event(
                            "info",
                            f"L2 re-plan scheduled for execution_id={execution_id}",
                            metadata={**metadata, "recovery_level": "L2"},
                        ),
                    ],
                )

        # ---- L3: peer/fleet takeover ----
        if effective_level in ("L1", "L2", "L3") and effective_level != "L4":
            logger.info(
                "execution_id=%s recovery=L3/peer-takeover reason=%s",
                execution_id,
                failure_reason,
            )
            return RecoveryResult(
                retried=True,
                action="peer_takeover",
                recovery_level="L3",
                trace=[
                    _recovery_event(
                        "warn",
                        f"Execution {execution_id}: L2 re-plan did not resolve. "
                        f"Escalating to L3 (peer/fleet takeover).",
                        metadata={**metadata, "recovery_level": "L3"},
                    ),
                    _recovery_event(
                        "info",
                        f"L3 peer takeover scheduled for execution_id={execution_id}",
                        metadata={**metadata, "recovery_level": "L3"},
                    ),
                ],
            )

        # ---- L4: human escalation (final fallback) ----
        logger.warning(
            "execution_id=%s recovery=L4/human-escalation reason=%s",
            execution_id,
            failure_reason,
        )
        return RecoveryResult(
            retried=False,
            action="require_human_override",
            recovery_level="L4",
            trace=[
                _recovery_event(
                    "error",
                    f"Execution {execution_id}: all automatic recovery levels exhausted. "
                    f"Escalating to L4 (human override required).",
                    metadata={**metadata, "recovery_level": "L4"},
                ),
                _recovery_event(
                    "warn",
                    "L4 human override required before execution can proceed.",
                    metadata={**metadata, "recovery_level": "L4"},
                ),
            ],
        )

    async def apply_override(self, execution_id: str, action: str) -> OverrideResult:
        """Process a human override action (approve/abort/retry).

        All known actions are accepted; unknown actions are rejected.
        """
        if action not in _VALID_OVERRIDE_ACTIONS:
            return OverrideResult(
                accepted=False,
                message=f"Unknown override action '{action}'. Valid: {sorted(_VALID_OVERRIDE_ACTIONS)}",
            )

        logger.info("execution_id=%s human override action=%s", execution_id, action)
        return OverrideResult(
            accepted=True,
            message=f"Override '{action}' applied to execution_id={execution_id}",
        )


@dataclass
class EscalationState:
    """Per-recovery-key escalation state, persisted across failures.

    A recovery key is stable across re-submissions of the *same* intent
    (we key on ``intent_id``), so successive ECM failures of that intent
    climb the L1 → L4 ladder instead of each restarting at L1.

    ``current_level`` / ``retry_count`` are what the NEXT failure feeds into
    :meth:`RecoveryBridge.handle_failure_leveled`. ``awaiting_override`` is the
    L4 hard-block latch: once set, no further execution of this key is allowed
    until a human ``apply_override(approve)`` clears it.
    """

    current_level: str = "L1"
    retry_count: int = 0
    awaiting_override: bool = False
    last_execution_id: str = ""
    history: list[str] = field(default_factory=list)

    def to_record(self) -> dict[str, str | int | bool | list[str]]:
        """Serialise for durable mirroring into the execution store."""
        return {
            "kind": "recovery_state",
            "current_level": self.current_level,
            "retry_count": self.retry_count,
            "awaiting_override": self.awaiting_override,
            "last_execution_id": self.last_execution_id,
            "history": list(self.history),
        }


class RecoveryOrchestrator:
    """Drives 4-level escalation across repeated failures of the same intent.

    Unlike :meth:`RecoveryBridge.handle_failure_leveled` (which is stateless and
    decides a single level from the inputs it is handed), the orchestrator owns
    the per-key ``current_level`` + ``retry_count`` so that the *N*-th failure of
    one intent lands one rung higher than the (*N*-1)-th. Reaching L4 latches an
    ``awaiting_override`` hard block: :meth:`is_blocked` then returns True until
    :meth:`approve_override` records a validated human approval.

    State lives in-memory (source of truth for the running process) and is
    mirrored through the optional ``persist`` hook so the live execution store
    holds a durable, inspectable copy.
    """

    def __init__(
        self,
        bridge: RecoveryBridge,
        *,
        max_l1_retries: int = _DEFAULT_MAX_L1_RETRIES,
        persist: Callable[[str, dict[str, str | int | bool | list[str]] | None], None]
        | None = None,
    ) -> None:
        self._bridge = bridge
        self._max_l1_retries = max_l1_retries
        self._persist = persist
        self._state: dict[str, EscalationState] = {}

    # ------------------------------------------------------------------
    # Inspection
    # ------------------------------------------------------------------

    def is_blocked(self, recovery_key: str) -> bool:
        """Return True if *recovery_key* is L4-blocked awaiting human override."""
        st = self._state.get(recovery_key)
        return bool(st and st.awaiting_override)

    def snapshot(self, recovery_key: str) -> EscalationState | None:
        """Return the current escalation state for *recovery_key* (or None)."""
        return self._state.get(recovery_key)

    # ------------------------------------------------------------------
    # Failure handling
    # ------------------------------------------------------------------

    async def on_failure(
        self, recovery_key: str, execution_id: str, failure_reason: str
    ) -> RecoveryResult:
        """Record a failure for *recovery_key* and return the recovery decision.

        Advances the persisted escalation state so the next failure of the same
        key climbs one level. Once L4 is reached the key is latched
        ``awaiting_override`` and stays there until :meth:`approve_override`.
        """
        st = self._state.setdefault(recovery_key, EscalationState())

        # Already at the L4 hard block: never re-run automatic recovery, never
        # silently continue — re-assert the human-override requirement.
        if st.awaiting_override:
            return RecoveryResult(
                retried=False,
                action="require_human_override",
                recovery_level="L4",
                trace=[
                    _recovery_event(
                        "error",
                        f"Execution {execution_id}: recovery key already at L4. "
                        f"Human override still required before execution can proceed.",
                        metadata={
                            "execution_id": execution_id,
                            "recovery_key": recovery_key,
                            "recovery_level": "L4",
                        },
                    ),
                ],
            )

        result = await self._bridge.handle_failure_leveled(
            execution_id,
            failure_reason,
            retry_count=st.retry_count,
            current_level=st.current_level,
            max_l1_retries=self._max_l1_retries,
        )

        st.last_execution_id = execution_id
        st.history.append(result.recovery_level)
        self._advance(st, result.recovery_level)
        self._save(recovery_key, st)
        return result

    def _advance(self, st: EscalationState, level_reached: str) -> None:
        """Move *st* to the level the NEXT failure of this key should land on."""
        if level_reached == "L1":
            st.retry_count += 1
            if st.retry_count >= self._max_l1_retries:
                st.current_level = "L2"
                st.retry_count = 0
        elif level_reached == "L2":
            st.current_level = "L3"
            st.retry_count = 0
        elif level_reached == "L3":
            st.current_level = "L4"
            st.retry_count = 0
        else:  # L4 — latch the hard block; do not auto-continue past here.
            st.current_level = "L4"
            st.awaiting_override = True

    # ------------------------------------------------------------------
    # Human override (clears the L4 hard block)
    # ------------------------------------------------------------------

    def approve_override(self, recovery_key: str) -> bool:
        """Clear the L4 block for *recovery_key* after a validated approval.

        Returns True if a block existed and was cleared, False otherwise.
        Resets escalation so a subsequently re-submitted intent starts fresh.
        """
        st = self._state.get(recovery_key)
        if st is None or not st.awaiting_override:
            return False
        del self._state[recovery_key]
        self._save(recovery_key, None)
        logger.info("recovery_key=%s L4 hard block cleared by human override", recovery_key)
        return True

    def clear(self, recovery_key: str) -> None:
        """Drop escalation state for *recovery_key* (e.g. after a success)."""
        if self._state.pop(recovery_key, None) is not None:
            self._save(recovery_key, None)

    def _save(self, recovery_key: str, st: EscalationState | None) -> None:
        if self._persist is None:
            return
        self._persist(recovery_key, st.to_record() if st is not None else None)

"""RecoveryOrchestrator: multi-level failure recovery with pluggable strategies."""

from __future__ import annotations

import asyncio
import logging
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any

from aeros.governance.types import FailureEvent, RecoveryAction, RecoveryLevel

if TYPE_CHECKING:
    from aeros.governance.audit.logger import AuditLogger

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Result type
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RecoveryResult:
    """Outcome of a recovery attempt."""

    success: bool
    level_reached: RecoveryLevel
    actions_taken: tuple[RecoveryAction, ...] = ()
    duration: float = 0.0
    final_state: str = ""


# ---------------------------------------------------------------------------
# Strategy ABC
# ---------------------------------------------------------------------------


class RecoveryStrategy(ABC):
    """Abstract base class for recovery strategies."""

    @abstractmethod
    async def execute(self, failure: FailureEvent, context: dict[str, Any]) -> bool:
        """Attempt recovery. Returns True if successful."""
        ...


# ---------------------------------------------------------------------------
# Built-in strategies
# ---------------------------------------------------------------------------


class RetryStrategy(RecoveryStrategy):
    """Exponential backoff retry up to max_retries attempts."""

    def __init__(self, max_retries: int = 3, base_delay: float = 1.0) -> None:
        """Configure retry limits and initial backoff delay."""
        self._max_retries = max_retries
        self._base_delay = base_delay

    async def execute(self, failure: FailureEvent, context: dict[str, Any]) -> bool:
        """Return True (should retry) if attempt <= max_retries, else False."""
        if failure.attempt <= self._max_retries:
            delay = self._base_delay * (2 ** (failure.attempt - 1))
            logger.debug(
                "RetryStrategy: attempt %d/%d, backoff %.2fs",
                failure.attempt,
                self._max_retries,
                delay,
            )
            await asyncio.sleep(delay)
            return True
        logger.debug(
            "RetryStrategy: attempt %d exceeds max_retries %d, giving up",
            failure.attempt,
            self._max_retries,
        )
        return False


class FallbackStrategy(RecoveryStrategy):
    """Switch to a fallback ECM or degraded skill."""

    def __init__(self, fallback_skill: str = "") -> None:
        """Configure the fallback skill name to switch to."""
        self._fallback_skill = fallback_skill

    async def execute(self, failure: FailureEvent, context: dict[str, Any]) -> bool:
        """Set fallback_skill in context and return True if a fallback is available."""
        if self._fallback_skill:
            context["fallback_skill"] = self._fallback_skill
            logger.debug("FallbackStrategy: switching to %s", self._fallback_skill)
            return True
        logger.debug("FallbackStrategy: no fallback skill configured")
        return False


class DegradeStrategy(RecoveryStrategy):
    """Continue with reduced functionality (fleet escalation placeholder)."""

    async def execute(self, failure: FailureEvent, context: dict[str, Any]) -> bool:
        """Mark context as degraded and return True."""
        context["degraded"] = True
        logger.debug("DegradeStrategy: entering degraded mode for %s", failure.skill_name)
        return True


class SafeStopStrategy(RecoveryStrategy):
    """Stop the robot safely (human escalation)."""

    async def execute(self, failure: FailureEvent, context: dict[str, Any]) -> bool:
        """Mark context as stopped and return True (safe stop always succeeds)."""
        context["stopped"] = True
        logger.warning(
            "SafeStopStrategy: safe stop triggered for %s — human escalation required",
            failure.skill_name,
        )
        return True


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RecoveryConfig:
    """Pairs a recovery level with its strategy and execution limits.

    ``max_retries`` controls how many *additional* attempts the orchestrator will
    make if the strategy returns False (0 = no retry, only one attempt per level).
    Note that strategies such as ``RetryStrategy`` manage their own internal
    retry loops; ``max_retries`` here is the *orchestrator-level* safety net on
    top of that.
    """

    level: RecoveryLevel
    strategy: RecoveryStrategy
    max_retries: int = 0
    timeout_seconds: float = 30.0


# ---------------------------------------------------------------------------
# Orchestrator
# ---------------------------------------------------------------------------

_DEFAULT_CONFIGS: tuple[RecoveryConfig, ...] = (
    RecoveryConfig(level=RecoveryLevel.LOCAL_RETRY, strategy=RetryStrategy(max_retries=3)),
    RecoveryConfig(level=RecoveryLevel.PEER_RECOVERY, strategy=FallbackStrategy()),
    RecoveryConfig(level=RecoveryLevel.FLEET_ESCALATION, strategy=DegradeStrategy()),
    RecoveryConfig(level=RecoveryLevel.HUMAN_ESCALATION, strategy=SafeStopStrategy()),
)


def _now_iso() -> str:
    """Return current UTC time as ISO 8601 string."""
    return datetime.now(tz=UTC).isoformat()


class RecoveryOrchestrator:
    """Orchestrates multi-level failure recovery using registered strategies.

    Levels are executed in monotonically ascending order (L1 → L4).
    Each level's success stops escalation.
    """

    def __init__(
        self,
        configs: list[RecoveryConfig] | None = None,
        audit_logger: AuditLogger | None = None,
    ) -> None:
        """Initialize with ordered recovery configs and optional audit logger."""
        if configs is not None:
            # Sort by level value to enforce monotonic order
            self._configs: tuple[RecoveryConfig, ...] = tuple(
                sorted(configs, key=lambda c: c.level.value)
            )
        else:
            self._configs = _DEFAULT_CONFIGS
        self._audit = audit_logger

    @property
    def config_count(self) -> int:
        """Number of recovery levels configured."""
        return len(self._configs)

    async def handle_failure(self, failure: FailureEvent) -> RecoveryResult:
        """Execute recovery levels in monotonically ascending order.

        L1 → if fails → L2 → if fails → L3 → if fails → L4.
        Never skips levels. Each level's success stops escalation.
        """
        actions: list[RecoveryAction] = []
        wall_start = time.monotonic()
        last_level = self._configs[-1].level if self._configs else RecoveryLevel.HUMAN_ESCALATION

        for config in self._configs:
            last_level = config.level
            ctx: dict[str, Any] = {}
            success = False

            # Respect config.max_retries: attempt the strategy up to max_retries+1 times
            # (first attempt + retries).  A value of 0 means a single attempt with no retry.
            for attempt_num in range(config.max_retries + 1):
                step_start = time.monotonic()
                try:
                    success = await asyncio.wait_for(
                        config.strategy.execute(failure, ctx),
                        timeout=config.timeout_seconds,
                    )
                except TimeoutError:
                    logger.error(
                        "Recovery level %s timed out after %.1fs (attempt %d/%d)",
                        config.level.name,
                        config.timeout_seconds,
                        attempt_num + 1,
                        config.max_retries + 1,
                    )
                    success = False

                step_duration = time.monotonic() - step_start
                action = RecoveryAction(
                    level=config.level,
                    strategy=type(config.strategy).__name__,
                    target=failure.skill_name,
                    success=success,
                    duration=step_duration,
                    timestamp=_now_iso(),
                )
                actions.append(action)

                if self._audit is not None:
                    await self._audit.log_recovery_action(action)

                logger.info(
                    "Recovery level %s attempt %d/%d: %s in %.3fs",
                    config.level.name,
                    attempt_num + 1,
                    config.max_retries + 1,
                    "success" if success else "failure",
                    step_duration,
                )

                if success:
                    break  # no need to retry within this level

            if success:
                return RecoveryResult(
                    success=True,
                    level_reached=config.level,
                    actions_taken=tuple(actions),
                    duration=time.monotonic() - wall_start,
                    final_state=ctx.get("stopped", False)
                    and "stopped"
                    or ctx.get("degraded", False)
                    and "degraded"
                    or ctx.get("fallback_skill", "")
                    and "fallback"
                    or "recovered",
                )

        # All levels exhausted without success
        return RecoveryResult(
            success=False,
            level_reached=last_level,
            actions_taken=tuple(actions),
            duration=time.monotonic() - wall_start,
            final_state="failed",
        )

"""Rollback orchestrator and automated monitor for ECM version upgrades.

RollbackOrchestrator performs the mechanical steps of reverting to a prior
version and recording the event. RollbackMonitor runs periodic health checks
and triggers automatic rollbacks when configurable conditions are met.
"""

from __future__ import annotations

import asyncio
import logging
import time
import uuid
from abc import ABC, abstractmethod
from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any

from aeros.evolution.registry import VersionRegistry
from aeros.evolution.types import (
    DeploymentMetrics,
    RollbackRecord,
    RollbackResult,
    RollbackTrigger,
    VersionStatus,
    emit_audit,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Rollback conditions
# ---------------------------------------------------------------------------


class RollbackCondition(ABC):
    """Abstract predicate evaluated by RollbackMonitor on each health check tick.

    Subclasses declare a *trigger* class attribute so the monitor can report
    which condition type caused the rollback.
    """

    # Subclasses override this to match their semantic trigger type.
    trigger: RollbackTrigger = RollbackTrigger.MANUAL

    @abstractmethod
    def evaluate(self, metrics: DeploymentMetrics) -> bool:
        """Return True if *metrics* indicate a rollback should be triggered."""


class PerformanceDegradationCondition(RollbackCondition):
    """Trigger rollback when success rate falls below an acceptable threshold.

    Uses an *error rate* framing: threshold is the maximum tolerable error rate.
    """

    trigger: RollbackTrigger = RollbackTrigger.AUTO_PERFORMANCE

    def __init__(self, success_rate_threshold: float = 0.05) -> None:
        # success_rate_threshold is the max tolerable *error* rate (5% by default).
        self._threshold = success_rate_threshold

    def evaluate(self, metrics: DeploymentMetrics) -> bool:
        """Return True when success_rate < (1 - error_threshold)."""
        return metrics.success_rate < (1.0 - self._threshold)


class PolicyViolationCondition(RollbackCondition):
    """Trigger rollback when policy violations exceed a configurable maximum."""

    trigger: RollbackTrigger = RollbackTrigger.AUTO_POLICY

    def __init__(self, max_violations: int = 0) -> None:
        self._max_violations = max_violations

    def evaluate(self, metrics: DeploymentMetrics) -> bool:
        """Return True when policy_violation_count exceeds the allowed maximum."""
        return metrics.policy_violation_count > self._max_violations


class BehavioralRegressionCondition(RollbackCondition):
    """Trigger rollback when behavioral regression rate is too high.

    Uses success_rate as a proxy for behavioral health.
    """

    trigger: RollbackTrigger = RollbackTrigger.AUTO_REGRESSION

    def __init__(self, regression_rate_threshold: float = 0.1) -> None:
        # regression_rate_threshold is the max tolerable *regression* rate.
        self._threshold = regression_rate_threshold

    def evaluate(self, metrics: DeploymentMetrics) -> bool:
        """Return True when success_rate < (1 - regression_threshold)."""
        return metrics.success_rate < (1.0 - self._threshold)


# ---------------------------------------------------------------------------
# Rollback orchestrator
# ---------------------------------------------------------------------------


class RollbackOrchestrator:
    """Execute rollbacks and maintain an immutable audit log of each event."""

    def __init__(self, registry: VersionRegistry, audit_logger: Any = None) -> None:
        """Wire up the registry for version lookups and the logger for audit events."""
        self._registry = registry
        self._audit_logger = audit_logger
        # In-memory audit log: list of RollbackRecord, newest first.
        self._history: list[RollbackRecord] = []

    async def rollback(
        self,
        ecm_id: str,
        target_version: str | None = None,
        reason: str = "",
        trigger: RollbackTrigger = RollbackTrigger.MANUAL,
    ) -> RollbackResult:
        """Revert *ecm_id* to *target_version* (or the previous published version).

        Steps:
        1. Find current PUBLISHED version.
        2. Resolve the target version.
        3. Deprecate the current version.
        4. Re-activate the target version by registering a fresh DRAFT→PUBLISHED chain.
        5. Record the audit entry and return a RollbackResult.
        """
        start = time.monotonic()

        # Step 1: Find current PUBLISHED version.
        current = await self._registry.get_latest_published(ecm_id)
        if not current:
            return RollbackResult(success=False, error="No published version found")

        # Step 2: Resolve target version.
        if target_version is not None:
            target = await self._registry.get(ecm_id, target_version)
            if target is None:
                return RollbackResult(
                    success=False,
                    error=f"Target version {target_version} not found",
                )
        else:
            # Find the most recent DEPRECATED version (previous published).
            all_versions = await self._registry.list_versions(ecm_id=ecm_id)
            candidates = [
                v
                for v in all_versions
                if v.status == VersionStatus.DEPRECATED and v.version != current.version
            ]
            if not candidates:
                return RollbackResult(success=False, error="No previous version to roll back to")
            # Take the last one (most recently inserted / highest row id).
            target = candidates[-1]

        # Step 3: Deprecate current version.
        await self._registry.update_status(ecm_id, current.version, VersionStatus.DEPRECATED)

        # Step 4: Re-activate target version.
        # The registry enforces strict transitions (DEPRECATED → ARCHIVED only),
        # so we forcibly update the status via a direct SQL write to bring the
        # target back to PUBLISHED without violating the normal lifecycle guard.
        await self._force_republish(ecm_id, target.version)

        duration = time.monotonic() - start

        # Step 5: Record audit entry.
        record = RollbackRecord(
            id=str(uuid.uuid4()),
            ecm_id=ecm_id,
            from_version=current.version,
            to_version=target.version,
            reason=reason,
            trigger=trigger,
            timestamp=datetime.now(tz=UTC).isoformat(),
            success=True,
        )
        # Newest first.
        self._history.insert(0, record)

        if self._audit_logger is not None:
            await emit_audit(
                self._audit_logger,
                event_type="rollback",
                source=ecm_id,
                action=f"rollback:{record.from_version}->{record.to_version}",
                decision="success" if record.success else "failure",
                context={
                    "ecm_id": record.ecm_id,
                    "from_version": record.from_version,
                    "to_version": record.to_version,
                    "reason": record.reason,
                    "trigger": record.trigger.value,
                },
            )

        return RollbackResult(
            success=True,
            ecm_id=ecm_id,
            from_version=current.version,
            to_version=target.version,
            duration=duration,
        )

    async def get_rollback_history(self, ecm_id: str) -> list[RollbackRecord]:
        """Return all recorded rollback events for *ecm_id*, newest first."""
        return [r for r in self._history if r.ecm_id == ecm_id]

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    async def _force_republish(self, ecm_id: str, version: str) -> None:
        """Bypass the normal status-transition guard to re-publish a deprecated version.

        The registry's update_status rejects DEPRECATED → PUBLISHED, so we
        reach directly into the underlying SQLite connection to perform the
        update. This is intentional: rollback is the one sanctioned path for
        this unusual transition.
        """
        conn = self._registry._require_conn()  # noqa: SLF001
        await conn.execute(
            "UPDATE ecm_versions SET status = ? WHERE ecm_id = ? AND version = ?",
            (VersionStatus.PUBLISHED.value, ecm_id, version),
        )
        await conn.commit()


# ---------------------------------------------------------------------------
# Rollback monitor
# ---------------------------------------------------------------------------


class RollbackMonitor:
    """Background monitor that evaluates health conditions and auto-rolls back.

    Runs a polling loop at *check_interval_seconds*. When any RollbackCondition
    returns True, delegates to RollbackOrchestrator.rollback with the
    appropriate trigger type.
    """

    def __init__(
        self,
        orchestrator: RollbackOrchestrator,
        conditions: tuple[RollbackCondition, ...],
        check_interval_seconds: float = 60.0,
    ) -> None:
        """Configure the monitor with its orchestrator, conditions, and poll rate."""
        self._orchestrator = orchestrator
        self._conditions = conditions
        self._interval = check_interval_seconds
        self._running: bool = False
        self._task: asyncio.Task[None] | None = None

    async def start(
        self,
        ecm_id: str,
        version: str,
        metrics_provider: Callable[[], DeploymentMetrics],
    ) -> None:
        """Start the background polling loop as an asyncio Task.

        Calls *metrics_provider()* on each tick. If any condition fires,
        issues an automatic rollback and stops the loop.
        """
        self._running = True
        self._task = asyncio.create_task(self._run(ecm_id, version, metrics_provider))

    async def stop(self) -> None:
        """Cancel the background polling loop and await its termination."""
        self._running = False
        if self._task is not None:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
            finally:
                self._task = None

    # ------------------------------------------------------------------
    # Internal loop
    # ------------------------------------------------------------------

    async def _run(
        self,
        ecm_id: str,
        version: str,
        metrics_provider: Callable[[], DeploymentMetrics],
    ) -> None:
        """Internal polling loop: check conditions, rollback if needed."""
        while self._running:
            metrics = metrics_provider()
            for condition in self._conditions:
                if condition.evaluate(metrics):
                    # Use the condition's own trigger type for accurate reporting.
                    await self._orchestrator.rollback(
                        ecm_id,
                        trigger=condition.trigger,
                    )
                    self._running = False
                    return
            await asyncio.sleep(self._interval)

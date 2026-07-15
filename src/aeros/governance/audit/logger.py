"""AuditLogger: thread-safe governance decision audit log."""

from __future__ import annotations

import logging
import threading
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any

from aeros.governance.types import (
    AuditEntry,
    ContractCheckResult,
    PolicyDecision,
    RecoveryAction,
    Severity,
    WatcherAlert,
)

if TYPE_CHECKING:
    from aeros.governance.audit.store import AuditStore

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Legacy compatibility types
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class AuditRecord:
    """Immutable record of a single governance decision (legacy compatibility)."""

    timestamp: str
    skill: str
    ecm_id: str
    decision: str  # "allow" | "deny" | "skill_crash" | "skill_failure"
    reason: str | None = None


class GovernanceAuditLog:
    """Thread-safe audit log for governance decisions."""

    def __init__(self) -> None:
        """Initialize empty log with reentrant lock for thread safety."""
        self._log: list[AuditRecord] = []
        self._lock = threading.RLock()

    def record(
        self,
        skill: str,
        ecm_id: str,
        decision: str,
        reason: str | None = None,
    ) -> None:
        """Append a governance decision to the log."""
        entry = AuditRecord(
            timestamp=datetime.now(tz=UTC).isoformat(),
            skill=skill,
            ecm_id=ecm_id,
            decision=decision,
            reason=reason,
        )
        with self._lock:
            self._log.append(entry)
        logger.debug("Audit: %s/%s → %s (%s)", skill, ecm_id, decision, reason)

    def get_log(self) -> list[AuditRecord]:
        """Return a snapshot of all audit records."""
        with self._lock:
            return list(self._log)


# ---------------------------------------------------------------------------
# Enhanced AuditLogger
# ---------------------------------------------------------------------------


def _now_iso() -> str:
    """Return current UTC time as ISO 8601 string."""
    return datetime.now(tz=UTC).isoformat()


def _new_id() -> str:
    """Generate a new UUID4 string."""
    return str(uuid.uuid4())


class AuditLogger:
    """Enhanced audit logger with buffer and batch write support.

    Accepts any auditable event (PolicyDecision, ContractCheckResult,
    RecoveryAction, WatcherAlert) and converts to AuditEntry.
    """

    def __init__(
        self,
        store: AuditStore | None = None,
        buffer_size: int = 100,
        session_id: str = "",
    ) -> None:
        """Initialize logger with optional store backend and buffer settings."""
        self._store = store
        self._buffer_size = buffer_size
        self._session_id = session_id
        self._buffer: list[AuditEntry] = []
        self._lock = threading.RLock()

    def _make_entry(
        self,
        event_type: str,
        source: str,
        action: str,
        decision: str,
        context: dict[str, Any] | None = None,
        severity: Severity = Severity.INFO,
        trace_id: str = "",
    ) -> AuditEntry:
        """Build an AuditEntry with auto-generated id and timestamp."""
        return AuditEntry(
            id=_new_id(),
            timestamp=_now_iso(),
            trace_id=trace_id or self._session_id,
            event_type=event_type,
            source=source,
            action=action,
            decision=decision,
            context=context or {},
            severity=severity,
        )

    async def _append(self, entry: AuditEntry) -> None:
        """Append entry to buffer and flush if buffer is full."""
        should_flush = False
        with self._lock:
            self._buffer.append(entry)
            if len(self._buffer) >= self._buffer_size:
                should_flush = True
        if should_flush:
            await self.flush()

    async def log_policy_decision(self, decision: PolicyDecision, trace_id: str = "") -> AuditEntry:
        """Convert a PolicyDecision to AuditEntry and buffer it."""
        ctx: dict[str, Any] = {
            "rule_name": decision.rule_name,
            "capability": decision.capability,
            "reason": decision.reason,
        }
        entry = self._make_entry(
            event_type="policy_decision",
            source=decision.rule_name,
            action=decision.capability,
            decision=decision.action.value,
            context=ctx,
            severity=Severity.WARNING if decision.action.value == "deny" else Severity.INFO,
            trace_id=trace_id,
        )
        await self._append(entry)
        logger.debug("Policy decision logged: %s → %s", decision.capability, decision.action.value)
        return entry

    async def log_contract_check(
        self, result: ContractCheckResult, trace_id: str = ""
    ) -> AuditEntry:
        """Convert a ContractCheckResult to AuditEntry and buffer it."""
        ctx: dict[str, Any] = {
            "compatible": result.compatible,
            "check_type": result.check_type,
            "issues": list(result.issues),
            "suggestions": list(result.suggestions),
        }
        entry = self._make_entry(
            event_type="contract_check",
            source="contract_checker",
            action=result.check_type,
            decision="compatible" if result.compatible else "incompatible",
            context=ctx,
            severity=result.severity,
            trace_id=trace_id,
        )
        await self._append(entry)
        logger.debug("Contract check logged: %s → %s", result.check_type, result.compatible)
        return entry

    async def log_recovery_action(self, action: RecoveryAction, trace_id: str = "") -> AuditEntry:
        """Convert a RecoveryAction to AuditEntry and buffer it."""
        ctx: dict[str, Any] = {
            "level": action.level.name,
            "strategy": action.strategy,
            "target": action.target,
            "success": action.success,
            "duration": action.duration,
        }
        entry = self._make_entry(
            event_type="recovery_action",
            source=action.strategy,
            action=action.level.name,
            decision="success" if action.success else "failure",
            context=ctx,
            severity=Severity.WARNING if not action.success else Severity.INFO,
            trace_id=trace_id,
        )
        await self._append(entry)
        logger.debug("Recovery action logged: %s → %s", action.strategy, action.success)
        return entry

    async def log_watcher_alert(self, alert: WatcherAlert, trace_id: str = "") -> AuditEntry:
        """Convert a WatcherAlert to AuditEntry and buffer it."""
        ctx: dict[str, Any] = {
            "alert_id": alert.alert_id,
            "watcher_id": alert.watcher_id,
            "message": alert.message,
            **alert.context,
        }
        entry = self._make_entry(
            event_type="watcher_alert",
            source=alert.watcher_id,
            action="alert",
            decision=alert.message,
            context=ctx,
            severity=alert.severity,
            trace_id=trace_id,
        )
        await self._append(entry)
        logger.debug("Watcher alert logged: %s severity=%s", alert.watcher_id, alert.severity.value)
        return entry

    async def log_raw(
        self,
        event_type: str,
        source: str,
        action: str,
        decision: str,
        context: dict[str, Any] | None = None,
        severity: Severity = Severity.INFO,
        trace_id: str = "",
    ) -> AuditEntry:
        """Log a custom event directly without type conversion."""
        entry = self._make_entry(
            event_type=event_type,
            source=source,
            action=action,
            decision=decision,
            context=context,
            severity=severity,
            trace_id=trace_id,
        )
        await self._append(entry)
        logger.debug("Raw event logged: %s/%s", event_type, action)
        return entry

    async def flush(self) -> None:
        """Flush buffer to store; no-op if store is None."""
        with self._lock:
            batch = list(self._buffer)
            self._buffer.clear()

        if batch and self._store is not None:
            await self._store.write(batch)
            logger.debug("Flushed %d entries to store", len(batch))

    def get_entries(self) -> list[AuditEntry]:
        """Return in-memory entries (for testing / inspection)."""
        with self._lock:
            return list(self._buffer)

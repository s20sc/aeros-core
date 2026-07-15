"""Tests for the enhanced AuditLogger."""

from __future__ import annotations

import asyncio
import threading

import pytest

from aeros.governance.audit import AuditLogger, AuditStore
from aeros.governance.types import (
    ContractCheckResult,
    PolicyAction,
    PolicyDecision,
    RecoveryAction,
    RecoveryLevel,
    Severity,
    WatcherAlert,
)

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture()
def store() -> AuditStore:
    """In-memory AuditStore for tests, closed after the test."""
    s = AuditStore(":memory:")
    yield s  # type: ignore[misc]
    s.close()


@pytest.fixture()
def logger_no_store() -> AuditLogger:
    """AuditLogger without a backing store (in-memory only)."""
    return AuditLogger(session_id="test-session")


@pytest.fixture()
def logger_with_store(store: AuditStore) -> AuditLogger:
    """AuditLogger backed by an in-memory SQLite store."""
    return AuditLogger(store=store, buffer_size=10, session_id="sess-123")


# ---------------------------------------------------------------------------
# log_policy_decision
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_log_policy_decision_returns_correct_entry(logger_no_store: AuditLogger) -> None:
    """log_policy_decision should return an AuditEntry with expected fields."""
    decision = PolicyDecision(
        action=PolicyAction.ALLOW,
        rule_name="safe_zone_rule",
        capability="fly",
        reason="within safe zone",
    )
    entry = await logger_no_store.log_policy_decision(decision, trace_id="t1")

    assert entry.event_type == "policy_decision"
    assert entry.source == "safe_zone_rule"
    assert entry.action == "fly"
    assert entry.decision == "allow"
    assert entry.severity == Severity.INFO
    assert entry.trace_id == "t1"
    assert entry.context["rule_name"] == "safe_zone_rule"
    assert entry.context["capability"] == "fly"


@pytest.mark.asyncio
async def test_log_policy_decision_deny_sets_warning(logger_no_store: AuditLogger) -> None:
    """Denied policy decisions should have WARNING severity."""
    decision = PolicyDecision(
        action=PolicyAction.DENY,
        rule_name="danger_rule",
        capability="arm_weapon",
    )
    entry = await logger_no_store.log_policy_decision(decision)
    assert entry.severity == Severity.WARNING
    assert entry.decision == "deny"


# ---------------------------------------------------------------------------
# log_contract_check
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_log_contract_check_compatible(logger_no_store: AuditLogger) -> None:
    """Compatible contract check should record 'compatible' decision."""
    result = ContractCheckResult(
        compatible=True,
        check_type="install",
        severity=Severity.INFO,
    )
    entry = await logger_no_store.log_contract_check(result, trace_id="t2")

    assert entry.event_type == "contract_check"
    assert entry.decision == "compatible"
    assert entry.action == "install"
    assert entry.severity == Severity.INFO
    assert entry.context["compatible"] is True


@pytest.mark.asyncio
async def test_log_contract_check_incompatible(logger_no_store: AuditLogger) -> None:
    """Incompatible contract check should record 'incompatible' decision."""
    result = ContractCheckResult(
        compatible=False,
        check_type="invoke",
        issues=("version mismatch",),
        severity=Severity.ERROR,
    )
    entry = await logger_no_store.log_contract_check(result)
    assert entry.decision == "incompatible"
    assert entry.severity == Severity.ERROR
    assert "version mismatch" in entry.context["issues"]


# ---------------------------------------------------------------------------
# log_recovery_action
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_log_recovery_action_success(logger_no_store: AuditLogger) -> None:
    """Successful recovery action should record 'success' decision."""
    action = RecoveryAction(
        level=RecoveryLevel.LOCAL_RETRY,
        strategy="retry",
        target="skill_A",
        success=True,
        duration=0.5,
    )
    entry = await logger_no_store.log_recovery_action(action, trace_id="t3")

    assert entry.event_type == "recovery_action"
    assert entry.decision == "success"
    assert entry.severity == Severity.INFO
    assert entry.context["success"] is True
    assert entry.context["duration"] == 0.5


@pytest.mark.asyncio
async def test_log_recovery_action_failure(logger_no_store: AuditLogger) -> None:
    """Failed recovery action should record 'failure' decision with WARNING severity."""
    action = RecoveryAction(
        level=RecoveryLevel.PEER_RECOVERY,
        strategy="peer_handoff",
        target="skill_B",
        success=False,
    )
    entry = await logger_no_store.log_recovery_action(action)
    assert entry.decision == "failure"
    assert entry.severity == Severity.WARNING


# ---------------------------------------------------------------------------
# log_watcher_alert
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_log_watcher_alert(logger_no_store: AuditLogger) -> None:
    """Watcher alert should map watcher_id to source and message to decision."""
    alert = WatcherAlert(
        alert_id="alert-001",
        watcher_id="battery_watcher",
        severity=Severity.CRITICAL,
        message="battery below 5%",
        context={"battery_pct": 4},
    )
    entry = await logger_no_store.log_watcher_alert(alert, trace_id="t4")

    assert entry.event_type == "watcher_alert"
    assert entry.source == "battery_watcher"
    assert entry.action == "alert"
    assert entry.severity == Severity.CRITICAL
    assert entry.context["alert_id"] == "alert-001"
    assert entry.context["battery_pct"] == 4


# ---------------------------------------------------------------------------
# log_raw
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_log_raw_custom_event(logger_no_store: AuditLogger) -> None:
    """log_raw should accept arbitrary event_type and fields."""
    entry = await logger_no_store.log_raw(
        event_type="custom_event",
        source="test_source",
        action="test_action",
        decision="ok",
        context={"key": "value"},
        severity=Severity.WARNING,
        trace_id="raw-trace",
    )
    assert entry.event_type == "custom_event"
    assert entry.source == "test_source"
    assert entry.decision == "ok"
    assert entry.severity == Severity.WARNING
    assert entry.trace_id == "raw-trace"
    assert entry.context["key"] == "value"


# ---------------------------------------------------------------------------
# Auto-attach UUID + timestamp
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_entry_has_uuid_and_timestamp(logger_no_store: AuditLogger) -> None:
    """Every entry should have a non-empty UUID id and ISO timestamp."""
    entry = await logger_no_store.log_raw(event_type="check", source="s", action="a", decision="d")
    assert len(entry.id) == 36  # UUID4 format
    assert entry.timestamp.startswith("20")  # starts with year


@pytest.mark.asyncio
async def test_ids_are_unique(logger_no_store: AuditLogger) -> None:
    """Two successive log calls should produce distinct ids."""
    e1 = await logger_no_store.log_raw(event_type="e", source="s", action="a", decision="d")
    e2 = await logger_no_store.log_raw(event_type="e", source="s", action="a", decision="d")
    assert e1.id != e2.id


# ---------------------------------------------------------------------------
# session_id propagation
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_session_id_propagates_when_no_trace_id(logger_no_store: AuditLogger) -> None:
    """When trace_id is empty, session_id should be used as trace_id."""
    entry = await logger_no_store.log_raw(event_type="e", source="s", action="a", decision="d")
    assert entry.trace_id == "test-session"


@pytest.mark.asyncio
async def test_explicit_trace_id_overrides_session_id(logger_no_store: AuditLogger) -> None:
    """Explicit trace_id should take precedence over session_id."""
    entry = await logger_no_store.log_raw(
        event_type="e", source="s", action="a", decision="d", trace_id="override"
    )
    assert entry.trace_id == "override"


# ---------------------------------------------------------------------------
# Buffer flush
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_buffer_auto_flushes_when_full(store: AuditStore) -> None:
    """Buffer should auto-flush to store when it reaches buffer_size."""
    audit = AuditLogger(store=store, buffer_size=3, session_id="s")

    for i in range(3):
        await audit.log_raw(event_type="e", source="s", action="a", decision=str(i))

    # After 3 entries, buffer should have been flushed
    count = await store.count()
    assert count == 3
    # Buffer should now be empty
    assert audit.get_entries() == []


@pytest.mark.asyncio
async def test_explicit_flush_writes_to_store(store: AuditStore) -> None:
    """Calling flush() manually should persist buffered entries."""
    audit = AuditLogger(store=store, buffer_size=100, session_id="s")
    await audit.log_raw(event_type="e", source="s", action="a", decision="d")
    assert await store.count() == 0  # not yet flushed

    await audit.flush()
    assert await store.count() == 1


@pytest.mark.asyncio
async def test_flush_with_no_store_is_noop(logger_no_store: AuditLogger) -> None:
    """flush() with no store should not raise."""
    await logger_no_store.log_raw(event_type="e", source="s", action="a", decision="d")
    await logger_no_store.flush()  # should not raise


# ---------------------------------------------------------------------------
# get_entries
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_get_entries_returns_buffered_entries(logger_no_store: AuditLogger) -> None:
    """get_entries should return all entries currently in the buffer."""
    assert logger_no_store.get_entries() == []

    await logger_no_store.log_raw(event_type="e1", source="s", action="a", decision="d")
    await logger_no_store.log_raw(event_type="e2", source="s", action="a", decision="d")

    entries = logger_no_store.get_entries()
    assert len(entries) == 2
    assert entries[0].event_type == "e1"
    assert entries[1].event_type == "e2"


# ---------------------------------------------------------------------------
# Thread safety
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_concurrent_writes_are_thread_safe(logger_no_store: AuditLogger) -> None:
    """Concurrent log calls from multiple threads should not lose entries."""
    results: list[Exception] = []

    def write_entries() -> None:
        loop = asyncio.new_event_loop()
        try:
            for _ in range(10):
                loop.run_until_complete(
                    logger_no_store.log_raw(event_type="e", source="s", action="a", decision="d")
                )
        except Exception as exc:  # noqa: BLE001
            results.append(exc)
        finally:
            loop.close()

    threads = [threading.Thread(target=write_entries) for _ in range(5)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert results == [], f"Exceptions in threads: {results}"
    # 5 threads * 10 writes = 50 entries total
    assert len(logger_no_store.get_entries()) == 50

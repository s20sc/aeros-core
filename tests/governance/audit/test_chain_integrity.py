"""Audit Chain Integrity tests.

Verifies that the trace_id causal chain is complete from intent through
to execution, with no gaps, orphans, or ordering violations.

Covers:
  1. Full happy-path chain (6 stages)
  2. No broken links — each stage present exactly once
  3. Deny path still produces a traceable chain
  4. Parallel traces are isolated by trace_id
  5. Timestamps monotonically non-decreasing within a chain
  6. Orphan entries (empty trace_id) don't pollute valid chains
  7. Decision flow correctness (accepted → pass → allow → compatible → started → success)
  8. Query by event_type returns correctly filtered results
"""

import asyncio
import uuid

import pytest

from aeros.governance.audit.logger import AuditLogger
from aeros.governance.types import (
    AuditEntry,
    ContractCheckResult,
    PolicyAction,
    PolicyDecision,
    Severity,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

GOVERNANCE_STAGES = [
    "intent",
    "admission",
    "policy_decision",
    "contract_check",
    "execution_start",
    "execution_done",
]


async def _log_full_chain(
    logger: AuditLogger,
    trace_id: str,
    *,
    deny: bool = False,
) -> list[AuditEntry]:
    """Push a complete 6-stage chain through the logger and return entries."""
    entries: list[AuditEntry] = []

    # 1. Intent
    e = await logger.log_raw(
        event_type="intent",
        source="agent",
        action="submit_intent",
        decision="accepted",
        context={"goal": "pick_red_cup"},
        trace_id=trace_id,
    )
    entries.append(e)

    # 2. Admission
    e = await logger.log_raw(
        event_type="admission",
        source="admission_gate",
        action="capability_check",
        decision="pass",
        context={"capability": "manipulation.grasp"},
        trace_id=trace_id,
    )
    entries.append(e)

    # 3. Policy
    if deny:
        decision = PolicyDecision(
            action=PolicyAction.DENY,
            rule_name="restricted_zone",
            capability="manipulation.grasp",
            reason="Zone A is restricted",
        )
        e = await logger.log_policy_decision(decision, trace_id=trace_id)
        entries.append(e)
        return entries  # deny path stops here

    decision = PolicyDecision(
        action=PolicyAction.ALLOW,
        rule_name="default_allow",
        capability="manipulation.grasp",
    )
    e = await logger.log_policy_decision(decision, trace_id=trace_id)
    entries.append(e)

    # 4. Contract
    contract = ContractCheckResult(
        compatible=True,
        check_type="invoke",
    )
    e = await logger.log_contract_check(contract, trace_id=trace_id)
    entries.append(e)

    # 5. Execution start
    e = await logger.log_raw(
        event_type="execution_start",
        source="executor",
        action="execute_skill",
        decision="started",
        context={"skill": "manipulation.grasp"},
        trace_id=trace_id,
    )
    entries.append(e)

    # 6. Execution done
    e = await logger.log_raw(
        event_type="execution_done",
        source="executor",
        action="execute_skill",
        decision="success",
        context={"skill": "manipulation.grasp", "result": "ok"},
        trace_id=trace_id,
    )
    entries.append(e)

    return entries


def _filter_by_trace(entries: list[AuditEntry], trace_id: str) -> list[AuditEntry]:
    """Return entries matching the given trace_id, preserving order."""
    return [e for e in entries if e.trace_id == trace_id]


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_full_chain_six_stages_complete():
    """A happy-path intent produces all 6 stages in the audit log."""
    logger = AuditLogger()
    trace_id = str(uuid.uuid4())

    await _log_full_chain(logger, trace_id)

    entries = logger.get_entries()
    chain = _filter_by_trace(entries, trace_id)
    event_types = [e.event_type for e in chain]

    assert event_types == GOVERNANCE_STAGES, f"Expected {GOVERNANCE_STAGES}, got {event_types}"


@pytest.mark.asyncio
async def test_no_broken_links_each_stage_exactly_once():
    """Each governance stage appears exactly once in a single-intent chain."""
    logger = AuditLogger()
    trace_id = str(uuid.uuid4())

    await _log_full_chain(logger, trace_id)

    chain = _filter_by_trace(logger.get_entries(), trace_id)
    seen = [e.event_type for e in chain]

    for stage in GOVERNANCE_STAGES:
        assert seen.count(stage) == 1, (
            f"Stage '{stage}' appears {seen.count(stage)} times, expected 1"
        )


@pytest.mark.asyncio
async def test_deny_path_traceable():
    """A denied intent still has a partial chain (intent → admission → policy_deny)."""
    logger = AuditLogger()
    trace_id = str(uuid.uuid4())

    entries = await _log_full_chain(logger, trace_id, deny=True)

    event_types = [e.event_type for e in entries]
    assert "intent" in event_types
    assert "admission" in event_types
    assert "policy_decision" in event_types

    # The policy decision should be deny
    policy_entry = next(e for e in entries if e.event_type == "policy_decision")
    assert policy_entry.decision == "deny"

    # No execution stages in a deny path
    assert "execution_start" not in event_types
    assert "execution_done" not in event_types


@pytest.mark.asyncio
async def test_parallel_traces_isolated():
    """5 concurrent traces each have complete, non-cross-contaminated chains."""
    logger = AuditLogger()
    trace_ids = [str(uuid.uuid4()) for _ in range(5)]

    # Interleave traces to stress isolation
    async def _run(tid: str) -> None:
        await _log_full_chain(logger, tid)

    await asyncio.gather(*[_run(tid) for tid in trace_ids])

    all_entries = logger.get_entries()

    for tid in trace_ids:
        chain = _filter_by_trace(all_entries, tid)
        assert len(chain) == 6, f"Trace {tid} has {len(chain)} entries, expected 6"
        event_types = [e.event_type for e in chain]
        assert event_types == GOVERNANCE_STAGES

    # Total should be exactly 30 (5 traces × 6 stages)
    assert len(all_entries) == 30


@pytest.mark.asyncio
async def test_timestamps_monotonic_non_decreasing():
    """Timestamps within a chain are monotonically non-decreasing."""
    logger = AuditLogger()
    trace_id = str(uuid.uuid4())

    await _log_full_chain(logger, trace_id)

    chain = _filter_by_trace(logger.get_entries(), trace_id)
    timestamps = [e.timestamp for e in chain]

    for i in range(1, len(timestamps)):
        assert timestamps[i] >= timestamps[i - 1], (
            f"Timestamp regression at index {i}: {timestamps[i]} < {timestamps[i - 1]}"
        )


@pytest.mark.asyncio
async def test_orphan_empty_trace_id_does_not_pollute():
    """Entries with empty trace_id don't appear in valid trace queries."""
    logger = AuditLogger()
    trace_id = str(uuid.uuid4())

    # Log a valid chain
    await _log_full_chain(logger, trace_id)

    # Log orphan entries (empty trace_id)
    await logger.log_raw(
        event_type="intent",
        source="rogue",
        action="stray",
        decision="unknown",
        trace_id="",
    )
    await logger.log_raw(
        event_type="watcher_alert",
        source="test",
        action="test",
        decision="info",
        trace_id="",
    )

    chain = _filter_by_trace(logger.get_entries(), trace_id)
    assert len(chain) == 6, "Orphan entries leaked into valid trace chain"

    # Verify none have empty trace_id
    for entry in chain:
        assert entry.trace_id == trace_id


@pytest.mark.asyncio
async def test_decision_flow_correctness():
    """Decision values follow the expected governance flow."""
    logger = AuditLogger()
    trace_id = str(uuid.uuid4())

    await _log_full_chain(logger, trace_id)

    chain = _filter_by_trace(logger.get_entries(), trace_id)
    decisions = {e.event_type: e.decision for e in chain}

    assert decisions["intent"] == "accepted"
    assert decisions["admission"] == "pass"
    assert decisions["policy_decision"] == "allow"
    assert decisions["contract_check"] == "compatible"
    assert decisions["execution_start"] == "started"
    assert decisions["execution_done"] == "success"


@pytest.mark.asyncio
async def test_query_by_event_type():
    """Filtering entries by event_type returns the correct subset."""
    logger = AuditLogger()
    trace_id = str(uuid.uuid4())

    await _log_full_chain(logger, trace_id)

    all_entries = logger.get_entries()

    # Filter policy decisions
    policy_entries = [e for e in all_entries if e.event_type == "policy_decision"]
    assert len(policy_entries) == 1
    assert policy_entries[0].decision == "allow"

    # Filter contract checks
    contract_entries = [e for e in all_entries if e.event_type == "contract_check"]
    assert len(contract_entries) == 1
    assert contract_entries[0].decision == "compatible"

    # Filter execution events
    exec_entries = [e for e in all_entries if e.event_type.startswith("execution")]
    assert len(exec_entries) == 2

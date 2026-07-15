"""Tests for RecoveryBridge — 4-level escalation strategy."""

from __future__ import annotations

import pytest

from bridge.app.aeros.recovery_bridge import RecoveryBridge


@pytest.fixture()
def recovery() -> RecoveryBridge:
    return RecoveryBridge()


# ------------------------------------------------------------------ #
# Legacy handle_failure() — regression tests (backward compatible)   #
# ------------------------------------------------------------------ #

@pytest.mark.asyncio
async def test_first_failure_triggers_retry(recovery: RecoveryBridge) -> None:
    """First failure (retry_count=0) → action='retry' and retried=True."""
    result = await recovery.handle_failure(
        execution_id="exec-001",
        failure_reason="Object not found",
        retry_count=0,
    )

    assert result.retried is True
    assert result.action == "retry"


@pytest.mark.asyncio
async def test_first_failure_emits_trace_events(recovery: RecoveryBridge) -> None:
    """First failure produces non-empty trace with recovery-stage events."""
    result = await recovery.handle_failure(
        execution_id="exec-002",
        failure_reason="Grasp failed",
        retry_count=0,
    )

    assert len(result.trace) >= 1
    assert all(e.stage == "recovery" for e in result.trace)


@pytest.mark.asyncio
async def test_second_failure_requires_human_override(recovery: RecoveryBridge) -> None:
    """Legacy handle_failure: second failure → action='require_human_override'.

    With default max_l1_retries=1, retry_count=1 exhausts L1, and since
    handle_failure delegates with current_level='L1', the escalation
    ladder reaches L4 (human override) — which matches the old behaviour.
    """
    result = await recovery.handle_failure(
        execution_id="exec-003",
        failure_reason="Grasp failed again",
        retry_count=1,
    )

    assert result.retried is False
    assert result.action == "require_human_override"


@pytest.mark.asyncio
async def test_second_failure_emits_error_event(recovery: RecoveryBridge) -> None:
    """Second failure trace contains an error event."""
    result = await recovery.handle_failure(
        execution_id="exec-004",
        failure_reason="Persistent failure",
        retry_count=1,
    )

    assert any(e.event_type == "error" for e in result.trace)


# ------------------------------------------------------------------ #
# Override — regression tests                                        #
# ------------------------------------------------------------------ #

@pytest.mark.asyncio
async def test_override_abort_accepted(recovery: RecoveryBridge) -> None:
    """Override with action='abort' is accepted."""
    result = await recovery.apply_override("exec-005", "abort")

    assert result.accepted is True
    assert "abort" in result.message


@pytest.mark.asyncio
async def test_override_approve_accepted(recovery: RecoveryBridge) -> None:
    """Override with action='approve' is accepted."""
    result = await recovery.apply_override("exec-006", "approve")

    assert result.accepted is True


@pytest.mark.asyncio
async def test_override_retry_accepted(recovery: RecoveryBridge) -> None:
    """Override with action='retry' is accepted."""
    result = await recovery.apply_override("exec-007", "retry")

    assert result.accepted is True


@pytest.mark.asyncio
async def test_override_unknown_action_rejected(recovery: RecoveryBridge) -> None:
    """Unknown override action → accepted=False."""
    result = await recovery.apply_override("exec-008", "launch_missiles")

    assert result.accepted is False
    assert "launch_missiles" in result.message


# ------------------------------------------------------------------ #
# handle_failure_leveled() — L1 tests                                #
# ------------------------------------------------------------------ #

@pytest.mark.asyncio
async def test_l1_auto_retry_on_first_failure(recovery: RecoveryBridge) -> None:
    """L1: retry_count=0 → auto-retry, recovery_level='L1'."""
    result = await recovery.handle_failure_leveled(
        execution_id="exec-L1-001",
        failure_reason="transient glitch",
        retry_count=0,
        current_level="L1",
    )

    assert result.recovery_level == "L1"
    assert result.retried is True
    assert result.action == "retry"
    assert len(result.trace) >= 2
    assert all(e.metadata.get("recovery_level") == "L1" for e in result.trace)


@pytest.mark.asyncio
async def test_l1_trace_contains_level_info(recovery: RecoveryBridge) -> None:
    """L1 trace events all carry recovery_level='L1' in metadata."""
    result = await recovery.handle_failure_leveled(
        execution_id="exec-L1-002",
        failure_reason="sensor noise",
        retry_count=0,
        current_level="L1",
    )

    assert len(result.trace) >= 1
    for event in result.trace:
        assert event.metadata["recovery_level"] == "L1"
        assert event.stage == "recovery"


@pytest.mark.asyncio
async def test_l1_custom_max_retries_allows_multiple_retries(recovery: RecoveryBridge) -> None:
    """Custom max_l1_retries=3: retry_count=2 is still L1."""
    result = await recovery.handle_failure_leveled(
        execution_id="exec-L1-003",
        failure_reason="flaky sensor",
        retry_count=2,
        current_level="L1",
        max_l1_retries=3,
    )

    assert result.recovery_level == "L1"
    assert result.retried is True
    assert result.action == "retry"


@pytest.mark.asyncio
async def test_l1_custom_max_retries_still_escalates_at_limit(recovery: RecoveryBridge) -> None:
    """Custom max_l1_retries=3: retry_count=3 escalates to L2."""
    result = await recovery.handle_failure_leveled(
        execution_id="exec-L1-004",
        failure_reason="persistent flakiness",
        retry_count=3,
        current_level="L1",
        max_l1_retries=3,
    )

    assert result.recovery_level == "L2"
    assert result.action == "replan"


# ------------------------------------------------------------------ #
# handle_failure_leveled() — L2 tests                                #
# ------------------------------------------------------------------ #

@pytest.mark.asyncio
async def test_l1_exhausted_escalates_to_l2(recovery: RecoveryBridge) -> None:
    """L1 exhausted (retry_count >= max_l1_retries) → escalate to L2."""
    result = await recovery.handle_failure_leveled(
        execution_id="exec-L2-001",
        failure_reason="skill mismatch",
        retry_count=1,
        current_level="L1",
    )

    assert result.recovery_level == "L2"
    assert result.retried is True
    assert result.action == "replan"
    assert any(e.event_type == "warn" for e in result.trace)


@pytest.mark.asyncio
async def test_l2_trace_contains_level_info(recovery: RecoveryBridge) -> None:
    """L2 trace events all carry recovery_level='L2' in metadata."""
    result = await recovery.handle_failure_leveled(
        execution_id="exec-L2-002",
        failure_reason="wrong approach",
        retry_count=1,
        current_level="L1",
    )

    assert result.recovery_level == "L2"
    for event in result.trace:
        assert event.metadata["recovery_level"] == "L2"


@pytest.mark.asyncio
async def test_l2_direct_entry(recovery: RecoveryBridge) -> None:
    """Entering at current_level='L2' goes straight to L2 re-plan."""
    result = await recovery.handle_failure_leveled(
        execution_id="exec-L2-003",
        failure_reason="plan was stale",
        retry_count=0,
        current_level="L2",
    )

    assert result.recovery_level == "L2"
    assert result.action == "replan"


# ------------------------------------------------------------------ #
# handle_failure_leveled() — L3 tests                                #
# ------------------------------------------------------------------ #

@pytest.mark.asyncio
async def test_l2_failure_escalates_to_l3(recovery: RecoveryBridge) -> None:
    """Entering at current_level='L3' → peer takeover."""
    result = await recovery.handle_failure_leveled(
        execution_id="exec-L3-001",
        failure_reason="local execution impossible",
        retry_count=0,
        current_level="L3",
    )

    assert result.recovery_level == "L3"
    assert result.retried is True
    assert result.action == "peer_takeover"


@pytest.mark.asyncio
async def test_l3_trace_contains_level_info(recovery: RecoveryBridge) -> None:
    """L3 trace events all carry recovery_level='L3' in metadata."""
    result = await recovery.handle_failure_leveled(
        execution_id="exec-L3-002",
        failure_reason="node overloaded",
        retry_count=0,
        current_level="L3",
    )

    assert result.recovery_level == "L3"
    for event in result.trace:
        assert event.metadata["recovery_level"] == "L3"


# ------------------------------------------------------------------ #
# handle_failure_leveled() — L4 tests                                #
# ------------------------------------------------------------------ #

@pytest.mark.asyncio
async def test_l3_failure_escalates_to_l4(recovery: RecoveryBridge) -> None:
    """Entering at current_level='L4' → human escalation."""
    result = await recovery.handle_failure_leveled(
        execution_id="exec-L4-001",
        failure_reason="all automatic recovery exhausted",
        retry_count=0,
        current_level="L4",
    )

    assert result.recovery_level == "L4"
    assert result.retried is False
    assert result.action == "require_human_override"


@pytest.mark.asyncio
async def test_l4_trace_contains_error_and_warn(recovery: RecoveryBridge) -> None:
    """L4 trace has error + warn events with level info."""
    result = await recovery.handle_failure_leveled(
        execution_id="exec-L4-002",
        failure_reason="unrecoverable",
        retry_count=0,
        current_level="L4",
    )

    assert any(e.event_type == "error" for e in result.trace)
    assert any(e.event_type == "warn" for e in result.trace)
    for event in result.trace:
        assert event.metadata["recovery_level"] == "L4"


@pytest.mark.asyncio
async def test_l4_is_final_fallback(recovery: RecoveryBridge) -> None:
    """L4 is always the final fallback — no action beyond require_human_override."""
    result = await recovery.handle_failure_leveled(
        execution_id="exec-L4-003",
        failure_reason="catastrophic failure",
        retry_count=99,
        current_level="L4",
    )

    assert result.recovery_level == "L4"
    assert result.retried is False
    assert result.action == "require_human_override"


# ------------------------------------------------------------------ #
# skip_levels — direct jumps                                         #
# ------------------------------------------------------------------ #

@pytest.mark.asyncio
async def test_skip_from_l1_to_l3(recovery: RecoveryBridge) -> None:
    """skip_levels=2 from L1 lands on L3."""
    result = await recovery.handle_failure_leveled(
        execution_id="exec-skip-001",
        failure_reason="skip intermediate",
        retry_count=0,
        current_level="L1",
        skip_levels=2,
    )

    assert result.recovery_level == "L3"
    assert result.action == "peer_takeover"


@pytest.mark.asyncio
async def test_skip_from_l1_to_l4(recovery: RecoveryBridge) -> None:
    """skip_levels=3 from L1 lands on L4 (capped)."""
    result = await recovery.handle_failure_leveled(
        execution_id="exec-skip-002",
        failure_reason="skip to human",
        retry_count=0,
        current_level="L1",
        skip_levels=3,
    )

    assert result.recovery_level == "L4"
    assert result.action == "require_human_override"


@pytest.mark.asyncio
async def test_skip_capped_at_l4(recovery: RecoveryBridge) -> None:
    """skip_levels=99 from L1 still lands on L4."""
    result = await recovery.handle_failure_leveled(
        execution_id="exec-skip-003",
        failure_reason="mega skip",
        retry_count=0,
        current_level="L1",
        skip_levels=99,
    )

    assert result.recovery_level == "L4"


# ------------------------------------------------------------------ #
# Full escalation chain L1 → L2 → L3 → L4 (sequential calls)         #
# ------------------------------------------------------------------ #

@pytest.mark.asyncio
async def test_full_escalation_chain(recovery: RecoveryBridge) -> None:
    """Simulate sequential failures going L1 → L2 → L3 → L4."""

    # Step 1: L1 auto-retry
    r1 = await recovery.handle_failure_leveled(
        execution_id="exec-chain-001",
        failure_reason="fail-1",
        retry_count=0,
        current_level="L1",
    )
    assert r1.recovery_level == "L1"

    # Step 2: L1 exhausted → L2
    r2 = await recovery.handle_failure_leveled(
        execution_id="exec-chain-001",
        failure_reason="fail-2",
        retry_count=1,
        current_level="L1",
    )
    assert r2.recovery_level == "L2"

    # Step 3: L2 failed → enter L3
    r3 = await recovery.handle_failure_leveled(
        execution_id="exec-chain-001",
        failure_reason="fail-3",
        retry_count=0,
        current_level="L3",
    )
    assert r3.recovery_level == "L3"

    # Step 4: L3 failed → enter L4
    r4 = await recovery.handle_failure_leveled(
        execution_id="exec-chain-001",
        failure_reason="fail-4",
        retry_count=0,
        current_level="L4",
    )
    assert r4.recovery_level == "L4"
    assert r4.action == "require_human_override"


# ------------------------------------------------------------------ #
# handle_failure() backward compatibility — recovery_level set        #
# ------------------------------------------------------------------ #

@pytest.mark.asyncio
async def test_legacy_handle_failure_sets_recovery_level(recovery: RecoveryBridge) -> None:
    """Legacy handle_failure now sets recovery_level on the result."""
    result = await recovery.handle_failure(
        execution_id="exec-compat-001",
        failure_reason="test",
        retry_count=0,
    )
    assert result.recovery_level == "L1"


@pytest.mark.asyncio
async def test_legacy_handle_failure_second_call_sets_l4(recovery: RecoveryBridge) -> None:
    """Legacy handle_failure second call → L4 (matches old human override)."""
    result = await recovery.handle_failure(
        execution_id="exec-compat-002",
        failure_reason="test",
        retry_count=1,
    )
    assert result.recovery_level == "L4"
    assert result.action == "require_human_override"

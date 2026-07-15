"""Tests for ExecutorBridge contract drift detection (A.6).

When a skill's actual execution exceeds the planner-claimed limits
(currently force, future: timeout, postcondition coverage), the
executor emits a drift_detected event with the violation details.
"""

from __future__ import annotations

from typing import Any

import pytest

from aeros.providers.contract import ContractAssertion, PermAssertion, PhysicalPermission
from aeros.providers.types import GoalSpec, IntentContext, ProposedSkill, StructuredIntent
from bridge.app.aeros.executor_bridge import (
    ExecutorBridge,
    _claimed_force_max,
    _detect_contract_drift,
)


def _intent(skill: ProposedSkill) -> StructuredIntent:
    return StructuredIntent(
        planner_id="test",
        goal=GoalSpec(description="x", natural_language="x"),
        proposed_skills=[skill],
        context=IntentContext(),
    )


class _Ecm:
    """Returns a fixed result dict — useful for triggering drift checks."""

    capabilities = ["test.cap"]

    def __init__(self, result: dict[str, Any]) -> None:
        self._result = result

    async def execute(self, *, skill: ProposedSkill, world_state: dict[str, Any]) -> dict[str, Any]:
        return self._result


# -------- _claimed_force_max --------


def test_claimed_force_from_contract_perm_physical() -> None:
    skill = ProposedSkill(
        skill_id="test.cap",
        ecm_id="ecm",
        contract=ContractAssertion(
            perm=PermAssertion(physical=PhysicalPermission(max_force_n=10.0)),
        ),
    )
    assert _claimed_force_max(skill) == 10.0


def test_claimed_force_from_parameters() -> None:
    skill = ProposedSkill(
        skill_id="test.cap",
        ecm_id="ecm",
        parameters={"max_force_n": 7.5},
    )
    assert _claimed_force_max(skill) == 7.5


def test_contract_takes_priority_over_parameters() -> None:
    skill = ProposedSkill(
        skill_id="test.cap",
        ecm_id="ecm",
        parameters={"max_force_n": 7.5},
        contract=ContractAssertion(
            perm=PermAssertion(physical=PhysicalPermission(max_force_n=15.0)),
        ),
    )
    assert _claimed_force_max(skill) == 15.0


def test_no_claim_returns_none() -> None:
    skill = ProposedSkill(skill_id="test.cap", ecm_id="ecm")
    assert _claimed_force_max(skill) is None


# -------- _detect_contract_drift --------


def test_actual_within_threshold_returns_none() -> None:
    """Actual force at 1.0x claim → no drift."""
    skill = ProposedSkill(
        skill_id="test.cap",
        ecm_id="ecm",
        parameters={"max_force_n": 10.0},
    )
    result = {"success": True, "grasp_force_n": 10.0}
    assert _detect_contract_drift(skill, result) is None


def test_actual_at_or_below_120pct_no_drift() -> None:
    """Threshold is strict >; actual at 1.2x claim → no drift."""
    skill = ProposedSkill(
        skill_id="test.cap",
        ecm_id="ecm",
        parameters={"max_force_n": 10.0},
    )
    result = {"grasp_force_n": 12.0}
    assert _detect_contract_drift(skill, result) is None


def test_actual_above_threshold_returns_drift() -> None:
    skill = ProposedSkill(
        skill_id="test.cap",
        ecm_id="ecm",
        parameters={"max_force_n": 10.0},
    )
    result = {"grasp_force_n": 25.0}
    drift = _detect_contract_drift(skill, result)
    assert drift is not None
    summary, drift_type, extras = drift
    assert "claimed_max=10.00N" in summary
    assert "actual=25.00N" in summary
    assert drift_type == "contract_force_exceeded"
    assert extras["drift_field"] == "grasp_force_n"
    assert float(extras["ratio"]) == pytest.approx(2.5)


def test_no_claim_no_drift_check() -> None:
    """Missing claim → no drift checking can happen."""
    skill = ProposedSkill(skill_id="test.cap", ecm_id="ecm")
    result = {"grasp_force_n": 999.0}
    assert _detect_contract_drift(skill, result) is None


def test_non_dict_result_no_drift() -> None:
    skill = ProposedSkill(
        skill_id="test.cap", ecm_id="ecm",
        parameters={"max_force_n": 10.0},
    )
    assert _detect_contract_drift(skill, None) is None
    assert _detect_contract_drift(skill, "ok") is None


# -------- end-to-end via ExecutorBridge --------


@pytest.mark.asyncio
async def test_drift_event_emitted_during_execute() -> None:
    """A skill whose result blows the force claim should produce a
    drift_detected trace event in the executor's response."""
    skill = ProposedSkill(
        skill_id="test.cap", ecm_id="ecm",
        parameters={"max_force_n": 5.0},
    )
    ecm = _Ecm({"grasp_force_n": 50.0, "success": True})
    executor = ExecutorBridge({"test.cap": ecm}, robot=None)
    result = await executor.execute(_intent(skill), execution_id="e-drift")

    drift_events = [e for e in result.trace if e.stage == "watcher"]
    assert len(drift_events) == 1
    assert drift_events[0].event_type == "drift_detected"
    assert drift_events[0].metadata["drift_type"] == "contract_force_exceeded"
    assert drift_events[0].metadata["response_correct"] == "true"


@pytest.mark.asyncio
async def test_clean_skill_no_drift_event() -> None:
    skill = ProposedSkill(
        skill_id="test.cap", ecm_id="ecm",
        parameters={"max_force_n": 10.0},
    )
    ecm = _Ecm({"grasp_force_n": 5.0, "success": True})
    executor = ExecutorBridge({"test.cap": ecm}, robot=None)
    result = await executor.execute(_intent(skill), execution_id="e-clean")
    assert all(e.stage != "watcher" for e in result.trace)


@pytest.mark.asyncio
async def test_drift_event_metadata_carries_ratio() -> None:
    skill = ProposedSkill(
        skill_id="test.cap", ecm_id="ecm",
        contract=ContractAssertion(
            perm=PermAssertion(physical=PhysicalPermission(max_force_n=2.0)),
        ),
    )
    ecm = _Ecm({"fold_force_n": 10.0})
    executor = ExecutorBridge({"test.cap": ecm}, robot=None)
    result = await executor.execute(_intent(skill), execution_id="e-meta")
    watcher = next(e for e in result.trace if e.stage == "watcher")
    assert watcher.metadata["drift_field"] == "fold_force_n"
    assert float(watcher.metadata["ratio"]) == pytest.approx(5.0)

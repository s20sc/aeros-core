"""Tests for ContractChecker.check_skill — Perm / Rec enforcement.

Test fixtures use shipped contracts:
- manipulation.grasp:  default_risk_level=medium, recovery_actions={open_gripper, retract_arm}
- navigation.move_to:  default_risk_level=low,    recovery_actions={stop_in_place, request_human_confirmation}
"""

from __future__ import annotations

import pytest

from aeros.providers.contract import (
    ContractAssertion,
    PermAssertion,
    RecAssertion,
)
from aeros.providers.types import ProposedSkill
from bridge.app.aeros.contract import ContractChecker


@pytest.fixture()
def checker() -> ContractChecker:
    return ContractChecker()


def _grasp(contract: ContractAssertion) -> ProposedSkill:
    return ProposedSkill(skill_id="manipulation.grasp", ecm_id="ManipulationECM", contract=contract)


def _nav(contract: ContractAssertion) -> ProposedSkill:
    return ProposedSkill(skill_id="navigation.move_to", ecm_id="NavigationECM", contract=contract)


# -------- Perm.risk_level --------


def test_perm_risk_matches_ecm_default(checker: ContractChecker) -> None:
    """Planner claims 'medium' for grasp (ECM default 'medium') → pass."""
    skill = _grasp(ContractAssertion(perm=PermAssertion(risk_level="medium")))
    assert checker.check_skill(skill) == []


def test_perm_risk_higher_than_ecm_default_passes(checker: ContractChecker) -> None:
    """Planner is ALLOWED to escalate risk above ECM default
    (e.g. environment made the operation more dangerous)."""
    skill = _grasp(ContractAssertion(perm=PermAssertion(risk_level="high")))
    assert checker.check_skill(skill) == []


def test_perm_risk_lower_than_ecm_default_fails(checker: ContractChecker) -> None:
    """Planner claims 'low' for a skill ECM declares as 'medium' → fail.
    Understating risk would mislead audit and policy gates downstream."""
    skill = _grasp(ContractAssertion(perm=PermAssertion(risk_level="low")))
    failures = checker.check_skill(skill)
    assert any("perm.risk_level" in f for f in failures)
    assert any("low" in f and "medium" in f for f in failures)


def test_perm_critical_for_low_default_passes(checker: ContractChecker) -> None:
    """navigation.move_to is 'low' default; planner claiming 'critical' is allowed."""
    skill = _nav(ContractAssertion(perm=PermAssertion(risk_level="critical")))
    assert checker.check_skill(skill) == []


def test_perm_no_claim_passes(checker: ContractChecker) -> None:
    """Perm with risk_level=None means no claim → no check."""
    skill = _grasp(ContractAssertion(perm=PermAssertion()))
    assert checker.check_skill(skill) == []


# -------- Rec.safe_stop_actions --------


def test_rec_safe_stop_subset_passes(checker: ContractChecker) -> None:
    """Planner relies on only `open_gripper` (subset of grasp's 2 declared)."""
    skill = _grasp(ContractAssertion(rec=RecAssertion(safe_stop_actions=["open_gripper"])))
    assert checker.check_skill(skill) == []


def test_rec_unsupported_action_fails(checker: ContractChecker) -> None:
    """Planner expects 'eject_object' which grasp ECM does not implement."""
    skill = _grasp(ContractAssertion(rec=RecAssertion(safe_stop_actions=["eject_object"])))
    failures = checker.check_skill(skill)
    assert any("rec.safe_stop_actions" in f for f in failures)
    assert any("eject_object" in f for f in failures)


def test_rec_mix_of_supported_and_unsupported_fails(checker: ContractChecker) -> None:
    """Mixing supported + unsupported reports the unsupported only."""
    skill = _grasp(ContractAssertion(rec=RecAssertion(
        safe_stop_actions=["retract_arm", "self_destruct"],
    )))
    failures = checker.check_skill(skill)
    assert len(failures) == 1
    assert "self_destruct" in failures[0]
    assert "retract_arm" not in failures[0]


def test_rec_empty_list_passes(checker: ContractChecker) -> None:
    """No safe_stop claim → no check."""
    skill = _grasp(ContractAssertion(rec=RecAssertion(safe_stop_actions=[])))
    assert checker.check_skill(skill) == []


# -------- Cross-dimension --------


def test_perm_and_rec_failures_reported_together(checker: ContractChecker) -> None:
    skill = _grasp(ContractAssertion(
        perm=PermAssertion(risk_level="low"),
        rec=RecAssertion(safe_stop_actions=["nuclear_option"]),
    ))
    failures = checker.check_skill(skill)
    dims = [f.split(":")[0] for f in failures]
    assert "perm.risk_level" in dims
    assert "rec.safe_stop_actions" in dims

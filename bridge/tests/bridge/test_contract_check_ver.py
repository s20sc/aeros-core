"""Tests for ContractChecker — Ver dimension + review_signals.

All shipped contracts are at contract_version 1.0.0. The Ver dimension
splits planner-declared version compatibility into:

* ecm_version_range  -> hard failure if ECM version isn't in range
* breaking_changes   -> review signal (does not fail)
* resource_change    -> review signal
* policy_change      -> review signal
"""

from __future__ import annotations

import pytest

from aeros.providers.contract import ContractAssertion, VerAssertion
from aeros.providers.types import ProposedSkill
from bridge.app.aeros.contract import ContractChecker


@pytest.fixture()
def checker() -> ContractChecker:
    return ContractChecker()


def _grasp(contract: ContractAssertion) -> ProposedSkill:
    return ProposedSkill(skill_id="manipulation.grasp", ecm_id="ManipulationECM", contract=contract)


# -------- Ver hard failures --------


def test_ver_in_range_passes(checker: ContractChecker) -> None:
    """ECM is 1.0.0, planner range '>=1.0,<2.0' — pass."""
    skill = _grasp(ContractAssertion(ver=VerAssertion(ecm_version_range=">=1.0,<2.0")))
    assert checker.check_skill(skill) == []


def test_ver_exact_match_passes(checker: ContractChecker) -> None:
    skill = _grasp(ContractAssertion(ver=VerAssertion(ecm_version_range="==1.0.0")))
    assert checker.check_skill(skill) == []


def test_ver_below_range_fails(checker: ContractChecker) -> None:
    """Planner expects v2-v3 but ECM is v1 — fail."""
    skill = _grasp(ContractAssertion(ver=VerAssertion(ecm_version_range=">=2.0.0,<3.0.0")))
    failures = checker.check_skill(skill)
    assert any("ver.ecm_version_range" in f for f in failures)
    assert any("1.0.0" in f for f in failures)


def test_ver_above_range_fails(checker: ContractChecker) -> None:
    """Planner expects v0.x but ECM is 1.0.0 — fail."""
    skill = _grasp(ContractAssertion(ver=VerAssertion(ecm_version_range="<1.0.0")))
    failures = checker.check_skill(skill)
    assert any("ver.ecm_version_range" in f for f in failures)


def test_ver_malformed_specifier_fails_gracefully(checker: ContractChecker) -> None:
    """Bad SpecifierSet string is reported, not raised."""
    skill = _grasp(ContractAssertion(ver=VerAssertion(ecm_version_range="not_a_range!!!")))
    failures = checker.check_skill(skill)
    assert any("malformed range" in f for f in failures)


def test_ver_no_range_passes(checker: ContractChecker) -> None:
    """Ver claim with no range = no version check."""
    skill = _grasp(ContractAssertion(ver=VerAssertion()))
    assert checker.check_skill(skill) == []


# -------- review_signals --------


def test_no_ver_claim_no_signals(checker: ContractChecker) -> None:
    skill = _grasp(ContractAssertion())
    assert checker.review_signals(skill) == []


def test_no_contract_at_all_no_signals(checker: ContractChecker) -> None:
    skill = ProposedSkill(skill_id="manipulation.grasp", ecm_id="ManipulationECM")
    assert checker.review_signals(skill) == []


def test_breaking_changes_emits_signal(checker: ContractChecker) -> None:
    skill = _grasp(ContractAssertion(ver=VerAssertion(
        breaking_changes=["api.move_to renamed", "api.grasp signature changed"],
    )))
    signals = checker.review_signals(skill)
    assert len(signals) == 1
    assert "ver.breaking_changes" in signals[0]
    # both items mentioned
    assert "api.move_to renamed" in signals[0]
    assert "api.grasp signature changed" in signals[0]


def test_resource_change_flag_emits_signal(checker: ContractChecker) -> None:
    skill = _grasp(ContractAssertion(ver=VerAssertion(resource_change=True)))
    signals = checker.review_signals(skill)
    assert any("ver.resource_change" in s for s in signals)


def test_policy_change_flag_emits_signal(checker: ContractChecker) -> None:
    skill = _grasp(ContractAssertion(ver=VerAssertion(policy_change=True)))
    signals = checker.review_signals(skill)
    assert any("ver.policy_change" in s for s in signals)


def test_all_three_signals_together(checker: ContractChecker) -> None:
    skill = _grasp(ContractAssertion(ver=VerAssertion(
        breaking_changes=["thing"],
        resource_change=True,
        policy_change=True,
    )))
    signals = checker.review_signals(skill)
    kinds = {s.split(":")[0] for s in signals}
    assert kinds == {"ver.breaking_changes", "ver.resource_change", "ver.policy_change"}


def test_review_signals_do_not_fail_check_skill(checker: ContractChecker) -> None:
    """A skill with only soft signals should pass check_skill cleanly."""
    skill = _grasp(ContractAssertion(ver=VerAssertion(
        breaking_changes=["thing"],
        resource_change=True,
        policy_change=True,
    )))
    assert checker.check_skill(skill) == []
    assert len(checker.review_signals(skill)) == 3


def test_signals_for_unregistered_capability_silent(checker: ContractChecker) -> None:
    """An unregistered capability gets a check_skill failure, but review_signals
    still returns whatever the planner declared (the bridge will deny upstream)."""
    skill = ProposedSkill(skill_id="laser_cutter", ecm_id="LaserECM", contract=ContractAssertion(
        ver=VerAssertion(breaking_changes=["new tool"]),
    ))
    assert any("unregistered" in f for f in checker.check_skill(skill))
    # Signals are still surfaced so audit catches the breaking-change declaration.
    assert any("ver.breaking_changes" in s for s in checker.review_signals(skill))

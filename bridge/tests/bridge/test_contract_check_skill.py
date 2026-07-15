"""Tests for ContractChecker.check_skill — Sig / Beh / Res enforcement.

Each test isolates one dimension to keep failures readable. Test data uses
the shipped manipulation.grasp contract (timeout_seconds=30,
preconditions={object_detected, gripper_clear, target_pose_reachable, payload_kg_max},
postconditions={object_at_target, gripper_clear},
required_sensors={wrist_camera, force_torque_sensor},
required_actuators={arm, gripper}).
"""

from __future__ import annotations

import pytest

from aeros.providers.contract import (
    BehAssertion,
    ContractAssertion,
    ResAssertion,
    SigAssertion,
)
from aeros.providers.types import ProposedSkill
from bridge.app.aeros.contract import ContractChecker


@pytest.fixture()
def checker() -> ContractChecker:
    return ContractChecker()


def _skill(contract: ContractAssertion | None = None, *, skill_id: str = "manipulation.grasp") -> ProposedSkill:
    return ProposedSkill(skill_id=skill_id, ecm_id="ManipulationECM", contract=contract)


def test_no_claim_passes(checker: ContractChecker) -> None:
    """A skill with no contract claim is allowed; name-presence is enough."""
    assert checker.check_skill(_skill()) == []


def test_unregistered_capability_fails_with_unregistered_marker(checker: ContractChecker) -> None:
    failures = checker.check_skill(_skill(skill_id="laser_cutter"))
    assert len(failures) == 1
    assert failures[0].startswith("unregistered:")


# -------- Sig --------


def test_sig_timeout_within_limit_passes(checker: ContractChecker) -> None:
    """Planner claim 25_000ms <= ECM 30_000ms → no failure."""
    skill = _skill(ContractAssertion(sig=SigAssertion(timeout_ms=25_000)))
    assert checker.check_skill(skill) == []


def test_sig_timeout_at_exact_limit_passes(checker: ContractChecker) -> None:
    skill = _skill(ContractAssertion(sig=SigAssertion(timeout_ms=30_000)))
    assert checker.check_skill(skill) == []


def test_sig_timeout_exceeds_limit_fails(checker: ContractChecker) -> None:
    """Planner claim 60_000ms > ECM 30_000ms → fail."""
    skill = _skill(ContractAssertion(sig=SigAssertion(timeout_ms=60_000)))
    failures = checker.check_skill(skill)
    assert len(failures) == 1
    assert "sig.timeout" in failures[0]
    assert "60000" in failures[0]
    assert "30000" in failures[0]


# -------- Beh --------


def test_beh_preconditions_subset_passes(checker: ContractChecker) -> None:
    """Planner assumes only `object_detected` (subset of ECM's 4 declared)."""
    skill = _skill(ContractAssertion(beh=BehAssertion(preconditions=["object_detected"])))
    assert checker.check_skill(skill) == []


def test_beh_unknown_precondition_fails(checker: ContractChecker) -> None:
    """Planner invents a precondition the ECM never declares → fail."""
    skill = _skill(ContractAssertion(beh=BehAssertion(preconditions=["weather_sunny"])))
    failures = checker.check_skill(skill)
    assert len(failures) == 1
    assert "beh.preconditions" in failures[0]
    assert "weather_sunny" in failures[0]


def test_beh_unknown_postcondition_fails(checker: ContractChecker) -> None:
    """Planner expects a postcondition the ECM does not guarantee."""
    skill = _skill(ContractAssertion(beh=BehAssertion(postconditions=["object_at_target", "alien_repelled"])))
    failures = checker.check_skill(skill)
    assert any("beh.postconditions" in f and "alien_repelled" in f for f in failures)
    assert not any("object_at_target" in f for f in failures)


# -------- Res --------


def test_res_complete_actuators_passes(checker: ContractChecker) -> None:
    """Planner claims both arm and gripper → matches ECM."""
    skill = _skill(ContractAssertion(res=ResAssertion(
        sensors=["wrist_camera", "force_torque_sensor"],
        actuators=["arm", "gripper"],
    )))
    assert checker.check_skill(skill) == []


def test_res_extra_resources_passes(checker: ContractChecker) -> None:
    """Planner is allowed to claim more than ECM requires."""
    skill = _skill(ContractAssertion(res=ResAssertion(
        sensors=["wrist_camera", "force_torque_sensor", "lidar"],
        actuators=["arm", "gripper", "head_pan"],
    )))
    assert checker.check_skill(skill) == []


def test_res_missing_required_actuator_fails(checker: ContractChecker) -> None:
    """Planner forgets gripper → ECM cannot run → fail."""
    skill = _skill(ContractAssertion(res=ResAssertion(
        sensors=["wrist_camera", "force_torque_sensor"],
        actuators=["arm"],  # missing gripper
    )))
    failures = checker.check_skill(skill)
    assert any("res.actuators" in f and "gripper" in f for f in failures)


def test_res_missing_required_sensor_fails(checker: ContractChecker) -> None:
    skill = _skill(ContractAssertion(res=ResAssertion(
        sensors=["wrist_camera"],  # missing force_torque_sensor
        actuators=["arm", "gripper"],
    )))
    failures = checker.check_skill(skill)
    assert any("res.sensors" in f and "force_torque_sensor" in f for f in failures)


# -------- Multi-dimension fail-fast not — collect all failures --------


def test_multiple_dimension_failures_reported_together(checker: ContractChecker) -> None:
    """All failing dimensions are reported, not just the first one."""
    skill = _skill(ContractAssertion(
        sig=SigAssertion(timeout_ms=999_999),
        beh=BehAssertion(preconditions=["unicorn_present"]),
        res=ResAssertion(actuators=["arm"]),  # missing gripper
    ))
    failures = checker.check_skill(skill)
    dims = [f.split(":")[0] for f in failures]
    assert "sig.timeout" in dims
    assert "beh.preconditions" in dims
    assert "res.actuators" in dims


def test_partial_claim_only_checks_provided_dimensions(checker: ContractChecker) -> None:
    """Claiming only Sig leaves Beh/Res untouched."""
    skill = _skill(ContractAssertion(sig=SigAssertion(timeout_ms=999_999)))
    failures = checker.check_skill(skill)
    assert len(failures) == 1
    assert failures[0].startswith("sig.timeout")

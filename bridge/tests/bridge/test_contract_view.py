"""Tests for _ECMContractView — the 6-dimensional translation of an ECM JSON.

The translation layer keeps the ECM JSON files in their on-disk layout
and produces the canonical 6-dim view that the per-dimension checks consume.
These tests pin the field mapping so a future JSON-format migration cannot
silently change semantics.
"""

from __future__ import annotations

import pytest

from bridge.app.aeros.contract import (
    ContractChecker,
    _build_view,
    _normalise_risk_level,
)


@pytest.fixture()
def checker() -> ContractChecker:
    return ContractChecker()


def test_view_built_for_every_registered_contract(checker: ContractChecker) -> None:
    """Every shipped ECM contract must produce a non-None view."""
    for cap in ["manipulation.grasp", "manipulation.place", "perception.locate_object",
                "navigation.move_to"]:
        view = checker.view(cap)
        assert view is not None, f"missing view for {cap}"
        assert view.capability == cap


def test_grasp_view_field_mapping(checker: ContractChecker) -> None:
    """grasp_and_place.json -> 6-dim view: pin every field translation."""
    v = checker.view("manipulation.grasp")
    assert v is not None
    assert v.ecm_name == "ManipulationECM"
    assert v.contract_version == "1.0.0"
    # Sig: timeout_seconds * 1000
    assert v.timeout_ms == 30_000
    # Beh: preconditions/postconditions dict keys -> frozenset
    assert v.preconditions == frozenset({
        "object_detected", "gripper_clear", "target_pose_reachable", "payload_kg_max",
    })
    assert v.postconditions == frozenset({"object_at_target", "gripper_clear"})
    # Res: required_sensors/required_actuators -> frozenset
    assert v.required_sensors == frozenset({"wrist_camera", "force_torque_sensor"})
    assert v.required_actuators == frozenset({"arm", "gripper"})
    # Perm: risk_profile.default_risk_level
    assert v.default_risk_level == "medium"
    assert v.default_risk_score == 2
    # Rec: recovery_actions -> frozenset
    assert v.recovery_actions == frozenset({"open_gripper", "retract_arm"})


def test_navigation_view_low_risk(checker: ContractChecker) -> None:
    v = checker.view("navigation.move_to")
    assert v is not None
    assert v.default_risk_level == "low"
    assert v.default_risk_score == 1
    assert v.timeout_ms == 60_000
    assert v.required_actuators == frozenset({"drive_base"})
    # Navigation has no required actuators that overlap with manipulation.
    assert "gripper" not in v.required_actuators


def test_view_permissive_defaults_for_partial_contract() -> None:
    """A contract with only `capability` should still load with permissive defaults."""
    v = _build_view({"capability": "minimal.cap", "ecm_name": "MinimalECM"})
    assert v.capability == "minimal.cap"
    assert v.ecm_name == "MinimalECM"
    assert v.contract_version == "0.0.0"
    assert v.timeout_ms is None
    assert v.preconditions == frozenset()
    assert v.postconditions == frozenset()
    assert v.required_sensors == frozenset()
    assert v.required_actuators == frozenset()
    assert v.default_risk_level is None
    assert v.default_risk_score == 0
    assert v.recovery_actions == frozenset()


def test_view_tolerates_malformed_fields() -> None:
    """Wrong types in a contract JSON resolve to permissive defaults, not crashes."""
    v = _build_view({
        "capability": "weird.cap",
        "preconditions": "not_a_dict",  # malformed
        "postconditions": ["also_wrong"],
        "required_sensors": "not_a_list",  # malformed
        "risk_profile": {"default_risk_level": "ULTRA_DANGEROUS"},  # not in enum
        "timeout_seconds": -10,  # negative -> rejected
    })
    assert v.preconditions == frozenset()
    assert v.postconditions == frozenset()
    assert v.required_sensors == frozenset()
    assert v.default_risk_level is None
    assert v.timeout_ms is None


def test_normalise_risk_level_round_trip() -> None:
    assert _normalise_risk_level("low") == "low"
    assert _normalise_risk_level("MEDIUM") == "medium"
    assert _normalise_risk_level("Critical") == "critical"
    assert _normalise_risk_level("invalid") is None
    assert _normalise_risk_level(None) is None
    assert _normalise_risk_level(42) is None


def test_view_for_unknown_capability_is_none(checker: ContractChecker) -> None:
    assert checker.view("does.not.exist") is None


def test_view_raw_payload_retained(checker: ContractChecker) -> None:
    """Raw JSON dict is kept on the view so future checks can read fields not
    yet promoted into the 6-dim view (e.g. risk-escalation triggers)."""
    v = checker.view("manipulation.grasp")
    assert v is not None
    assert v.raw["risk_profile"]["escalate_if"]["payload_kg_gt"] == 3.0

"""Tests for the ECMContract six-dimensional data model."""

from __future__ import annotations

import pytest

from aeros.governance.contracts.model import (
    BehavioralAssumption,
    ECMContract,
    FunctionalSignature,
    PermissionBoundary,
    RecoverySemantics,
    ResourceRequirement,
    VersionCompatibility,
)


class TestFunctionalSignature:
    def test_defaults(self) -> None:
        sig = FunctionalSignature()
        assert sig.skills == ()
        assert sig.inputs == {}
        assert sig.outputs == {}

    def test_with_values(self) -> None:
        sig = FunctionalSignature(
            skills=("nav.go", "nav.stop"),
            inputs={"target": "Position"},
            outputs={"arrived": "bool"},
        )
        assert "nav.go" in sig.skills
        assert sig.inputs["target"] == "Position"
        assert sig.outputs["arrived"] == "bool"

    def test_immutable(self) -> None:
        sig = FunctionalSignature(skills=("nav.go",))
        with pytest.raises((AttributeError, TypeError)):
            sig.skills = ("nav.stop",)  # type: ignore[misc]


class TestBehavioralAssumption:
    def test_defaults(self) -> None:
        ba = BehavioralAssumption()
        assert ba.preconditions == ()
        assert ba.postconditions == ()
        assert ba.invariants == ()

    def test_immutable(self) -> None:
        ba = BehavioralAssumption(preconditions=("powered on",))
        with pytest.raises((AttributeError, TypeError)):
            ba.preconditions = ()  # type: ignore[misc]


class TestResourceRequirement:
    def test_defaults(self) -> None:
        rr = ResourceRequirement()
        assert rr.cpu == "low"
        assert rr.memory_mb == 256
        assert rr.sensors == ()
        assert rr.actuators == ()
        assert rr.network is False

    def test_custom_values(self) -> None:
        rr = ResourceRequirement(cpu="high", memory_mb=1024, sensors=("lidar",), network=True)
        assert rr.cpu == "high"
        assert rr.memory_mb == 1024
        assert "lidar" in rr.sensors
        assert rr.network is True


class TestPermissionBoundary:
    def test_defaults(self) -> None:
        pb = PermissionBoundary()
        assert pb.allowed_ops == ()
        assert pb.denied_ops == ()
        assert pb.risk_level == "low"
        assert pb.zones == ()

    def test_immutable(self) -> None:
        pb = PermissionBoundary(risk_level="medium")
        with pytest.raises((AttributeError, TypeError)):
            pb.risk_level = "high"  # type: ignore[misc]


class TestRecoverySemantics:
    def test_defaults(self) -> None:
        rs = RecoverySemantics()
        assert rs.failure_modes == ()
        assert rs.recovery_strategies == ()
        assert rs.degradation_modes == ()


class TestVersionCompatibility:
    def test_defaults(self) -> None:
        vc = VersionCompatibility()
        assert vc.compatible_range == ">=0.0.0"
        assert vc.breaking_changes == ()
        assert vc.migration_notes == ()


class TestECMContract:
    def test_minimal_creation(self) -> None:
        c = ECMContract(name="test", version="1.0.0")
        assert c.name == "test"
        assert c.version == "1.0.0"
        # All dimension defaults present
        assert isinstance(c.functional, FunctionalSignature)
        assert isinstance(c.behavioral, BehavioralAssumption)
        assert isinstance(c.resources, ResourceRequirement)
        assert isinstance(c.permissions, PermissionBoundary)
        assert isinstance(c.recovery, RecoverySemantics)
        assert isinstance(c.compatibility, VersionCompatibility)

    def test_full_creation(self) -> None:
        c = ECMContract(
            name="navigate",
            version="2.1.0",
            functional=FunctionalSignature(skills=("nav.go",)),
            resources=ResourceRequirement(cpu="medium", memory_mb=512),
            permissions=PermissionBoundary(risk_level="medium"),
        )
        assert c.name == "navigate"
        assert c.resources.cpu == "medium"
        assert c.permissions.risk_level == "medium"

    def test_immutable(self) -> None:
        c = ECMContract(name="test", version="1.0.0")
        with pytest.raises((AttributeError, TypeError)):
            c.name = "other"  # type: ignore[misc]

    def test_different_instances_are_equal_when_same_data(self) -> None:
        c1 = ECMContract(name="x", version="1.0.0")
        c2 = ECMContract(name="x", version="1.0.0")
        assert c1 == c2

"""Tests for the CompatibilityChecker: install, invoke, compose, upgrade checks."""

from __future__ import annotations

import pytest

from aeros.governance.contracts.checker import CompatibilityChecker
from aeros.governance.contracts.model import (
    ECMContract,
    FunctionalSignature,
    PermissionBoundary,
    ResourceRequirement,
    VersionCompatibility,
)
from aeros.governance.policy.parser import CompareExpr, LiteralExpr, PolicyRule, PolicySet
from aeros.governance.types import EvalContext, RuntimeState, Severity


@pytest.fixture
def checker() -> CompatibilityChecker:
    return CompatibilityChecker()


def _runtime(
    sensors: list[str] | None = None,
    actuators: list[str] | None = None,
    max_risk: str = "high",
    installed_versions: dict[str, str] | None = None,
) -> RuntimeState:
    """Build a RuntimeState with the given hardware and config."""
    world_state = {
        "sensors": sensors or [],
        "actuators": actuators or [],
        "max_risk_level": max_risk,
        "installed_versions": installed_versions or {},
    }
    return RuntimeState(world_state=world_state)


def _contract(
    name: str = "test",
    version: str = "1.0.0",
    sensors: tuple[str, ...] = (),
    actuators: tuple[str, ...] = (),
    risk_level: str = "low",
    allowed_ops: tuple[str, ...] = (),
    denied_ops: tuple[str, ...] = (),
    skills: tuple[str, ...] = (),
    inputs: dict[str, str] | None = None,
    outputs: dict[str, str] | None = None,
    compatible_range: str = ">=0.0.0",
    breaking_changes: tuple[str, ...] = (),
) -> ECMContract:
    return ECMContract(
        name=name,
        version=version,
        functional=FunctionalSignature(
            skills=skills,
            inputs=inputs or {},
            outputs=outputs or {},
        ),
        resources=ResourceRequirement(sensors=sensors, actuators=actuators),
        permissions=PermissionBoundary(
            allowed_ops=allowed_ops, denied_ops=denied_ops, risk_level=risk_level
        ),
        compatibility=VersionCompatibility(
            compatible_range=compatible_range,
            breaking_changes=breaking_changes,
        ),
    )


# ============================================================
# install_check
# ============================================================


class TestInstallCheck:
    def test_all_resources_available(self, checker: CompatibilityChecker) -> None:
        """All required sensors/actuators present should yield compatible result."""
        c = _contract(sensors=("lidar",), actuators=("base",))
        rt = _runtime(sensors=["lidar", "camera"], actuators=["base", "arm"])
        result = checker.install_check(c, rt)
        assert result.compatible is True
        assert not any("SENSOR_UNAVAILABLE" in msg for msg in result.issues)

    def test_missing_sensor_fails(self, checker: CompatibilityChecker) -> None:
        """Missing required sensor should cause incompatibility."""
        c = _contract(sensors=("lidar",))
        rt = _runtime(sensors=["camera"])  # lidar absent
        result = checker.install_check(c, rt)
        assert result.compatible is False
        assert any("lidar" in msg for msg in result.issues)

    def test_missing_actuator_fails(self, checker: CompatibilityChecker) -> None:
        """Missing required actuator should cause incompatibility."""
        c = _contract(actuators=("arm",))
        rt = _runtime(actuators=["base"])  # arm absent
        result = checker.install_check(c, rt)
        assert result.compatible is False
        assert any("arm" in msg for msg in result.issues)

    def test_risk_level_within_limit(self, checker: CompatibilityChecker) -> None:
        """Contract risk within system maximum should be compatible."""
        c = _contract(risk_level="medium")
        rt = _runtime(max_risk="high")
        result = checker.install_check(c, rt)
        assert result.compatible is True

    def test_risk_level_exceeded(self, checker: CompatibilityChecker) -> None:
        """Contract risk exceeding system maximum should be incompatible."""
        c = _contract(risk_level="critical")
        rt = _runtime(max_risk="medium")
        result = checker.install_check(c, rt)
        assert result.compatible is False
        assert any("risk" in msg.lower() for msg in result.issues)
        assert result.severity == Severity.CRITICAL

    def test_no_requirements_always_passes(self, checker: CompatibilityChecker) -> None:
        """Contract with no resource requirements should always be compatible."""
        c = _contract()
        rt = _runtime()
        result = checker.install_check(c, rt)
        assert result.compatible is True

    def test_unrelated_installed_ecm_does_not_cause_false_mismatch(
        self, checker: CompatibilityChecker
    ) -> None:
        """Regression: installed ECMs with versions outside compatible_range should not fail.

        install_check must not compare every installed ECM against the contract's
        compatible_range — that would produce false incompatibilities for unrelated modules.
        """
        # Contract requires sensors only; compatible_range is narrow.
        c = _contract(sensors=("lidar",), compatible_range=">=1.0.0, <1.1.0")
        # Runtime has the required sensor but an installed ECM at version 0.5.0
        # (outside the range).  Should still be compatible.
        rt = _runtime(
            sensors=["lidar"],
            installed_versions={"other_ecm": "0.5.0"},
        )
        result = checker.install_check(c, rt)
        assert result.compatible is True
        assert not any("VERSION_RANGE_MISMATCH" in msg for msg in result.issues)


# ============================================================
# invoke_check
# ============================================================


class TestInvokeCheck:
    def _policy_set(self, rules: list[tuple[str, str, str]]) -> PolicySet:
        """Build a PolicySet from (name, pattern, action) triples with always-true condition."""
        _true_ast = LiteralExpr(value=True)
        policy_rules = tuple(
            PolicyRule(
                name=n,
                capability_pattern=p,
                condition="true",
                condition_ast=_true_ast,
                action=a,
            )
            for n, p, a in rules
        )
        return PolicySet(rules=policy_rules)

    def test_skill_allowed_by_policy(self, checker: CompatibilityChecker) -> None:
        """Unconditional allow rule should result in compatible=True."""
        ps = self._policy_set([("allow-nav", "navigate.go_to", "allow")])
        ctx = EvalContext()
        result = checker.invoke_check("navigate.go_to", ctx, ps)
        assert result.compatible is True

    def test_skill_denied_by_policy(self, checker: CompatibilityChecker) -> None:
        """Unconditional deny rule should result in compatible=False with deny message."""
        ps = self._policy_set([("deny-nav", "navigate.go_to", "deny")])
        ctx = EvalContext()
        result = checker.invoke_check("navigate.go_to", ctx, ps)
        assert result.compatible is False
        assert result.issues  # at least one issue message present

    def test_skill_not_in_policy_is_allowed_with_suggestion(
        self, checker: CompatibilityChecker
    ) -> None:
        """No matching rule should result in compatible=True with a suggestion."""
        ps = PolicySet()  # empty rules
        ctx = EvalContext()
        result = checker.invoke_check("some.skill", ctx, ps)
        assert result.compatible is True
        assert result.suggestions  # suggests adding an explicit rule

    def test_wildcard_pattern_deny(self, checker: CompatibilityChecker) -> None:
        """Wildcard deny pattern should deny matching skills."""
        ps = self._policy_set([("deny-all-nav", "navigate.*", "deny")])
        ctx = EvalContext()
        result = checker.invoke_check("navigate.stop", ctx, ps)
        assert result.compatible is False

    def test_wildcard_pattern_allow(self, checker: CompatibilityChecker) -> None:
        """Wildcard allow pattern should allow any skill."""
        ps = self._policy_set([("allow-all", "*", "allow")])
        ctx = EvalContext()
        result = checker.invoke_check("anything.skill", ctx, ps)
        assert result.compatible is True

    def test_conditional_deny_not_triggered_when_condition_false(
        self, checker: CompatibilityChecker
    ) -> None:
        """Regression: deny rule with condition 'risk_level == high' must NOT deny
        when the actual context has risk_level='low'."""
        high_risk_deny_ast = CompareExpr(field="risk_level", op="==", value="high")
        deny_rule = PolicyRule(
            name="deny-high-risk",
            capability_pattern="navigate.*",
            condition="risk_level == 'high'",
            condition_ast=high_risk_deny_ast,
            action="deny",
        )
        ps = PolicySet(rules=(deny_rule,))
        # Low-risk context — the deny condition is false, so the skill must be allowed.
        low_risk_ctx = EvalContext(risk_level="low")
        result = checker.invoke_check("navigate.go_to", low_risk_ctx, ps)
        assert result.compatible is True, "Conditional deny should not fire when risk_level='low'"

    def test_conditional_deny_triggered_when_condition_true(
        self, checker: CompatibilityChecker
    ) -> None:
        """Deny rule with condition 'risk_level == high' MUST deny when context matches."""
        high_risk_deny_ast = CompareExpr(field="risk_level", op="==", value="high")
        deny_rule = PolicyRule(
            name="deny-high-risk",
            capability_pattern="navigate.*",
            condition="risk_level == 'high'",
            condition_ast=high_risk_deny_ast,
            action="deny",
        )
        ps = PolicySet(rules=(deny_rule,))
        high_risk_ctx = EvalContext(risk_level="high")
        result = checker.invoke_check("navigate.go_to", high_risk_ctx, ps)
        assert result.compatible is False, "Conditional deny should fire when risk_level='high'"


# ============================================================
# compose_check
# ============================================================


class TestComposeCheck:
    def test_compatible_interface(self, checker: CompatibilityChecker) -> None:
        """Matching input/output types should produce no TYPE_MISMATCH issue."""
        a = _contract(name="a", outputs={"pos": "Position"})
        b = _contract(name="b", inputs={"pos": "Position"})
        result = checker.compose_check(a, b)
        assert result.compatible is True
        assert not any("type" in msg.lower() for msg in result.issues)

    def test_type_mismatch_fails(self, checker: CompatibilityChecker) -> None:
        """Mismatched input/output types should produce incompatibility."""
        a = _contract(name="a", outputs={"pos": "Position"})
        b = _contract(name="b", inputs={"pos": "String"})
        result = checker.compose_check(a, b)
        assert result.compatible is False
        assert any("type" in msg.lower() or "pos" in msg.lower() for msg in result.issues)

    def test_shared_actuator_conflict(self, checker: CompatibilityChecker) -> None:
        """Two ECMs sharing an actuator should be incompatible."""
        a = _contract(name="a", actuators=("arm",))
        b = _contract(name="b", actuators=("arm",))
        result = checker.compose_check(a, b)
        assert result.compatible is False
        assert any("arm" in msg for msg in result.issues)

    def test_no_shared_actuators_ok(self, checker: CompatibilityChecker) -> None:
        """Non-overlapping actuators should not produce any conflict."""
        a = _contract(name="a", actuators=("arm",))
        b = _contract(name="b", actuators=("base",))
        result = checker.compose_check(a, b)
        assert not any("arm" in msg and "base" in msg for msg in result.issues)

    def test_permission_conflict_allowed_vs_denied(self, checker: CompatibilityChecker) -> None:
        """Op allowed in A but denied in B should flag a PERMISSION_CONFLICT."""
        a = _contract(name="a", allowed_ops=("drive",))
        b = _contract(name="b", denied_ops=("drive",))
        result = checker.compose_check(a, b)
        assert any("drive" in msg for msg in result.issues)

    def test_no_permission_conflict(self, checker: CompatibilityChecker) -> None:
        """Non-overlapping allowed ops should not flag any conflict."""
        a = _contract(name="a", allowed_ops=("navigate",))
        b = _contract(name="b", allowed_ops=("grasp",))
        result = checker.compose_check(a, b)
        assert not any("navigate" in msg and "grasp" in msg for msg in result.issues)


# ============================================================
# upgrade_check
# ============================================================


class TestUpgradeCheck:
    def test_patch_change_no_issues(self, checker: CompatibilityChecker) -> None:
        """Non-breaking patch change should be compatible with PATCH suggestion."""
        old = _contract(version="1.0.0", skills=("nav.go",))
        new = _contract(version="1.0.1", skills=("nav.go",))
        result = checker.upgrade_check(old, new)
        assert result.compatible is True
        assert "PATCH" in result.suggestions[0]

    def test_minor_change_new_skill(self, checker: CompatibilityChecker) -> None:
        """Adding a skill should be compatible with MINOR suggestion."""
        old = _contract(version="1.0.0", skills=("nav.go",))
        new = _contract(version="1.1.0", skills=("nav.go", "nav.stop"))
        result = checker.upgrade_check(old, new)
        assert result.compatible is True
        assert "MINOR" in result.suggestions[0]

    def test_major_skill_removed(self, checker: CompatibilityChecker) -> None:
        """Removing a skill should be incompatible with MAJOR suggestion."""
        old = _contract(version="1.0.0", skills=("nav.go", "nav.stop"))
        new = _contract(version="2.0.0", skills=("nav.go",))
        result = checker.upgrade_check(old, new)
        assert result.compatible is False
        assert any("nav.stop" in msg for msg in result.issues)
        assert "MAJOR" in result.suggestions[0]

    def test_permission_expanded_is_warning(self, checker: CompatibilityChecker) -> None:
        """Adding permissions should be compatible but flag expansion warning."""
        old = _contract(version="1.0.0", allowed_ops=("nav.go",))
        new = _contract(version="1.1.0", allowed_ops=("nav.go", "nav.arm"))
        result = checker.upgrade_check(old, new)
        assert result.compatible is True  # warning, not error
        assert any("nav.arm" in msg for msg in result.issues)

    def test_resource_increase_is_warning(self, checker: CompatibilityChecker) -> None:
        """Increasing memory should be compatible but flag a warning."""
        old = _contract(version="1.0.0")
        new = ECMContract(
            name="test",
            version="1.0.1",
            resources=ResourceRequirement(memory_mb=1024),  # was 256 by default
        )
        result = checker.upgrade_check(old, new)
        assert any("memory" in msg.lower() or "Memory" in msg for msg in result.issues)
        assert result.compatible is True

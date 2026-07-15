"""CompatibilityChecker: four-type contract compatibility checker."""

from __future__ import annotations

import logging
from dataclasses import dataclass

from aeros.governance.contracts.model import ECMContract
from aeros.governance.contracts.semver import SemverEngine
from aeros.governance.policy.evaluator import _eval_condition
from aeros.governance.policy.parser import PolicySet
from aeros.governance.types import ContractCheckResult, EvalContext, RuntimeState, Severity

logger = logging.getLogger(__name__)

_RISK_RANK = {"low": 1, "medium": 2, "high": 3, "critical": 4}
_CPU_RANK = {"low": 1, "medium": 2, "high": 3}

_semver = SemverEngine()


@dataclass(frozen=True)
class CompatibilityIssue:
    """A single compatibility issue found during contract checking."""

    code: str
    message: str
    severity: Severity = Severity.WARNING


# Backward-compatible alias so that existing imports of CheckResult still work.
CheckResult = ContractCheckResult


def _max_severity(issues: list[CompatibilityIssue]) -> Severity:
    """Return the highest severity from a list of issues, or INFO if empty."""
    order = [Severity.INFO, Severity.WARNING, Severity.ERROR, Severity.CRITICAL]
    if not issues:
        return Severity.INFO
    return max(issues, key=lambda i: order.index(i.severity)).severity


class CompatibilityChecker:
    """Runs four types of ECM contract compatibility checks."""

    # ------------------------------------------------------------------ #
    # install_check                                                         #
    # ------------------------------------------------------------------ #

    def install_check(
        self, contract: ECMContract, runtime_state: RuntimeState
    ) -> ContractCheckResult:
        """Check if an ECM contract is compatible with current runtime state.

        Validates sensor/actuator availability, risk level, and version range.
        """
        issues: list[CompatibilityIssue] = []
        suggestions: list[str] = []

        # Available hardware is stored in runtime world_state under "sensors" / "actuators"
        available_sensors: set[str] = set(runtime_state.world_state.get("sensors", []))
        available_actuators: set[str] = set(runtime_state.world_state.get("actuators", []))
        system_max_risk: str = str(runtime_state.world_state.get("max_risk_level", "high"))

        # Sensor availability
        for sensor in contract.resources.sensors:
            if sensor not in available_sensors:
                issues.append(
                    CompatibilityIssue(
                        code="SENSOR_UNAVAILABLE",
                        message=f"Required sensor '{sensor}' is not available at runtime",
                        severity=Severity.ERROR,
                    )
                )

        # Actuator availability
        for actuator in contract.resources.actuators:
            if actuator not in available_actuators:
                issues.append(
                    CompatibilityIssue(
                        code="ACTUATOR_UNAVAILABLE",
                        message=f"Required actuator '{actuator}' is not available at runtime",
                        severity=Severity.ERROR,
                    )
                )

        # Risk level check
        contract_rank = _RISK_RANK.get(contract.permissions.risk_level, 1)
        system_rank = _RISK_RANK.get(system_max_risk, 3)
        if contract_rank > system_rank:
            issues.append(
                CompatibilityIssue(
                    code="RISK_LEVEL_EXCEEDED",
                    message=(
                        f"Contract risk level '{contract.permissions.risk_level}' "
                        f"exceeds system maximum '{system_max_risk}'"
                    ),
                    severity=Severity.CRITICAL,
                )
            )
            suggestions.append(f"Reduce risk_level to '{system_max_risk}' or lower in the contract")

        # NOTE: Version-range checks against installed ECMs were removed because the
        # current contract model has no explicit dependency declarations.  Checking
        # every installed ECM against one contract's compatible_range produced false
        # incompatibilities for unrelated modules.  Re-introduce this check once
        # explicit dependency fields are added to ECMContract.

        compatible = not any(i.severity in (Severity.ERROR, Severity.CRITICAL) for i in issues)
        logger.debug(
            "install_check '%s': compatible=%s issues=%d",
            contract.name,
            compatible,
            len(issues),
        )
        return ContractCheckResult(
            compatible=compatible,
            check_type="install",
            issues=tuple(i.message for i in issues),
            suggestions=tuple(suggestions),
            severity=_max_severity(issues),
        )

    # ------------------------------------------------------------------ #
    # invoke_check                                                          #
    # ------------------------------------------------------------------ #

    def invoke_check(
        self, skill: str, context: EvalContext, policy_set: PolicySet
    ) -> ContractCheckResult:
        """Check if invoking a skill is permitted given context and policies.

        Uses PolicyEvaluator condition evaluation so that conditional deny rules
        (e.g. ``risk_level == 'high'``) are only applied when the condition is
        actually true in the supplied EvalContext.
        Falls back to implicit allow with a suggestion when no rule matches.
        """
        issues: list[CompatibilityIssue] = []
        suggestions: list[str] = []

        # Evaluate policy rules that match the skill *and* whose condition holds.
        deny_reasons: list[str] = []
        matched = False

        for rule in policy_set.rules:
            if not self._skill_matches_pattern(skill, rule.capability_pattern):
                continue
            # Evaluate the rule's condition against the supplied context.
            if not _eval_condition(rule.condition_ast, context):
                continue
            matched = True
            if rule.action.lower() == "deny":
                deny_reasons.append(rule.name)

        if deny_reasons:
            issues.append(
                CompatibilityIssue(
                    code="POLICY_DENY",
                    message=f"Skill '{skill}' denied by policy rules: {deny_reasons}",
                    severity=Severity.ERROR,
                )
            )

        compatible = not bool(deny_reasons)
        if not matched:
            # No policies matched — skill is implicitly allowed but note it
            suggestions.append(
                f"No policy rule matched skill '{skill}'; add an explicit allow rule"
            )

        logger.debug("invoke_check '%s': compatible=%s", skill, compatible)
        return ContractCheckResult(
            compatible=compatible,
            check_type="invoke",
            issues=tuple(i.message for i in issues),
            suggestions=tuple(suggestions),
            severity=_max_severity(issues),
        )

    @staticmethod
    def _skill_matches_pattern(skill: str, pattern: str) -> bool:
        """Check whether a skill name matches a capability pattern.

        Supports '*' as a wildcard suffix (e.g., "navigate.*").
        """
        if pattern == "*":
            return True
        if pattern.endswith(".*"):
            prefix = pattern[:-2]
            return skill == prefix or skill.startswith(prefix + ".")
        return skill == pattern

    # ------------------------------------------------------------------ #
    # compose_check                                                         #
    # ------------------------------------------------------------------ #

    def compose_check(self, ecm_a: ECMContract, ecm_b: ECMContract) -> ContractCheckResult:
        """Check if two ECM contracts can be composed (A feeds into B).

        Checks interface type compatibility, exclusive actuator conflicts, and
        permission conflicts (A's allowed ops vs B's denied ops and vice versa).
        """
        issues: list[CompatibilityIssue] = []
        suggestions: list[str] = []

        # Interface check: A's outputs should be compatible with B's inputs
        a_outputs = ecm_a.functional.outputs
        b_inputs = ecm_b.functional.inputs

        for param_name, b_type in b_inputs.items():
            if param_name in a_outputs:
                a_type = a_outputs[param_name]
                if a_type != b_type:
                    issues.append(
                        CompatibilityIssue(
                            code="TYPE_MISMATCH",
                            message=(
                                f"Output '{param_name}' from '{ecm_a.name}' has type "
                                f"'{a_type}' but '{ecm_b.name}' expects '{b_type}'"
                            ),
                            severity=Severity.ERROR,
                        )
                    )
                    suggestions.append(
                        f"Ensure '{param_name}' type matches between {ecm_a.name} and {ecm_b.name}"
                    )

        # Exclusive actuator conflict: same actuator claimed by both ECMs
        a_actuators = set(ecm_a.resources.actuators)
        b_actuators = set(ecm_b.resources.actuators)
        shared_actuators = a_actuators & b_actuators
        for actuator in shared_actuators:
            issues.append(
                CompatibilityIssue(
                    code="ACTUATOR_CONFLICT",
                    message=(
                        f"Actuator '{actuator}' is claimed by both "
                        f"'{ecm_a.name}' and '{ecm_b.name}'"
                    ),
                    severity=Severity.ERROR,
                )
            )
            suggestions.append(
                f"Only one ECM should own actuator '{actuator}'; use delegation instead"
            )

        # Permission conflict: op allowed in A but explicitly denied in B and vice versa
        a_allowed = set(ecm_a.permissions.allowed_ops)
        b_denied = set(ecm_b.permissions.denied_ops)
        conflicting_ab = a_allowed & b_denied
        for op in conflicting_ab:
            issues.append(
                CompatibilityIssue(
                    code="PERMISSION_CONFLICT",
                    message=(
                        f"Operation '{op}' is allowed by '{ecm_a.name}' "
                        f"but denied by '{ecm_b.name}'"
                    ),
                    severity=Severity.WARNING,
                )
            )

        b_allowed = set(ecm_b.permissions.allowed_ops)
        a_denied = set(ecm_a.permissions.denied_ops)
        conflicting_ba = b_allowed & a_denied
        for op in conflicting_ba:
            issues.append(
                CompatibilityIssue(
                    code="PERMISSION_CONFLICT",
                    message=(
                        f"Operation '{op}' is allowed by '{ecm_b.name}' "
                        f"but denied by '{ecm_a.name}'"
                    ),
                    severity=Severity.WARNING,
                )
            )

        compatible = not any(i.severity in (Severity.ERROR, Severity.CRITICAL) for i in issues)
        logger.debug(
            "compose_check '%s' + '%s': compatible=%s issues=%d",
            ecm_a.name,
            ecm_b.name,
            compatible,
            len(issues),
        )
        return ContractCheckResult(
            compatible=compatible,
            check_type="compose",
            issues=tuple(i.message for i in issues),
            suggestions=tuple(suggestions),
            severity=_max_severity(issues),
        )

    # ------------------------------------------------------------------ #
    # upgrade_check                                                         #
    # ------------------------------------------------------------------ #

    def upgrade_check(self, old: ECMContract, new: ECMContract) -> ContractCheckResult:
        """Check if upgrading from old to new ECM contract is safe.

        Detects: removed skills (breaking), permission expansion (security),
        and increased resource requirements.
        """
        issues: list[CompatibilityIssue] = []
        suggestions: list[str] = []

        old_skills = set(old.functional.skills)
        new_skills = set(new.functional.skills)

        # Removed skills are breaking changes
        for skill in old_skills - new_skills:
            issues.append(
                CompatibilityIssue(
                    code="SKILL_REMOVED",
                    message=f"Skill '{skill}' present in old contract is removed in new",
                    severity=Severity.CRITICAL,
                )
            )
            suggestions.append(f"Add migration path or deprecation notice for skill '{skill}'")

        # Permission expansion is a security concern
        old_allowed = set(old.permissions.allowed_ops)
        new_allowed = set(new.permissions.allowed_ops)
        expanded_ops = new_allowed - old_allowed
        for op in expanded_ops:
            issues.append(
                CompatibilityIssue(
                    code="PERMISSION_EXPANDED",
                    message=f"New contract adds permission for '{op}' not present in old",
                    severity=Severity.WARNING,
                )
            )

        old_risk = _RISK_RANK.get(old.permissions.risk_level, 1)
        new_risk = _RISK_RANK.get(new.permissions.risk_level, 1)
        if new_risk > old_risk:
            issues.append(
                CompatibilityIssue(
                    code="RISK_LEVEL_INCREASED",
                    message=(
                        f"Risk level increased from '{old.permissions.risk_level}' "
                        f"to '{new.permissions.risk_level}'"
                    ),
                    severity=Severity.WARNING,
                )
            )

        # Resource requirement increase
        old_cpu = _CPU_RANK.get(old.resources.cpu, 1)
        new_cpu = _CPU_RANK.get(new.resources.cpu, 1)
        if new_cpu > old_cpu:
            issues.append(
                CompatibilityIssue(
                    code="CPU_REQUIREMENT_INCREASED",
                    message=(
                        f"CPU requirement increased from '{old.resources.cpu}' "
                        f"to '{new.resources.cpu}'"
                    ),
                    severity=Severity.WARNING,
                )
            )

        if new.resources.memory_mb > old.resources.memory_mb:
            issues.append(
                CompatibilityIssue(
                    code="MEMORY_REQUIREMENT_INCREASED",
                    message=(
                        f"Memory requirement increased from {old.resources.memory_mb}MB "
                        f"to {new.resources.memory_mb}MB"
                    ),
                    severity=Severity.WARNING,
                )
            )

        # Determine recommended semver bump
        has_breaking = any(i.code == "SKILL_REMOVED" for i in issues)
        has_minor = bool(new_skills - old_skills or expanded_ops)

        if has_breaking:
            suggestions.insert(0, "Recommend MAJOR version bump due to breaking changes")
        elif has_minor:
            suggestions.insert(0, "Recommend MINOR version bump for additive changes")
        else:
            suggestions.insert(0, "Recommend PATCH version bump for non-breaking changes")

        compatible = not any(i.severity == Severity.CRITICAL for i in issues)
        logger.debug(
            "upgrade_check '%s' -> '%s': compatible=%s",
            old.version,
            new.version,
            compatible,
        )
        return ContractCheckResult(
            compatible=compatible,
            check_type="upgrade",
            issues=tuple(i.message for i in issues),
            suggestions=tuple(suggestions),
            severity=_max_severity(issues),
        )

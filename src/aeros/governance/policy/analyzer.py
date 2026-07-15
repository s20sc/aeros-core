"""PolicyAnalyzer: static analysis of policy sets for conflicts and gaps."""

from __future__ import annotations

import fnmatch
import logging
from dataclasses import dataclass
from itertools import combinations

from aeros.governance.policy.parser import PolicyRule, PolicySet

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Conflict:
    """Two rules that can match the same capability with different actions."""

    rule_a: PolicyRule
    rule_b: PolicyRule
    reason: str


@dataclass(frozen=True)
class Gap:
    """A capability not covered by any policy rule."""

    capability: str
    reason: str


@dataclass(frozen=True)
class DeadRule:
    """A rule that can never be reached because a higher-priority rule always wins."""

    rule: PolicyRule
    shadowed_by: PolicyRule
    reason: str


@dataclass(frozen=True)
class OverDeny:
    """A rule that always denies a capability, potentially too aggressively."""

    rule: PolicyRule
    capability: str
    reason: str


@dataclass(frozen=True)
class AnalysisReport:
    """Result of static policy analysis."""

    conflicts: tuple[tuple[PolicyRule, PolicyRule], ...] = ()
    gaps: tuple[str, ...] = ()
    dead_rules: tuple[PolicyRule, ...] = ()
    over_denies: tuple[PolicyRule, ...] = ()


def _patterns_can_overlap(pat_a: str, pat_b: str) -> bool:
    """Heuristic: check whether two glob patterns can match the same string.

    Uses bidirectional fnmatch probe: if one pattern matches the other
    (when the other is interpreted as a literal), they likely overlap.
    Also handles the case where both are the same or one is '*'.
    """
    if pat_a == pat_b:
        return True
    if pat_a == "*" or pat_b == "*":
        return True
    # Check if either pattern matches the other as a literal (proxy for overlap)
    if fnmatch.fnmatch(pat_b.replace("*", "x").replace("?", "y"), pat_a):
        return True
    if fnmatch.fnmatch(pat_a.replace("*", "x").replace("?", "y"), pat_b):
        return True
    return False


class PolicyAnalyzer:
    """Performs static analysis on a PolicySet to detect issues."""

    def detect_conflicts(self, policy_set: PolicySet) -> list[Conflict]:
        """Detect pairs of rules with overlapping patterns but different actions.

        Two rules conflict when:
        - Their capability patterns can match the same capability.
        - They have different actions (could produce different decisions).
        """
        conflicts: list[Conflict] = []
        for rule_a, rule_b in combinations(policy_set.rules, 2):
            if rule_a.action == rule_b.action:
                continue
            if _patterns_can_overlap(rule_a.capability_pattern, rule_b.capability_pattern):
                reason = (
                    f"Rules '{rule_a.name}' ({rule_a.action}) and "
                    f"'{rule_b.name}' ({rule_b.action}) may match the same capability"
                )
                conflicts.append(Conflict(rule_a=rule_a, rule_b=rule_b, reason=reason))
        logger.debug("detect_conflicts: found %d conflicts", len(conflicts))
        return conflicts

    def detect_gaps(self, policy_set: PolicySet, capabilities: list[str]) -> list[Gap]:
        """Detect capabilities with no matching rule in the policy set.

        A gap means the capability falls through to the default allow,
        which may be unintentional.
        """
        gaps: list[Gap] = []
        for cap in capabilities:
            matched = any(
                fnmatch.fnmatch(cap, rule.capability_pattern) for rule in policy_set.rules
            )
            if not matched:
                gaps.append(
                    Gap(
                        capability=cap,
                        reason=f"Capability '{cap}' has no matching policy rule",
                    )
                )
        logger.debug("detect_gaps: found %d gaps", len(gaps))
        return gaps

    def detect_dead_rules(self, policy_set: PolicySet) -> list[DeadRule]:
        """Detect rules that are shadowed by a higher-priority rule with the same pattern.

        A rule is dead when a rule with higher priority covers the same
        capability pattern and has an unconditional (literal true) condition,
        making the lower rule unreachable.
        """
        dead: list[DeadRule] = []
        # Rules are already sorted by priority descending in PolicySet
        rules = list(policy_set.rules)
        for i, rule in enumerate(rules):
            for higher_rule in rules[:i]:
                # Check if higher_rule covers the same pattern
                if not _patterns_can_overlap(
                    higher_rule.capability_pattern, rule.capability_pattern
                ):
                    continue
                # If the higher rule has condition "true" and same or broader pattern,
                # the lower rule can never be reached for capabilities it covers
                if higher_rule.condition.strip().lower() == "true":
                    reason = (
                        f"Rule '{rule.name}' (priority={rule.priority}) is shadowed by "
                        f"'{higher_rule.name}' (priority={higher_rule.priority}) "
                        f"which has an unconditional 'true' condition"
                    )
                    dead.append(DeadRule(rule=rule, shadowed_by=higher_rule, reason=reason))
                    break
        logger.debug("detect_dead_rules: found %d dead rules", len(dead))
        return dead

    def detect_over_deny(self, policy_set: PolicySet, capabilities: list[str]) -> list[OverDeny]:
        """Detect deny rules that apply unconditionally to known capabilities.

        Over-deny occurs when a deny rule with condition 'true' matches
        a specific known capability, making that capability always denied.
        """
        over_denies: list[OverDeny] = []
        deny_rules = [r for r in policy_set.rules if r.action == "deny"]
        for rule in deny_rules:
            if rule.condition.strip().lower() != "true":
                continue
            for cap in capabilities:
                if fnmatch.fnmatch(cap, rule.capability_pattern):
                    reason = f"Rule '{rule.name}' unconditionally denies capability '{cap}'"
                    over_denies.append(OverDeny(rule=rule, capability=cap, reason=reason))
        logger.debug("detect_over_deny: found %d over-denies", len(over_denies))
        return over_denies

    def analyze(self, policy_set: PolicySet, capabilities: list[str]) -> AnalysisReport:
        """Run all static analyses and return a consolidated report.

        Analyzes for conflicts, capability gaps, dead/shadowed rules,
        and unconditional deny rules on known capabilities.
        """
        conflicts = self.detect_conflicts(policy_set)
        gaps = self.detect_gaps(policy_set, capabilities)
        dead = self.detect_dead_rules(policy_set)
        over_denies = self.detect_over_deny(policy_set, capabilities)

        report = AnalysisReport(
            conflicts=tuple((c.rule_a, c.rule_b) for c in conflicts),
            gaps=tuple(g.capability for g in gaps),
            dead_rules=tuple(d.rule for d in dead),
            over_denies=tuple(o.rule for o in over_denies),
        )
        logger.info(
            "Analysis complete: %d conflicts, %d gaps, %d dead rules, %d over-denies",
            len(conflicts),
            len(gaps),
            len(dead),
            len(over_denies),
        )
        return report

"""Tests for PolicyAnalyzer: static analysis of PolicySet."""

from __future__ import annotations

import textwrap

import pytest

from aeros.governance.policy.analyzer import PolicyAnalyzer
from aeros.governance.policy.parser import PolicyParser

# ---------------------------------------------------------------------------
# Fixtures / helpers
# ---------------------------------------------------------------------------


@pytest.fixture()
def analyzer() -> PolicyAnalyzer:
    return PolicyAnalyzer()


@pytest.fixture()
def parser() -> PolicyParser:
    return PolicyParser()


FULL_YAML = textwrap.dedent("""\
    policies:
      - name: deny-high-risk
        capability: "*.cut"
        condition: "risk_level == 'high'"
        action: deny
        priority: 100

      - name: allow-navigation
        capability: "navigate.*"
        condition: "zone != 'restricted'"
        action: allow
        priority: 50

      - name: require-review-heavy
        capability: "grasp.*"
        condition: "payload_kg > 5.0"
        action: require_review
        priority: 80

      - name: degrade-sensor-failure
        capability: "*"
        condition: "sensor_status.camera == false"
        action: degrade
        priority: 90

      - name: default-allow
        capability: "*"
        condition: "true"
        action: allow
        priority: 0
""")


# ---------------------------------------------------------------------------
# detect_conflicts
# ---------------------------------------------------------------------------


class TestDetectConflicts:
    def test_no_conflict_in_disjoint_rules(
        self, analyzer: PolicyAnalyzer, parser: PolicyParser
    ) -> None:
        yaml = textwrap.dedent("""\
            policies:
              - name: rule-a
                capability: "navigate.*"
                condition: "true"
                action: allow
                priority: 10

              - name: rule-b
                capability: "grasp.*"
                condition: "true"
                action: deny
                priority: 10
        """)
        policy_set = parser.parse(yaml)
        # navigate.* and grasp.* don't overlap
        conflicts = analyzer.detect_conflicts(policy_set)
        assert len(conflicts) == 0

    def test_conflict_detected_overlapping_wildcard(
        self, analyzer: PolicyAnalyzer, parser: PolicyParser
    ) -> None:
        yaml = textwrap.dedent("""\
            policies:
              - name: allow-all
                capability: "*"
                condition: "true"
                action: allow
                priority: 10

              - name: deny-all
                capability: "*"
                condition: "true"
                action: deny
                priority: 20
        """)
        policy_set = parser.parse(yaml)
        conflicts = analyzer.detect_conflicts(policy_set)
        assert len(conflicts) >= 1

    def test_conflict_contains_correct_rule_names(
        self, analyzer: PolicyAnalyzer, parser: PolicyParser
    ) -> None:
        yaml = textwrap.dedent("""\
            policies:
              - name: allow-it
                capability: "arm.*"
                condition: "true"
                action: allow
                priority: 10

              - name: deny-it
                capability: "arm.*"
                condition: "true"
                action: deny
                priority: 20
        """)
        policy_set = parser.parse(yaml)
        conflicts = analyzer.detect_conflicts(policy_set)
        assert len(conflicts) == 1
        conflict = conflicts[0]
        names = {conflict.rule_a.name, conflict.rule_b.name}
        assert "allow-it" in names
        assert "deny-it" in names

    def test_same_action_no_conflict(self, analyzer: PolicyAnalyzer, parser: PolicyParser) -> None:
        yaml = textwrap.dedent("""\
            policies:
              - name: allow-a
                capability: "*"
                condition: "true"
                action: allow
                priority: 10

              - name: allow-b
                capability: "*"
                condition: "true"
                action: allow
                priority: 20
        """)
        policy_set = parser.parse(yaml)
        conflicts = analyzer.detect_conflicts(policy_set)
        assert len(conflicts) == 0

    def test_full_policy_set_has_conflicts(
        self, analyzer: PolicyAnalyzer, parser: PolicyParser
    ) -> None:
        """Full policy set has overlapping wildcard patterns with different actions."""
        policy_set = parser.parse(FULL_YAML)
        conflicts = analyzer.detect_conflicts(policy_set)
        # degrade(*) vs allow(*) vs deny(*.cut) etc. → should find some conflicts
        assert len(conflicts) >= 1


# ---------------------------------------------------------------------------
# detect_gaps
# ---------------------------------------------------------------------------


class TestDetectGaps:
    def test_no_gaps_when_wildcard_exists(
        self, analyzer: PolicyAnalyzer, parser: PolicyParser
    ) -> None:
        yaml = textwrap.dedent("""\
            policies:
              - name: catch-all
                capability: "*"
                condition: "true"
                action: allow
                priority: 0
        """)
        policy_set = parser.parse(yaml)
        gaps = analyzer.detect_gaps(policy_set, ["navigate.forward", "grasp.item"])
        assert len(gaps) == 0

    def test_gap_detected_for_unmatched_capability(
        self, analyzer: PolicyAnalyzer, parser: PolicyParser
    ) -> None:
        yaml = textwrap.dedent("""\
            policies:
              - name: navigate-only
                capability: "navigate.*"
                condition: "true"
                action: allow
                priority: 10
        """)
        policy_set = parser.parse(yaml)
        gaps = analyzer.detect_gaps(policy_set, ["navigate.forward", "grasp.item"])
        gap_caps = [g.capability for g in gaps]
        assert "grasp.item" in gap_caps

    def test_no_gaps_empty_capability_list(
        self, analyzer: PolicyAnalyzer, parser: PolicyParser
    ) -> None:
        policy_set = parser.parse(FULL_YAML)
        gaps = analyzer.detect_gaps(policy_set, [])
        assert len(gaps) == 0

    def test_all_capabilities_are_gaps_when_no_rules(
        self, analyzer: PolicyAnalyzer, parser: PolicyParser
    ) -> None:
        policy_set = parser.parse("policies: []")
        gaps = analyzer.detect_gaps(policy_set, ["navigate.forward", "grasp.item"])
        gap_caps = {g.capability for g in gaps}
        assert gap_caps == {"navigate.forward", "grasp.item"}

    def test_partial_coverage(self, analyzer: PolicyAnalyzer, parser: PolicyParser) -> None:
        yaml = textwrap.dedent("""\
            policies:
              - name: nav
                capability: "navigate.*"
                condition: "true"
                action: allow
                priority: 10

              - name: grasp
                capability: "grasp.*"
                condition: "true"
                action: allow
                priority: 10
        """)
        policy_set = parser.parse(yaml)
        caps = ["navigate.forward", "grasp.item", "cut.wood"]
        gaps = analyzer.detect_gaps(policy_set, caps)
        gap_caps = [g.capability for g in gaps]
        assert "cut.wood" in gap_caps


# ---------------------------------------------------------------------------
# detect_dead_rules
# ---------------------------------------------------------------------------


class TestDetectDeadRules:
    def test_no_dead_rules_when_no_overlap(
        self, analyzer: PolicyAnalyzer, parser: PolicyParser
    ) -> None:
        yaml = textwrap.dedent("""\
            policies:
              - name: nav
                capability: "navigate.*"
                condition: "true"
                action: allow
                priority: 10

              - name: grasp
                capability: "grasp.*"
                condition: "true"
                action: allow
                priority: 5
        """)
        policy_set = parser.parse(yaml)
        dead = analyzer.detect_dead_rules(policy_set)
        assert len(dead) == 0

    def test_dead_rule_shadowed_by_unconditional_higher_priority(
        self, analyzer: PolicyAnalyzer, parser: PolicyParser
    ) -> None:
        yaml = textwrap.dedent("""\
            policies:
              - name: catch-all-first
                capability: "*"
                condition: "true"
                action: allow
                priority: 100

              - name: specific-lower
                capability: "*"
                condition: "risk_level == 'high'"
                action: deny
                priority: 10
        """)
        policy_set = parser.parse(yaml)
        dead = analyzer.detect_dead_rules(policy_set)
        dead_names = {d.rule.name for d in dead}
        assert "specific-lower" in dead_names

    def test_conditional_higher_does_not_shadow(
        self, analyzer: PolicyAnalyzer, parser: PolicyParser
    ) -> None:
        """A conditional rule does NOT shadow a lower-priority rule."""
        yaml = textwrap.dedent("""\
            policies:
              - name: conditional-high
                capability: "*"
                condition: "risk_level == 'high'"
                action: deny
                priority: 100

              - name: lower-allow
                capability: "*"
                condition: "true"
                action: allow
                priority: 10
        """)
        policy_set = parser.parse(yaml)
        dead = analyzer.detect_dead_rules(policy_set)
        # conditional-high doesn't shadow lower-allow
        dead_names = {r.name for r in dead}
        assert "lower-allow" not in dead_names


# ---------------------------------------------------------------------------
# detect_over_deny
# ---------------------------------------------------------------------------


class TestDetectOverDeny:
    def test_over_deny_detected_for_unconditional_deny(
        self, analyzer: PolicyAnalyzer, parser: PolicyParser
    ) -> None:
        yaml = textwrap.dedent("""\
            policies:
              - name: block-navigate
                capability: "navigate.*"
                condition: "true"
                action: deny
                priority: 10
        """)
        policy_set = parser.parse(yaml)
        over_denies = analyzer.detect_over_deny(policy_set, ["navigate.forward"])
        assert len(over_denies) >= 1
        assert over_denies[0].capability == "navigate.forward"

    def test_no_over_deny_for_conditional_rule(
        self, analyzer: PolicyAnalyzer, parser: PolicyParser
    ) -> None:
        yaml = textwrap.dedent("""\
            policies:
              - name: deny-if-high
                capability: "*"
                condition: "risk_level == 'high'"
                action: deny
                priority: 10
        """)
        policy_set = parser.parse(yaml)
        over_denies = analyzer.detect_over_deny(policy_set, ["navigate.forward"])
        assert len(over_denies) == 0

    def test_no_over_deny_for_allow_rules(
        self, analyzer: PolicyAnalyzer, parser: PolicyParser
    ) -> None:
        yaml = textwrap.dedent("""\
            policies:
              - name: allow-all
                capability: "*"
                condition: "true"
                action: allow
                priority: 0
        """)
        policy_set = parser.parse(yaml)
        over_denies = analyzer.detect_over_deny(policy_set, ["navigate.forward"])
        assert len(over_denies) == 0


# ---------------------------------------------------------------------------
# analyze (comprehensive)
# ---------------------------------------------------------------------------


class TestAnalyze:
    def test_analyze_returns_report(self, analyzer: PolicyAnalyzer, parser: PolicyParser) -> None:
        policy_set = parser.parse(FULL_YAML)
        capabilities = ["navigate.forward", "grasp.item", "arm.cut", "unknown.cmd"]
        report = analyzer.analyze(policy_set, capabilities)
        # Should return an AnalysisReport without errors
        assert hasattr(report, "conflicts")
        assert hasattr(report, "gaps")
        assert hasattr(report, "dead_rules")
        assert hasattr(report, "over_denies")

    def test_analyze_detects_gap_for_uncovered_capability(
        self, analyzer: PolicyAnalyzer, parser: PolicyParser
    ) -> None:
        yaml = textwrap.dedent("""\
            policies:
              - name: nav-only
                capability: "navigate.*"
                condition: "true"
                action: allow
                priority: 10
        """)
        policy_set = parser.parse(yaml)
        report = analyzer.analyze(policy_set, ["navigate.forward", "grasp.item"])
        assert "grasp.item" in report.gaps

    def test_analyze_empty_policy_set(self, analyzer: PolicyAnalyzer, parser: PolicyParser) -> None:
        policy_set = parser.parse("policies: []")
        report = analyzer.analyze(policy_set, ["navigate.forward"])
        assert report.conflicts == ()
        assert "navigate.forward" in report.gaps
        assert report.dead_rules == ()
        assert report.over_denies == ()

    def test_analyze_full_policy_set_no_exceptions(
        self, analyzer: PolicyAnalyzer, parser: PolicyParser
    ) -> None:
        """Full analysis on the reference policy set should not raise."""
        policy_set = parser.parse(FULL_YAML)
        caps = ["navigate.forward", "grasp.heavy", "arm.cut", "rotate.base"]
        report = analyzer.analyze(policy_set, caps)
        # degrade(*) and default-allow(*) conflict
        assert len(report.conflicts) >= 1
        # all capabilities covered by wildcard "*"
        assert len(report.gaps) == 0

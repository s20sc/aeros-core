"""Tests for PolicyParser: YAML → PolicySet parsing."""

from __future__ import annotations

import textwrap
from pathlib import Path

import pytest

from aeros.governance.policy.parser import (
    CompareExpr,
    LiteralExpr,
    LogicalExpr,
    PolicyParser,
    PolicySet,
    _parse_condition,
)

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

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


@pytest.fixture()
def parser() -> PolicyParser:
    return PolicyParser()


@pytest.fixture()
def full_policy_set(parser: PolicyParser) -> PolicySet:
    return parser.parse(FULL_YAML)


# ---------------------------------------------------------------------------
# Basic parsing tests
# ---------------------------------------------------------------------------


class TestParseBasic:
    def test_parses_five_rules(self, full_policy_set: PolicySet) -> None:
        assert len(full_policy_set.rules) == 5

    def test_rules_sorted_by_priority_desc(self, full_policy_set: PolicySet) -> None:
        priorities = [r.priority for r in full_policy_set.rules]
        assert priorities == sorted(priorities, reverse=True)

    def test_rule_names_present(self, full_policy_set: PolicySet) -> None:
        names = {r.name for r in full_policy_set.rules}
        assert "deny-high-risk" in names
        assert "default-allow" in names

    def test_rule_actions(self, full_policy_set: PolicySet) -> None:
        rule_map = {r.name: r for r in full_policy_set.rules}
        assert rule_map["deny-high-risk"].action == "deny"
        assert rule_map["allow-navigation"].action == "allow"
        assert rule_map["require-review-heavy"].action == "require_review"
        assert rule_map["degrade-sensor-failure"].action == "degrade"

    def test_capability_patterns(self, full_policy_set: PolicySet) -> None:
        rule_map = {r.name: r for r in full_policy_set.rules}
        assert rule_map["deny-high-risk"].capability_pattern == "*.cut"
        assert rule_map["allow-navigation"].capability_pattern == "navigate.*"


class TestParseEmpty:
    def test_empty_yaml_returns_empty_policy_set(self, parser: PolicyParser) -> None:
        result = parser.parse("")
        assert isinstance(result, PolicySet)
        assert result.rules == ()

    def test_empty_policies_list(self, parser: PolicyParser) -> None:
        result = parser.parse("policies: []")
        assert result.rules == ()

    def test_policies_key_missing(self, parser: PolicyParser) -> None:
        result = parser.parse("{}")
        assert result.rules == ()


class TestParseErrors:
    def test_invalid_yaml_raises_value_error(self, parser: PolicyParser) -> None:
        with pytest.raises(ValueError, match="Invalid YAML"):
            parser.parse(":\n  bad: [unclosed")

    def test_missing_name_raises_value_error(self, parser: PolicyParser) -> None:
        yaml = textwrap.dedent("""\
            policies:
              - capability: "*"
                condition: "true"
                action: allow
        """)
        with pytest.raises(ValueError, match="missing or invalid 'name'"):
            parser.parse(yaml)

    def test_missing_capability_raises_value_error(self, parser: PolicyParser) -> None:
        yaml = textwrap.dedent("""\
            policies:
              - name: test
                condition: "true"
                action: allow
        """)
        with pytest.raises(ValueError, match="missing or invalid 'capability'"):
            parser.parse(yaml)

    def test_missing_action_raises_value_error(self, parser: PolicyParser) -> None:
        yaml = textwrap.dedent("""\
            policies:
              - name: test
                capability: "*"
                condition: "true"
        """)
        with pytest.raises(ValueError, match="missing or invalid 'action'"):
            parser.parse(yaml)

    def test_invalid_action_raises_value_error(self, parser: PolicyParser) -> None:
        yaml = textwrap.dedent("""\
            policies:
              - name: test
                capability: "*"
                condition: "true"
                action: explode
        """)
        with pytest.raises(ValueError, match="unknown action"):
            parser.parse(yaml)

    def test_non_list_policies_raises_value_error(self, parser: PolicyParser) -> None:
        with pytest.raises(ValueError, match="must be a list"):
            parser.parse("policies: not-a-list")


class TestParseFile:
    def test_parse_file_works(self, parser: PolicyParser, tmp_path: Path) -> None:
        p = tmp_path / "policy.yaml"
        p.write_text(FULL_YAML, encoding="utf-8")
        policy_set = parser.parse_file(p)
        assert len(policy_set.rules) == 5


# ---------------------------------------------------------------------------
# Condition expression AST tests
# ---------------------------------------------------------------------------


class TestConditionParseLiteral:
    def test_literal_true(self) -> None:
        expr = _parse_condition("true")
        assert isinstance(expr, LiteralExpr)
        assert expr.value is True

    def test_literal_false(self) -> None:
        expr = _parse_condition("false")
        assert isinstance(expr, LiteralExpr)
        assert expr.value is False

    def test_literal_true_uppercase(self) -> None:
        expr = _parse_condition("TRUE")
        assert isinstance(expr, LiteralExpr)
        assert expr.value is True


class TestConditionParseCompare:
    def test_string_equality(self) -> None:
        expr = _parse_condition("risk_level == 'high'")
        assert isinstance(expr, CompareExpr)
        assert expr.field == "risk_level"
        assert expr.op == "=="
        assert expr.value == "high"

    def test_string_inequality(self) -> None:
        expr = _parse_condition("zone != 'restricted'")
        assert isinstance(expr, CompareExpr)
        assert expr.field == "zone"
        assert expr.op == "!="
        assert expr.value == "restricted"

    def test_numeric_greater_than(self) -> None:
        expr = _parse_condition("payload_kg > 5.0")
        assert isinstance(expr, CompareExpr)
        assert expr.field == "payload_kg"
        assert expr.op == ">"
        assert expr.value == pytest.approx(5.0)

    def test_numeric_less_than_or_equal(self) -> None:
        expr = _parse_condition("time_hour <= 18")
        assert isinstance(expr, CompareExpr)
        assert expr.op == "<="
        assert expr.value == pytest.approx(18.0)

    def test_nested_field_access(self) -> None:
        expr = _parse_condition("sensor_status.camera == false")
        assert isinstance(expr, CompareExpr)
        assert expr.field == "sensor_status.camera"
        assert expr.value is False


class TestConditionParseLogical:
    def test_and_expression(self) -> None:
        expr = _parse_condition("risk_level == 'high' and zone != 'safe'")
        assert isinstance(expr, LogicalExpr)
        assert expr.op == "and"
        assert len(expr.children) == 2

    def test_or_expression(self) -> None:
        expr = _parse_condition("risk_level == 'high' or payload_kg > 10.0")
        assert isinstance(expr, LogicalExpr)
        assert expr.op == "or"
        assert len(expr.children) == 2

    def test_not_expression(self) -> None:
        expr = _parse_condition("not risk_level == 'high'")
        assert isinstance(expr, LogicalExpr)
        assert expr.op == "not"
        assert len(expr.children) == 1

    def test_and_children_are_compare(self) -> None:
        expr = _parse_condition("payload_kg > 5.0 and zone == 'active'")
        assert isinstance(expr, LogicalExpr)
        assert isinstance(expr.children[0], CompareExpr)
        assert isinstance(expr.children[1], CompareExpr)


class TestConditionParseWildcardCapability:
    def test_wildcard_pattern_in_rule(self, parser: PolicyParser) -> None:
        yaml = textwrap.dedent("""\
            policies:
              - name: catch-all
                capability: "*"
                condition: "true"
                action: allow
                priority: 0
        """)
        policy_set = parser.parse(yaml)
        assert policy_set.rules[0].capability_pattern == "*"

    def test_prefix_wildcard_pattern(self, parser: PolicyParser) -> None:
        yaml = textwrap.dedent("""\
            policies:
              - name: navigate-all
                capability: "navigate.*"
                condition: "true"
                action: allow
                priority: 10
        """)
        policy_set = parser.parse(yaml)
        assert policy_set.rules[0].capability_pattern == "navigate.*"

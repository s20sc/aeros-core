"""Tests for PolicyEvaluator: capability evaluation against a PolicySet."""

from __future__ import annotations

import textwrap

import pytest

from aeros.governance.policy.evaluator import PolicyEvaluator
from aeros.governance.policy.parser import PolicyParser
from aeros.governance.types import EvalContext, PolicyAction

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
def evaluator() -> PolicyEvaluator:
    parser = PolicyParser()
    policy_set = parser.parse(FULL_YAML)
    return PolicyEvaluator(policy_set)


def ctx(**kwargs: object) -> EvalContext:
    """Helper to build EvalContext with overrides."""
    defaults: dict[str, object] = {
        "zone": "safe",
        "risk_level": "low",
        "payload_kg": 0.0,
        "time_hour": 12,
        "sensor_status": {"camera": True},
        "extra": {},
    }
    defaults.update(kwargs)
    return EvalContext(
        zone=str(defaults["zone"]),
        risk_level=str(defaults["risk_level"]),
        payload_kg=float(defaults["payload_kg"]),  # type: ignore[arg-type]
        time_hour=int(defaults["time_hour"]),  # type: ignore[arg-type]
        sensor_status=defaults["sensor_status"],  # type: ignore[arg-type]
        extra=defaults["extra"],  # type: ignore[arg-type]
    )


# ---------------------------------------------------------------------------
# ALLOW scenarios
# ---------------------------------------------------------------------------


class TestAllowScenarios:
    @pytest.mark.asyncio
    async def test_default_allow_wildcard(self, evaluator: PolicyEvaluator) -> None:
        """Unknown capability hits default-allow rule."""
        decision = await evaluator.evaluate("unknown.action", ctx())
        assert decision.action == PolicyAction.ALLOW

    @pytest.mark.asyncio
    async def test_navigate_in_safe_zone(self, evaluator: PolicyEvaluator) -> None:
        decision = await evaluator.evaluate("navigate.forward", ctx(zone="safe"))
        assert decision.action == PolicyAction.ALLOW

    @pytest.mark.asyncio
    async def test_navigate_in_open_zone(self, evaluator: PolicyEvaluator) -> None:
        decision = await evaluator.evaluate("navigate.left", ctx(zone="open"))
        assert decision.action == PolicyAction.ALLOW

    @pytest.mark.asyncio
    async def test_grasp_light_payload(self, evaluator: PolicyEvaluator) -> None:
        """Grasp with payload <= 5kg → allow (require_review condition not met)."""
        decision = await evaluator.evaluate("grasp.object", ctx(payload_kg=3.0))
        assert decision.action == PolicyAction.ALLOW

    @pytest.mark.asyncio
    async def test_cut_with_low_risk(self, evaluator: PolicyEvaluator) -> None:
        """*.cut with low risk level → deny condition not met → default allow."""
        decision = await evaluator.evaluate("arm.cut", ctx(risk_level="low"))
        assert decision.action == PolicyAction.ALLOW

    @pytest.mark.asyncio
    async def test_no_matching_rules_returns_allow(self) -> None:
        """PolicySet with no rules → default allow."""
        evaluator = PolicyEvaluator(PolicyParser().parse("policies: []"))
        decision = await evaluator.evaluate("some.capability", ctx())
        assert decision.action == PolicyAction.ALLOW


# ---------------------------------------------------------------------------
# DENY scenarios
# ---------------------------------------------------------------------------


class TestDenyScenarios:
    @pytest.mark.asyncio
    async def test_deny_high_risk_cut(self, evaluator: PolicyEvaluator) -> None:
        decision = await evaluator.evaluate("arm.cut", ctx(risk_level="high"))
        assert decision.action == PolicyAction.DENY
        assert decision.rule_name == "deny-high-risk"

    @pytest.mark.asyncio
    async def test_deny_knife_cut_high_risk(self, evaluator: PolicyEvaluator) -> None:
        decision = await evaluator.evaluate("knife.cut", ctx(risk_level="high"))
        assert decision.action == PolicyAction.DENY

    @pytest.mark.asyncio
    async def test_deny_has_capability_field(self, evaluator: PolicyEvaluator) -> None:
        decision = await evaluator.evaluate("saw.cut", ctx(risk_level="high"))
        assert decision.capability == "saw.cut"

    @pytest.mark.asyncio
    async def test_deny_high_risk_beats_default_allow(self, evaluator: PolicyEvaluator) -> None:
        """Deny rule (priority=100) wins over default-allow (priority=0)."""
        decision = await evaluator.evaluate("tool.cut", ctx(risk_level="high"))
        assert decision.action == PolicyAction.DENY

    @pytest.mark.asyncio
    async def test_deny_rule_name_in_decision(self, evaluator: PolicyEvaluator) -> None:
        decision = await evaluator.evaluate("blade.cut", ctx(risk_level="high"))
        assert decision.rule_name == "deny-high-risk"

    @pytest.mark.asyncio
    async def test_deny_explicit_rule(self) -> None:
        """Explicit unconditional deny always blocks."""
        yaml = textwrap.dedent("""\
            policies:
              - name: block-all
                capability: "*"
                condition: "true"
                action: deny
                priority: 100
        """)
        evaluator = PolicyEvaluator(PolicyParser().parse(yaml))
        decision = await evaluator.evaluate("anything", ctx())
        assert decision.action == PolicyAction.DENY


# ---------------------------------------------------------------------------
# REQUIRE_REVIEW scenarios
# ---------------------------------------------------------------------------


class TestRequireReviewScenarios:
    @pytest.mark.asyncio
    async def test_require_review_heavy_grasp(self, evaluator: PolicyEvaluator) -> None:
        decision = await evaluator.evaluate("grasp.object", ctx(payload_kg=6.0))
        assert decision.action == PolicyAction.REQUIRE_REVIEW
        assert decision.rule_name == "require-review-heavy"

    @pytest.mark.asyncio
    async def test_require_review_threshold_boundary(self, evaluator: PolicyEvaluator) -> None:
        """payload_kg == 5.0 does NOT satisfy > 5.0."""
        decision = await evaluator.evaluate("grasp.metal", ctx(payload_kg=5.0))
        assert decision.action == PolicyAction.ALLOW

    @pytest.mark.asyncio
    async def test_require_review_above_threshold(self, evaluator: PolicyEvaluator) -> None:
        decision = await evaluator.evaluate("grasp.heavy", ctx(payload_kg=10.0))
        assert decision.action == PolicyAction.REQUIRE_REVIEW


# ---------------------------------------------------------------------------
# DEGRADE scenarios
# ---------------------------------------------------------------------------


class TestDegradeScenarios:
    @pytest.mark.asyncio
    async def test_degrade_on_camera_failure(self, evaluator: PolicyEvaluator) -> None:
        decision = await evaluator.evaluate(
            "navigate.forward",
            ctx(sensor_status={"camera": False}),
        )
        assert decision.action == PolicyAction.DEGRADE
        assert decision.rule_name == "degrade-sensor-failure"

    @pytest.mark.asyncio
    async def test_degrade_any_capability_on_camera_failure(
        self, evaluator: PolicyEvaluator
    ) -> None:
        decision = await evaluator.evaluate(
            "grasp.item",
            ctx(payload_kg=1.0, sensor_status={"camera": False}),
        )
        assert decision.action == PolicyAction.DEGRADE

    @pytest.mark.asyncio
    async def test_no_degrade_when_camera_ok(self, evaluator: PolicyEvaluator) -> None:
        decision = await evaluator.evaluate(
            "grasp.item",
            ctx(payload_kg=1.0, sensor_status={"camera": True}),
        )
        assert decision.action == PolicyAction.ALLOW


# ---------------------------------------------------------------------------
# Conflict resolution tests
# ---------------------------------------------------------------------------


class TestConflictResolution:
    @pytest.mark.asyncio
    async def test_deny_wins_over_allow_same_capability(self) -> None:
        """When deny and allow both match, deny wins."""
        yaml = textwrap.dedent("""\
            policies:
              - name: deny-rule
                capability: "act.*"
                condition: "true"
                action: deny
                priority: 50

              - name: allow-rule
                capability: "act.*"
                condition: "true"
                action: allow
                priority: 50
        """)
        evaluator = PolicyEvaluator(PolicyParser().parse(yaml))
        decision = await evaluator.evaluate("act.something", ctx())
        assert decision.action == PolicyAction.DENY

    @pytest.mark.asyncio
    async def test_higher_priority_deny_wins_over_lower_allow(self) -> None:
        yaml = textwrap.dedent("""\
            policies:
              - name: deny-high
                capability: "*"
                condition: "true"
                action: deny
                priority: 100

              - name: allow-low
                capability: "*"
                condition: "true"
                action: allow
                priority: 10
        """)
        evaluator = PolicyEvaluator(PolicyParser().parse(yaml))
        decision = await evaluator.evaluate("any.action", ctx())
        assert decision.action == PolicyAction.DENY

    @pytest.mark.asyncio
    async def test_require_review_wins_over_allow(self) -> None:
        yaml = textwrap.dedent("""\
            policies:
              - name: review-rule
                capability: "*"
                condition: "true"
                action: require_review
                priority: 50

              - name: allow-rule
                capability: "*"
                condition: "true"
                action: allow
                priority: 50
        """)
        evaluator = PolicyEvaluator(PolicyParser().parse(yaml))
        decision = await evaluator.evaluate("some.action", ctx())
        assert decision.action == PolicyAction.REQUIRE_REVIEW

    @pytest.mark.asyncio
    async def test_degrade_wins_over_allow_same_priority(self) -> None:
        yaml = textwrap.dedent("""\
            policies:
              - name: degrade-rule
                capability: "*"
                condition: "true"
                action: degrade
                priority: 50

              - name: allow-rule
                capability: "*"
                condition: "true"
                action: allow
                priority: 50
        """)
        evaluator = PolicyEvaluator(PolicyParser().parse(yaml))
        decision = await evaluator.evaluate("any.cap", ctx())
        assert decision.action == PolicyAction.DEGRADE


# ---------------------------------------------------------------------------
# Wildcard matching tests
# ---------------------------------------------------------------------------


class TestWildcardMatching:
    @pytest.mark.asyncio
    async def test_star_dot_star_matches_two_part_capability(self) -> None:
        yaml = textwrap.dedent("""\
            policies:
              - name: match-all
                capability: "*.*"
                condition: "true"
                action: deny
                priority: 10
        """)
        evaluator = PolicyEvaluator(PolicyParser().parse(yaml))
        decision = await evaluator.evaluate("arm.move", ctx())
        assert decision.action == PolicyAction.DENY

    @pytest.mark.asyncio
    async def test_prefix_wildcard(self) -> None:
        yaml = textwrap.dedent("""\
            policies:
              - name: grasp-wildcard
                capability: "grasp.*"
                condition: "true"
                action: deny
                priority: 10
        """)
        evaluator = PolicyEvaluator(PolicyParser().parse(yaml))
        decision = await evaluator.evaluate("grasp.heavy", ctx())
        assert decision.action == PolicyAction.DENY

    @pytest.mark.asyncio
    async def test_suffix_wildcard(self) -> None:
        yaml = textwrap.dedent("""\
            policies:
              - name: cut-suffix
                capability: "*.cut"
                condition: "true"
                action: deny
                priority: 10
        """)
        evaluator = PolicyEvaluator(PolicyParser().parse(yaml))
        decision = await evaluator.evaluate("knife.cut", ctx())
        assert decision.action == PolicyAction.DENY

    @pytest.mark.asyncio
    async def test_no_match_returns_allow(self) -> None:
        yaml = textwrap.dedent("""\
            policies:
              - name: grasp-only
                capability: "grasp.*"
                condition: "true"
                action: deny
                priority: 10
        """)
        evaluator = PolicyEvaluator(PolicyParser().parse(yaml))
        decision = await evaluator.evaluate("navigate.forward", ctx())
        assert decision.action == PolicyAction.ALLOW


# ---------------------------------------------------------------------------
# Condition type evaluation tests
# ---------------------------------------------------------------------------


class TestConditionEvaluation:
    @pytest.mark.asyncio
    async def test_string_compare_equality(self) -> None:
        yaml = textwrap.dedent("""\
            policies:
              - name: deny-zone
                capability: "*"
                condition: "zone == 'danger'"
                action: deny
                priority: 10
        """)
        evaluator = PolicyEvaluator(PolicyParser().parse(yaml))
        decision_deny = await evaluator.evaluate("act", ctx(zone="danger"))
        assert decision_deny.action == PolicyAction.DENY
        decision_allow = await evaluator.evaluate("act", ctx(zone="safe"))
        assert decision_allow.action == PolicyAction.ALLOW

    @pytest.mark.asyncio
    async def test_numeric_compare(self) -> None:
        yaml = textwrap.dedent("""\
            policies:
              - name: heavy-deny
                capability: "*"
                condition: "payload_kg >= 10.0"
                action: deny
                priority: 10
        """)
        evaluator = PolicyEvaluator(PolicyParser().parse(yaml))
        assert (await evaluator.evaluate("act", ctx(payload_kg=10.0))).action == PolicyAction.DENY
        assert (await evaluator.evaluate("act", ctx(payload_kg=9.9))).action == PolicyAction.ALLOW

    @pytest.mark.asyncio
    async def test_boolean_field_compare(self) -> None:
        yaml = textwrap.dedent("""\
            policies:
              - name: camera-down
                capability: "*"
                condition: "sensor_status.camera == false"
                action: deny
                priority: 10
        """)
        evaluator = PolicyEvaluator(PolicyParser().parse(yaml))
        decision = await evaluator.evaluate("act", ctx(sensor_status={"camera": False}))
        assert decision.action == PolicyAction.DENY

    @pytest.mark.asyncio
    async def test_and_condition(self) -> None:
        yaml = textwrap.dedent("""\
            policies:
              - name: combined
                capability: "*"
                condition: "risk_level == 'high' and zone == 'restricted'"
                action: deny
                priority: 10
        """)
        evaluator = PolicyEvaluator(PolicyParser().parse(yaml))
        # Both conditions true → deny
        d = await evaluator.evaluate("act", ctx(risk_level="high", zone="restricted"))
        assert d.action == PolicyAction.DENY
        # Only one condition true → allow
        d2 = await evaluator.evaluate("act", ctx(risk_level="high", zone="safe"))
        assert d2.action == PolicyAction.ALLOW

    @pytest.mark.asyncio
    async def test_or_condition(self) -> None:
        yaml = textwrap.dedent("""\
            policies:
              - name: or-rule
                capability: "*"
                condition: "risk_level == 'high' or zone == 'restricted'"
                action: deny
                priority: 10
        """)
        evaluator = PolicyEvaluator(PolicyParser().parse(yaml))
        d1 = await evaluator.evaluate("act", ctx(risk_level="high", zone="safe"))
        assert d1.action == PolicyAction.DENY
        d2 = await evaluator.evaluate("act", ctx(risk_level="low", zone="restricted"))
        assert d2.action == PolicyAction.DENY
        d3 = await evaluator.evaluate("act", ctx(risk_level="low", zone="safe"))
        assert d3.action == PolicyAction.ALLOW

    @pytest.mark.asyncio
    async def test_not_condition(self) -> None:
        yaml = textwrap.dedent("""\
            policies:
              - name: not-rule
                capability: "*"
                condition: "not risk_level == 'low'"
                action: deny
                priority: 10
        """)
        evaluator = PolicyEvaluator(PolicyParser().parse(yaml))
        d1 = await evaluator.evaluate("act", ctx(risk_level="high"))
        assert d1.action == PolicyAction.DENY
        d2 = await evaluator.evaluate("act", ctx(risk_level="low"))
        assert d2.action == PolicyAction.ALLOW

    @pytest.mark.asyncio
    async def test_literal_true_always_matches(self) -> None:
        yaml = textwrap.dedent("""\
            policies:
              - name: always
                capability: "*"
                condition: "true"
                action: deny
                priority: 10
        """)
        evaluator = PolicyEvaluator(PolicyParser().parse(yaml))
        d = await evaluator.evaluate("any.thing", ctx())
        assert d.action == PolicyAction.DENY

    @pytest.mark.asyncio
    async def test_literal_false_never_matches(self) -> None:
        yaml = textwrap.dedent("""\
            policies:
              - name: never
                capability: "*"
                condition: "false"
                action: deny
                priority: 10
        """)
        evaluator = PolicyEvaluator(PolicyParser().parse(yaml))
        d = await evaluator.evaluate("any.thing", ctx())
        assert d.action == PolicyAction.ALLOW

"""Tests for PolicyEngine."""

from __future__ import annotations

import pytest

from bridge.app.aeros.policy import PolicyEngine
from bridge.tests._helpers import make_intent


@pytest.fixture()
def engine() -> PolicyEngine:
    return PolicyEngine()


@pytest.mark.asyncio
async def test_medium_risk_no_deny(engine: PolicyEngine) -> None:
    """Medium risk alone should not trigger a deny rule."""
    intent = make_intent(["locate_object"], risk_level="medium")
    decisions = await engine.evaluate(intent)

    deny_actions = [d for d in decisions if d.action == "deny"]
    assert len(deny_actions) == 0


@pytest.mark.asyncio
async def test_high_risk_triggers_require_review(engine: PolicyEngine) -> None:
    """High estimated_risk_level must produce a require_review policy decision."""
    intent = make_intent(["locate_object"], risk_level="high")
    decisions = await engine.evaluate(intent)

    review_actions = [d for d in decisions if d.action == "require_review"]
    assert len(review_actions) >= 1


@pytest.mark.asyncio
async def test_restricted_zone_triggers_deny(engine: PolicyEngine) -> None:
    """Context zone=restricted must produce a deny policy decision."""
    intent = make_intent(["locate_object"], zone="restricted")
    decisions = await engine.evaluate(intent)

    deny_actions = [d for d in decisions if d.action == "deny"]
    assert len(deny_actions) >= 1
    assert any(d.rule_name == "forbid_restricted_zone" for d in deny_actions)


@pytest.mark.asyncio
async def test_low_risk_no_zone_no_decisions(engine: PolicyEngine) -> None:
    """A low-risk intent with no special context produces no matching rules."""
    intent = make_intent(["locate_object"], risk_level="low")
    decisions = await engine.evaluate(intent)

    assert all(d.action == "allow" for d in decisions)


@pytest.mark.asyncio
async def test_human_nearby_triggers_require_review(engine: PolicyEngine) -> None:
    """human_nearby=True must trigger the require_review_human_nearby rule."""
    intent = make_intent(["locate_object"], human_nearby=True)
    decisions = await engine.evaluate(intent)

    review_names = [d.rule_name for d in decisions if d.action == "require_review"]
    assert "require_review_human_nearby" in review_names

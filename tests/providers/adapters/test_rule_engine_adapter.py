"""Unit tests for RuleEngineAdapter."""

from __future__ import annotations

import asyncio

import pytest

from aeros.providers.adapters.rule_engine import Rule, RuleEngineAdapter
from aeros.providers.types import AEROSDecision, StructuredIntent

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

PICK_RULE = Rule(
    name="pick_cup_rule",
    condition={"object": "cup", "action": "pick"},
    skill_sequence=("pick",),
    ecm_id="pick_place_v1",
    parameters={"force": 5},
)

PLACE_RULE = Rule(
    name="place_box_rule",
    condition={"object": "box", "action": "place"},
    skill_sequence=("place",),
    ecm_id="pick_place_v1",
)

PICK_AND_MOVE_RULE = Rule(
    name="pick_and_move_rule",
    condition={"object": "cup", "action": "pick"},
    skill_sequence=("pick", "move"),
    ecm_id="motion_v2",
)


def _make_adapter(*rules: Rule) -> RuleEngineAdapter:
    return RuleEngineAdapter(rules=list(rules))


def _make_decision(intent_id: str) -> AEROSDecision:
    return AEROSDecision(intent_id=intent_id, verdict="allow", allowed_skills=["pick"])


# ---------------------------------------------------------------------------
# Tests: provider metadata
# ---------------------------------------------------------------------------


def test_provider_id() -> None:
    """provider_id must be 'rule-engine'."""
    adapter = _make_adapter()
    assert adapter.provider_id == "rule-engine"


def test_provider_version() -> None:
    """provider_version must be '1.0.0'."""
    adapter = _make_adapter()
    assert adapter.provider_version == "1.0.0"


# ---------------------------------------------------------------------------
# Tests: evaluate_rules
# ---------------------------------------------------------------------------


def test_matching_rule_returns_structured_intent() -> None:
    """evaluate_rules must return a StructuredIntent when a rule matches."""
    adapter = _make_adapter(PICK_RULE)
    world_state = {"object": "cup", "action": "pick"}
    result = adapter.evaluate_rules(world_state)
    assert isinstance(result, StructuredIntent)


def test_matching_rule_correct_skills() -> None:
    """Matched rule's skill_sequence must appear in proposed_skills."""
    adapter = _make_adapter(PICK_RULE)
    world_state = {"object": "cup", "action": "pick"}
    intent = adapter.evaluate_rules(world_state)
    assert intent is not None
    skill_ids = [s.skill_id for s in intent.proposed_skills]
    assert skill_ids == ["pick"]


def test_matching_rule_ecm_id_propagated() -> None:
    """ecm_id from the matched rule must appear in every proposed skill."""
    adapter = _make_adapter(PICK_RULE)
    intent = adapter.evaluate_rules({"object": "cup", "action": "pick"})
    assert intent is not None
    for skill in intent.proposed_skills:
        assert skill.ecm_id == "pick_place_v1"


def test_matching_rule_parameters_propagated() -> None:
    """Rule parameters must be transferred to proposed skills."""
    adapter = _make_adapter(PICK_RULE)
    intent = adapter.evaluate_rules({"object": "cup", "action": "pick"})
    assert intent is not None
    assert intent.proposed_skills[0].parameters["force"] == 5


def test_no_match_returns_none() -> None:
    """evaluate_rules must return None when no rule matches the world state."""
    adapter = _make_adapter(PICK_RULE)
    result = adapter.evaluate_rules({"object": "box", "action": "move"})
    assert result is None


def test_empty_rules_returns_none() -> None:
    """evaluate_rules on an adapter with no rules must return None."""
    adapter = _make_adapter()
    result = adapter.evaluate_rules({"object": "cup", "action": "pick"})
    assert result is None


def test_first_matching_rule_wins() -> None:
    """When multiple rules match, the first (by insertion order) must win."""
    adapter = _make_adapter(PICK_RULE, PICK_AND_MOVE_RULE)
    world_state = {"object": "cup", "action": "pick"}
    intent = adapter.evaluate_rules(world_state)
    assert intent is not None
    # PICK_RULE has skill_sequence=("pick",) — only one skill
    assert len(intent.proposed_skills) == 1
    assert intent.proposed_skills[0].skill_id == "pick"


def test_second_rule_matches_when_first_does_not() -> None:
    """When only the second rule matches, it must be returned."""
    adapter = _make_adapter(PICK_RULE, PLACE_RULE)
    world_state = {"object": "box", "action": "place"}
    intent = adapter.evaluate_rules(world_state)
    assert intent is not None
    assert intent.proposed_skills[0].skill_id == "place"


def test_multi_skill_sequence_rule() -> None:
    """A rule with multiple skills in sequence must produce all skills."""
    adapter = _make_adapter(PICK_AND_MOVE_RULE)
    intent = adapter.evaluate_rules({"object": "cup", "action": "pick"})
    assert intent is not None
    assert len(intent.proposed_skills) == 2
    assert intent.proposed_skills[0].skill_id == "pick"
    assert intent.proposed_skills[1].skill_id == "move"


def test_planner_id_on_intent() -> None:
    """StructuredIntent produced by rule engine must carry the adapter's provider_id."""
    adapter = _make_adapter(PICK_RULE)
    intent = adapter.evaluate_rules({"object": "cup", "action": "pick"})
    assert intent is not None
    assert intent.planner_id == "rule-engine"


# ---------------------------------------------------------------------------
# Tests: _matches — safety (no eval)
# ---------------------------------------------------------------------------


def test_matches_exact_equality() -> None:
    """_matches must return True for exact key-value equality."""
    adapter = _make_adapter()
    assert adapter._matches({"a": 1, "b": "x"}, {"a": 1, "b": "x", "c": 99})


def test_matches_partial_world_state() -> None:
    """_matches returns True when condition keys are a subset of world_state keys."""
    adapter = _make_adapter()
    assert adapter._matches({"a": 1}, {"a": 1, "extra": "value"})


def test_matches_returns_false_on_mismatch() -> None:
    """_matches returns False when any condition value doesn't match."""
    adapter = _make_adapter()
    assert not adapter._matches({"a": 1}, {"a": 2})


def test_matches_missing_key_returns_false() -> None:
    """_matches returns False when a condition key is absent from world_state."""
    adapter = _make_adapter()
    assert not adapter._matches({"missing_key": True}, {})


def test_matches_empty_condition_always_true() -> None:
    """An empty condition must match any world state (vacuously true)."""
    adapter = _make_adapter()
    assert adapter._matches({}, {"anything": "here"})


def test_matches_no_eval_injection() -> None:
    """_matches must treat expression strings as literal values, not eval them."""
    adapter = _make_adapter()
    # If eval() were used, "1+1" == "1+1" should not be 2
    assert not adapter._matches({"key": "1+1"}, {"key": 2})
    assert adapter._matches({"key": "1+1"}, {"key": "1+1"})


# ---------------------------------------------------------------------------
# Tests: add_rule
# ---------------------------------------------------------------------------


def test_add_rule_appended() -> None:
    """add_rule must append a new rule to the evaluation list."""
    adapter = _make_adapter()
    assert adapter.evaluate_rules({"object": "cup", "action": "pick"}) is None
    adapter.add_rule(PICK_RULE)
    result = adapter.evaluate_rules({"object": "cup", "action": "pick"})
    assert result is not None


# ---------------------------------------------------------------------------
# Tests: async queue behaviour
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_receive_decision_queued() -> None:
    """receive_decision must enqueue the decision for later retrieval."""
    adapter = _make_adapter(PICK_RULE)
    decision = _make_decision("test-intent-1")
    await adapter.receive_decision(decision)
    retrieved = await adapter.wait_for_decision(timeout=1.0)
    assert retrieved.decision_id == decision.decision_id


@pytest.mark.asyncio
async def test_wait_for_decision_timeout() -> None:
    """wait_for_decision must raise asyncio.TimeoutError when queue is empty."""
    adapter = _make_adapter()
    with pytest.raises(asyncio.TimeoutError):
        await adapter.wait_for_decision(timeout=0.05)

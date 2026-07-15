"""End-to-end integration tests: same scenario driven by all three adapters."""

from __future__ import annotations

import asyncio

import pytest

from aeros.providers.adapters.claude_llm import ClaudeLLMAdapter
from aeros.providers.adapters.openclaw import OpenClawAdapter
from aeros.providers.adapters.rule_engine import Rule, RuleEngineAdapter
from aeros.providers.feedback import FeedbackDispatcher
from aeros.providers.sdk import ProviderRegistry
from aeros.providers.types import AEROSDecision, StructuredIntent
from aeros.providers.validator import IntentValidator

# ---------------------------------------------------------------------------
# Shared scenario: "pick_and_place_cup"
# All three adapters must produce a StructuredIntent describing the same task.
# ---------------------------------------------------------------------------

OPENCLAW_PLAN = {
    "task": "pick and place the cup",
    "tool_calls": [
        {"name": "pick", "args": {"target": "cup"}, "ecm": "pick_place_v1"},
        {"name": "place", "args": {"location": "shelf"}, "ecm": "pick_place_v1"},
    ],
    "metadata": {"risk": "low"},
}

CLAUDE_TOOL_USE_BLOCK = {
    "type": "tool_use",
    "id": "toolu_e2e_001",
    "name": "submit_robot_intent",
    "input": {
        "goal": "pick and place the cup",
        "skills": [
            {"skill_id": "pick", "ecm_id": "pick_place_v1", "parameters": {"target": "cup"}},
            {"skill_id": "place", "ecm_id": "pick_place_v1", "parameters": {"location": "shelf"}},
        ],
    },
}

PICK_AND_PLACE_RULE = Rule(
    name="pick_and_place_cup",
    condition={"task": "pick_and_place_cup"},
    skill_sequence=("pick", "place"),
    ecm_id="pick_place_v1",
)

PICK_AND_PLACE_WORLD_STATE = {"task": "pick_and_place_cup"}


# ---------------------------------------------------------------------------
# Helper
# ---------------------------------------------------------------------------


def _validate_intent(intent: StructuredIntent) -> None:
    """Run JSON Schema validation on the intent; raise on failure."""
    validator = IntentValidator()
    raw = intent.model_dump()
    validated = validator.validate(raw)
    assert validated.intent_id == intent.intent_id


# ---------------------------------------------------------------------------
# Test 1: All three adapters produce valid StructuredIntent
# ---------------------------------------------------------------------------


@pytest.mark.integration
def test_all_adapters_produce_valid_intent() -> None:
    """OpenClaw, Claude, and RuleEngine must all produce schema-valid StructuredIntents."""
    openclaw = OpenClawAdapter()
    claude = ClaudeLLMAdapter()
    rule_engine = RuleEngineAdapter(rules=[PICK_AND_PLACE_RULE])

    openclaw_intent = openclaw.from_openclaw_plan(OPENCLAW_PLAN)
    claude_intent = claude.from_claude_tool_use(CLAUDE_TOOL_USE_BLOCK)
    rule_intent = rule_engine.evaluate_rules(PICK_AND_PLACE_WORLD_STATE)

    assert rule_intent is not None, "Rule engine should have matched the world state"

    for intent in (openclaw_intent, claude_intent, rule_intent):
        _validate_intent(intent)


@pytest.mark.integration
def test_all_adapters_have_correct_planner_ids() -> None:
    """Each adapter's planner_id must appear in the generated intent."""
    openclaw = OpenClawAdapter()
    claude = ClaudeLLMAdapter()
    rule_engine = RuleEngineAdapter(rules=[PICK_AND_PLACE_RULE])

    openclaw_intent = openclaw.from_openclaw_plan(OPENCLAW_PLAN)
    claude_intent = claude.from_claude_tool_use(CLAUDE_TOOL_USE_BLOCK)
    rule_intent = rule_engine.evaluate_rules(PICK_AND_PLACE_WORLD_STATE)

    assert rule_intent is not None
    assert openclaw_intent.planner_id == "openclaw"
    assert claude_intent.planner_id == "claude-llm"
    assert rule_intent.planner_id == "rule-engine"


@pytest.mark.integration
def test_all_adapters_produce_unique_intent_ids() -> None:
    """Each generated StructuredIntent must have a unique intent_id."""
    openclaw = OpenClawAdapter()
    claude = ClaudeLLMAdapter()
    rule_engine = RuleEngineAdapter(rules=[PICK_AND_PLACE_RULE])

    ids = {
        openclaw.from_openclaw_plan(OPENCLAW_PLAN).intent_id,
        claude.from_claude_tool_use(CLAUDE_TOOL_USE_BLOCK).intent_id,
        rule_engine.evaluate_rules(PICK_AND_PLACE_WORLD_STATE).intent_id,  # type: ignore[union-attr]
    }
    assert len(ids) == 3, "Each intent must have a globally unique intent_id"


# ---------------------------------------------------------------------------
# Test 2: FeedbackDispatcher delivers decisions to all three adapters
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.integration
async def test_feedback_dispatcher_delivers_to_all_adapters() -> None:
    """FeedbackDispatcher must route decisions to the correct adapter."""
    registry = ProviderRegistry()
    openclaw = OpenClawAdapter()
    claude = ClaudeLLMAdapter()
    rule_engine = RuleEngineAdapter(rules=[PICK_AND_PLACE_RULE])

    registry.register(openclaw)
    registry.register(claude)
    registry.register(rule_engine)

    dispatcher = FeedbackDispatcher(registry)

    # Generate intents and register them
    openclaw_intent = openclaw.from_openclaw_plan(OPENCLAW_PLAN)
    claude_intent = claude.from_claude_tool_use(CLAUDE_TOOL_USE_BLOCK)
    rule_intent = rule_engine.evaluate_rules(PICK_AND_PLACE_WORLD_STATE)
    assert rule_intent is not None

    dispatcher.register_intent(openclaw_intent)
    dispatcher.register_intent(claude_intent)
    dispatcher.register_intent(rule_intent)

    # Create decisions for each intent
    oc_decision = AEROSDecision(
        intent_id=openclaw_intent.intent_id,
        verdict="allow",
        allowed_skills=["pick", "place"],
    )
    cl_decision = AEROSDecision(
        intent_id=claude_intent.intent_id,
        verdict="allow",
        allowed_skills=["pick", "place"],
    )
    re_decision = AEROSDecision(
        intent_id=rule_intent.intent_id,
        verdict="allow",
        allowed_skills=["pick", "place"],
    )

    # Dispatch all decisions concurrently
    await asyncio.gather(
        dispatcher.dispatch_decision(oc_decision),
        dispatcher.dispatch_decision(cl_decision),
        dispatcher.dispatch_decision(re_decision),
    )

    # Each adapter's queue should have exactly one decision
    assert openclaw._decisions.qsize() == 1
    assert claude._decisions.qsize() == 1
    assert rule_engine._decisions.qsize() == 1

    # Retrieve and verify correctness
    received_oc = await openclaw.wait_for_decision(timeout=1.0)
    received_cl = await claude.wait_for_decision(timeout=1.0)
    received_re = await rule_engine.wait_for_decision(timeout=1.0)

    assert received_oc.intent_id == openclaw_intent.intent_id
    assert received_cl.intent_id == claude_intent.intent_id
    assert received_re.intent_id == rule_intent.intent_id


@pytest.mark.asyncio
@pytest.mark.integration
async def test_feedback_dispatcher_unknown_intent_does_not_raise() -> None:
    """Dispatching a decision for an unknown intent must log a warning, not raise."""
    registry = ProviderRegistry()
    dispatcher = FeedbackDispatcher(registry)

    orphan_decision = AEROSDecision(
        intent_id="no-such-intent",
        verdict="allow",
    )
    # Must complete without raising
    await dispatcher.dispatch_decision(orphan_decision)


@pytest.mark.integration
def test_adapter_registry_registers_all_three() -> None:
    """AdapterRegistry must register all three built-in adapters by default."""
    from aeros.providers.adapters import create_default_registry

    reg = create_default_registry()
    ids = reg.list_all()
    assert "openclaw" in ids
    assert "claude-llm" in ids
    assert "rule-engine" in ids

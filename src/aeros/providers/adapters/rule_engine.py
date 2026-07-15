"""Rule engine adapter: deterministic rule-based planner, no LLM required."""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass, field
from typing import Any

from aeros.providers.sdk import PlannerProvider
from aeros.providers.types import (
    AEROSDecision,
    GoalSpec,
    IntentContext,
    ProposedSkill,
    ProviderConfig,
    StructuredIntent,
    TraceReport,
)

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Rule:
    """Immutable rule mapping world-state conditions to a skill sequence."""

    name: str
    condition: dict[str, Any]
    skill_sequence: tuple[str, ...]
    ecm_id: str
    parameters: dict[str, str | int | float] = field(default_factory=dict)


class RuleEngineAdapter(PlannerProvider):
    """Deterministic rule-based planner. No LLM needed."""

    def __init__(self, rules: list[Rule] | None = None) -> None:
        self._rules: list[Rule] = rules or []
        self._decisions: asyncio.Queue[AEROSDecision] = asyncio.Queue()
        self._traces: asyncio.Queue[TraceReport] = asyncio.Queue()

    @property
    def provider_id(self) -> str:
        """Stable ID for the rule engine adapter."""
        return "rule-engine"

    @property
    def provider_version(self) -> str:
        """Semantic version of this adapter implementation."""
        return "1.0.0"

    async def initialize(self, config: ProviderConfig) -> None:
        """Store config; rules are injected at construction time."""
        self._config = config
        logger.info("RuleEngineAdapter initialized with %d rules", len(self._rules))

    def evaluate_rules(self, world_state: dict[str, Any]) -> StructuredIntent | None:
        """Return first matching rule's intent, or None if no rule matches."""
        for rule in self._rules:
            if self._matches(rule.condition, world_state):
                return self._build_intent(rule)
        return None

    def _matches(self, condition: dict[str, Any], state: dict[str, Any]) -> bool:
        """Safe key-value equality matching. No eval() used."""
        return all(state.get(k) == v for k, v in condition.items())

    def _build_intent(self, rule: Rule) -> StructuredIntent:
        """Build a StructuredIntent from a matched rule."""
        params: dict[str, str | int | float | bool] = dict(rule.parameters.items())
        proposed_skills = [
            ProposedSkill(
                skill_id=skill_id,
                ecm_id=rule.ecm_id,
                parameters=params,
            )
            for skill_id in rule.skill_sequence
        ]

        goal = GoalSpec(
            description=f"rule:{rule.name}",
            natural_language=rule.name,
        )

        return StructuredIntent(
            planner_id=self.provider_id,
            goal=goal,
            proposed_skills=proposed_skills,
            context=IntentContext(),
        )

    def add_rule(self, rule: Rule) -> None:
        """Append a rule to the evaluation list (evaluated in insertion order)."""
        self._rules.append(rule)
        logger.debug("Added rule %r (total: %d)", rule.name, len(self._rules))

    async def receive_decision(self, decision: AEROSDecision) -> None:
        """Queue an incoming AEROS governance decision."""
        await self._decisions.put(decision)
        logger.debug("RuleEngineAdapter queued decision %r", decision.decision_id)

    async def receive_trace(self, trace: TraceReport) -> None:
        """Queue an incoming execution trace report."""
        await self._traces.put(trace)
        logger.debug("RuleEngineAdapter queued trace %r", trace.trace_id)

    async def wait_for_decision(self, timeout: float = 30.0) -> AEROSDecision:
        """Block until a decision arrives or timeout expires."""
        return await asyncio.wait_for(self._decisions.get(), timeout=timeout)

    async def shutdown(self) -> None:
        """No-op shutdown for rule engine adapter."""
        logger.info("RuleEngineAdapter shut down")

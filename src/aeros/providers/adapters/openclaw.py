"""OpenClaw adapter: translates OpenClaw plan outputs into StructuredIntent."""

from __future__ import annotations

import asyncio
import logging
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


class OpenClawAdapter(PlannerProvider):
    """Translates OpenClaw plan outputs into StructuredIntent."""

    def __init__(self) -> None:
        self._decisions: asyncio.Queue[AEROSDecision] = asyncio.Queue()
        self._traces: asyncio.Queue[TraceReport] = asyncio.Queue()
        self._initialized = False

    @property
    def provider_id(self) -> str:
        """Stable ID for the OpenClaw adapter."""
        return "openclaw"

    @property
    def provider_version(self) -> str:
        """Semantic version of this adapter implementation."""
        return "1.0.0"

    async def initialize(self, config: ProviderConfig) -> None:
        """Store config and mark adapter ready."""
        self._config = config
        self._initialized = True
        logger.info("OpenClawAdapter initialized with endpoint %r", config.aeros_endpoint)

    def from_openclaw_plan(self, plan: dict[str, Any]) -> StructuredIntent:
        """Convert OpenClaw plan dict to StructuredIntent.

        Expected plan format:
        {
            "task": "pick up the cup",
            "tool_calls": [
                {"name": "pick", "args": {"target": "cup"}, "ecm": "pick_place_v1"}
            ],
            "metadata": {"risk": "low"}
        }
        """
        task = plan.get("task", "")
        if not task:
            raise ValueError("OpenClaw plan must have a non-empty 'task' field")

        tool_calls: list[dict[str, Any]] = plan.get("tool_calls", [])
        if not tool_calls:
            raise ValueError("OpenClaw plan must have at least one entry in 'tool_calls'")

        metadata: dict[str, Any] = plan.get("metadata", {})
        risk_level: str = str(metadata.get("risk", "unknown"))

        proposed_skills = [self._tool_call_to_skill(tc, risk_level) for tc in tool_calls]

        goal = GoalSpec(
            description=task,
            natural_language=task,
        )

        return StructuredIntent(
            planner_id=self.provider_id,
            goal=goal,
            proposed_skills=proposed_skills,
            context=IntentContext(),
        )

    def _tool_call_to_skill(self, tool_call: dict[str, Any], risk_level: str) -> ProposedSkill:
        """Convert a single OpenClaw tool_call entry to a ProposedSkill."""
        name: str = tool_call.get("name", "")
        if not name:
            raise ValueError("tool_call must have a non-empty 'name' field")
        ecm: str = tool_call.get("ecm", "")
        if not ecm:
            raise ValueError(f"tool_call {name!r} must have a non-empty 'ecm' field")

        args: dict[str, Any] = tool_call.get("args", {})
        # Only keep primitive values acceptable by ProposedSkill.parameters
        parameters: dict[str, str | int | float | bool] = {
            k: v for k, v in args.items() if isinstance(v, (str, int, float, bool))
        }

        risk_hints: list[str] = []
        if risk_level and risk_level != "unknown":
            risk_hints.append(f"openclaw_risk:{risk_level}")

        return ProposedSkill(
            skill_id=name,
            ecm_id=ecm,
            parameters=parameters,
            risk_hints=risk_hints,
        )

    def to_openclaw_result(self, decision: AEROSDecision) -> dict[str, Any]:
        """Convert AEROSDecision back to OpenClaw-compatible format."""
        return {
            "decision_id": decision.decision_id,
            "intent_id": decision.intent_id,
            "verdict": decision.verdict,
            "allowed_skills": list(decision.allowed_skills),
            "denied_skills": list(decision.denied_skills),
            "denial_reasons": [
                {
                    "skill_id": dr.skill_id,
                    "reason_code": dr.reason_code,
                    "human_readable": dr.human_readable,
                }
                for dr in decision.denial_reasons
            ],
            "next_action": decision.next_action,
        }

    async def receive_decision(self, decision: AEROSDecision) -> None:
        """Queue an incoming AEROS governance decision."""
        await self._decisions.put(decision)
        logger.debug("OpenClawAdapter queued decision %r", decision.decision_id)

    async def receive_trace(self, trace: TraceReport) -> None:
        """Queue an incoming execution trace report."""
        await self._traces.put(trace)
        logger.debug("OpenClawAdapter queued trace %r", trace.trace_id)

    async def wait_for_decision(self, timeout: float = 30.0) -> AEROSDecision:
        """Block until a decision arrives or timeout expires.

        Raises asyncio.TimeoutError if no decision arrives within timeout seconds.
        """
        return await asyncio.wait_for(self._decisions.get(), timeout=timeout)

    async def shutdown(self) -> None:
        """No-op shutdown for OpenClaw adapter."""
        logger.info("OpenClawAdapter shut down")

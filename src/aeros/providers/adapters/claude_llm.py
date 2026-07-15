"""Claude LLM adapter: translates Claude tool_use outputs into StructuredIntent.

Supports both synchronous tool_use blocks and SSE streaming events.
Streaming mode parses incremental `content_block_delta` events and assembles
the complete tool_use input before converting to StructuredIntent.
"""

from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import AsyncIterator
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


class StreamingState:
    """Tracks in-progress streaming tool_use assembly."""

    def __init__(self, tool_use_id: str, tool_name: str) -> None:
        self.tool_use_id = tool_use_id
        self.tool_name = tool_name
        self.json_fragments: list[str] = []
        self.complete = False

    def append_delta(self, partial_json: str) -> None:
        """Append a content_block_delta for the input_json_delta field."""
        self.json_fragments.append(partial_json)

    def finalize(self) -> dict[str, Any]:
        """Assemble the full tool_use block from accumulated deltas."""
        raw_json = "".join(self.json_fragments)
        try:
            parsed_input = json.loads(raw_json)
        except json.JSONDecodeError as exc:
            raise ValueError(
                f"Failed to parse streamed tool_use JSON for {self.tool_use_id}: {exc}"
            ) from exc
        return {
            "type": "tool_use",
            "id": self.tool_use_id,
            "name": self.tool_name,
            "input": parsed_input,
        }


class ClaudeLLMAdapter(PlannerProvider):
    """Translates Claude tool_use outputs into StructuredIntent."""

    provider_id = "claude-llm"
    provider_version = "1.0.0"

    def __init__(self) -> None:
        self._decisions: asyncio.Queue[AEROSDecision] = asyncio.Queue()
        self._traces: asyncio.Queue[TraceReport] = asyncio.Queue()
        self._active_stream: StreamingState | None = None

    async def initialize(self, config: ProviderConfig) -> None:
        """Store config for future use."""
        self._config = config
        logger.info("ClaudeLLMAdapter initialized")

    def from_claude_tool_use(
        self,
        tool_use_block: dict[str, Any],
        session_id: str | None = None,
    ) -> StructuredIntent:
        """Convert Claude tool_use content block to StructuredIntent.

        Expected format:
        {
            "type": "tool_use",
            "id": "toolu_xxx",
            "name": "submit_robot_intent",
            "input": {
                "goal": "pick up the cup",
                "skills": [{"skill_id": "pick", "ecm_id": "pick_place_v1"}]
            }
        }
        """
        block_type = tool_use_block.get("type")
        if block_type != "tool_use":
            raise ValueError(f"Expected tool_use block type, got {block_type!r}")

        tool_name = tool_use_block.get("name")
        if tool_name != "submit_robot_intent":
            raise ValueError(f"Expected tool name 'submit_robot_intent', got {tool_name!r}")

        raw_input: dict[str, Any] = tool_use_block.get("input", {})

        goal_text: str = raw_input.get("goal", "")
        if not goal_text:
            raise ValueError("Claude tool_use input must have a non-empty 'goal' field")

        raw_skills: list[dict[str, Any]] = raw_input.get("skills", [])
        if not raw_skills:
            raise ValueError("Claude tool_use input must have at least one skill in 'skills'")

        proposed_skills = [self._parse_skill(s) for s in raw_skills]

        goal = GoalSpec(
            description=goal_text,
            natural_language=goal_text,
        )

        context_kwargs: dict[str, Any] = {}
        if session_id is not None:
            context_kwargs["session_id"] = session_id

        return StructuredIntent(
            planner_id=self.provider_id,
            goal=goal,
            proposed_skills=proposed_skills,
            context=IntentContext(**context_kwargs),
        )

    def _parse_skill(self, skill_dict: dict[str, Any]) -> ProposedSkill:
        """Parse a single skill entry from Claude tool input."""
        skill_id: str = skill_dict.get("skill_id", "")
        if not skill_id:
            raise ValueError("Each skill must have a non-empty 'skill_id'")
        ecm_id: str = skill_dict.get("ecm_id", "")
        if not ecm_id:
            raise ValueError(f"Skill {skill_id!r} must have a non-empty 'ecm_id'")

        raw_params: dict[str, Any] = skill_dict.get("parameters", {})
        parameters: dict[str, str | int | float | bool] = {
            k: v for k, v in raw_params.items() if isinstance(v, (str, int, float, bool))
        }

        return ProposedSkill(
            skill_id=skill_id,
            ecm_id=ecm_id,
            parameters=parameters,
        )

    @staticmethod
    def get_aeros_tool_definition() -> dict[str, Any]:
        """Return Anthropic tool definition for Claude to use when submitting intents."""
        return {
            "name": "submit_robot_intent",
            "description": "Submit a robot action intent to AEROS for governance review",
            "input_schema": {
                "type": "object",
                "required": ["goal", "skills"],
                "properties": {
                    "goal": {
                        "type": "string",
                        "description": "Natural-language description of the robot goal",
                    },
                    "skills": {
                        "type": "array",
                        "description": "Ordered list of skills to execute",
                        "items": {
                            "type": "object",
                            "required": ["skill_id", "ecm_id"],
                            "properties": {
                                "skill_id": {
                                    "type": "string",
                                    "description": "Skill identifier",
                                },
                                "ecm_id": {
                                    "type": "string",
                                    "description": "ECM that provides this skill",
                                },
                                "parameters": {
                                    "type": "object",
                                    "description": "Optional skill parameters",
                                },
                            },
                        },
                    },
                },
            },
        }

    async def receive_decision(self, decision: AEROSDecision) -> None:
        """Queue an incoming AEROS governance decision."""
        await self._decisions.put(decision)
        logger.debug("ClaudeLLMAdapter queued decision %r", decision.decision_id)

    async def receive_trace(self, trace: TraceReport) -> None:
        """Queue an incoming execution trace report."""
        await self._traces.put(trace)
        logger.debug("ClaudeLLMAdapter queued trace %r", trace.trace_id)

    async def wait_for_decision(self, timeout: float = 30.0) -> AEROSDecision:
        """Block until a decision arrives or timeout expires."""
        return await asyncio.wait_for(self._decisions.get(), timeout=timeout)

    # ------------------------------------------------------------------
    # Streaming support
    # ------------------------------------------------------------------

    def handle_stream_event(self, event: dict[str, Any]) -> StructuredIntent | None:
        """Process a single SSE event from the Claude Messages API stream.

        Returns a StructuredIntent when a complete tool_use has been assembled,
        or None if the event is intermediate / not a tool_use event.

        Expected event types from the Anthropic streaming spec:
          - content_block_start  (type=tool_use, with id + name)
          - content_block_delta  (input_json_delta with partial_json)
          - content_block_stop   (signals end of one content block)
          - message_stop         (signals end of the full message)
        """
        event_type = event.get("type")

        if event_type == "content_block_start":
            content_block = event.get("content_block", {})
            if content_block.get("type") == "tool_use":
                tool_id = content_block.get("id", "")
                tool_name = content_block.get("name", "")
                self._active_stream = StreamingState(tool_id, tool_name)
                logger.debug(
                    "Streaming tool_use started: id=%s name=%s",
                    tool_id,
                    tool_name,
                )
            return None

        if event_type == "content_block_delta":
            delta = event.get("delta", {})
            if (
                delta.get("type") == "input_json_delta"
                and hasattr(self, "_active_stream")
                and self._active_stream is not None
            ):
                self._active_stream.append_delta(delta.get("partial_json", ""))
            return None

        if event_type == "content_block_stop":
            if (
                hasattr(self, "_active_stream")
                and self._active_stream is not None
                and not self._active_stream.complete
            ):
                self._active_stream.complete = True
                tool_use_block = self._active_stream.finalize()
                intent = self.from_claude_tool_use(tool_use_block)
                logger.info(
                    "Streaming tool_use complete: id=%s intent=%s",
                    self._active_stream.tool_use_id,
                    intent.intent_id,
                )
                self._active_stream = None
                return intent
            return None

        if event_type == "message_stop":
            # End of stream; nothing else to assemble.
            self._active_stream = None
            return None

        return None

    async def process_stream(
        self,
        event_iterator: AsyncIterator[dict[str, Any]],
    ) -> list[StructuredIntent]:
        """Consume an async iterator of SSE events and return all assembled intents.

        This is the high-level streaming entry point: pass in the raw event
        stream from the Anthropic SDK and collect StructuredIntents.
        """
        intents: list[StructuredIntent] = []
        async for event in event_iterator:
            intent = self.handle_stream_event(event)
            if intent is not None:
                intents.append(intent)
        return intents

    async def shutdown(self) -> None:
        """Release streaming state and shut down."""
        self._active_stream = None
        logger.info("ClaudeLLMAdapter shut down")

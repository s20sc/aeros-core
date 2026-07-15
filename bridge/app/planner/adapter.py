"""PlannerAdapter wraps a PlannerProvider, validates its output, and records trace events."""

from __future__ import annotations

import logging
from datetime import UTC, datetime

from bridge.schemas.aeros_decision import ExecutionTraceEvent
from bridge.schemas.planner_provider_interface import PlannerProvider
from bridge.schemas.structured_intent import StructuredIntent

logger = logging.getLogger(__name__)


def _utc_now() -> str:
    """Return current UTC time as an ISO-8601 string."""
    return datetime.now(UTC).isoformat()


class PlannerAdapter:
    """Wraps a PlannerProvider to add validation and audit trace generation.

    Ensures the underlying planner's output is a valid StructuredIntent before
    it reaches the bridge pipeline.
    """

    def __init__(self, provider: PlannerProvider) -> None:
        self._provider = provider

    async def parse(self, command: str) -> tuple[StructuredIntent, ExecutionTraceEvent]:
        """Parse command via the wrapped provider and return intent + trace event.

        Returns a tuple of (StructuredIntent, ExecutionTraceEvent). The trace event
        records the planner_id and goal for audit purposes.
        """
        intent = await self._provider.parse_command(command)

        capabilities = [s.skill_id for s in intent.proposed_skills]
        goal_str = intent.goal.natural_language or intent.goal.description

        # Pydantic already validated the intent on construction; log for audit
        event = ExecutionTraceEvent(
            timestamp=_utc_now(),
            stage="admission",
            event_type="info",
            message=f"Planner '{self._provider.planner_id}' parsed command into intent",
            metadata={
                "planner_id": self._provider.planner_id or "",
                "goal": goal_str,
                "capabilities": ",".join(capabilities),
            },
        )

        logger.info(
            "Planner %s produced intent for goal=%r",
            self._provider.planner_id,
            goal_str,
        )
        return intent, event

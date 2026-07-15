"""PlannerProvider — abstract interface any external planner must implement.

Decouples AEROS from specific planning backends (OpenClaw, Claude, etc.).
Future work will extend this interface with streaming and multi-turn negotiation.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

from bridge.schemas.structured_intent import StructuredIntent


class PlannerProvider(ABC):
    """Contract that every planner adapter must satisfy.

    Implementors translate natural language (or any planner-native format) into
    a validated StructuredIntent. They must NOT call the robot execution layer
    directly — all execution authority belongs to AEROS.

    Error handling convention:
        - Raise ValueError for malformed or unparseable input.
        - Raise RuntimeError for transient backend failures.
        - Never return None; always return a valid StructuredIntent or raise.
    """

    @abstractmethod
    async def parse_command(self, natural_language_command: str) -> StructuredIntent:
        """Parse a natural language command and return a validated StructuredIntent.

        Args:
            natural_language_command: Raw instruction from user or orchestrator.

        Returns:
            A fully populated and validated StructuredIntent ready for AEROS submission.

        Raises:
            ValueError: If the command cannot be parsed into a valid intent.
            RuntimeError: If the planning backend is unavailable.
        """
        ...

    @property
    @abstractmethod
    def planner_id(self) -> str:
        """Unique identifier for this planner implementation.

        Used for audit logging in AEROSDecision traces.
        Must be stable across restarts (e.g. 'openclaw-v1', 'claude-planner-v2').
        """
        ...

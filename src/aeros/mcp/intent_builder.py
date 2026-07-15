"""StructuredIntent constructor shared by every MCP tool.

The MCP tools all dispatch through ``POST /api/intent`` with a
``StructuredIntent`` body. Centralising the construction keeps every
tool's claim of intent-shape consistent and makes the strict-schema
gate ("tool schemas are strict") observable in one place.

This module imports the canonical ``StructuredIntent`` / ``GoalSpec`` /
``ProposedSkill`` types from :mod:`aeros.providers.types` — those are
public provider-SDK types, not bridge internals, so the identity-hash
boundary stays intact (the identity-hash invariant).
"""

from __future__ import annotations

import uuid
from datetime import UTC, datetime
from typing import Any

from aeros.providers.types import (
    GoalSpec,
    IntentContext,
    ProposedSkill,
    StructuredIntent,
)

PLANNER_ID = "aeros-mcp"


def build_intent(
    *,
    capability: str,
    parameters: dict[str, str | int | float | bool],
    goal_description: str,
    natural_language: str | None = None,
    ecm_id: str | None = None,
    risk_hints: list[str] | None = None,
    world_state: dict[str, object] | None = None,
) -> dict[str, Any]:
    """Build a single-skill ``StructuredIntent`` payload for the bridge.

    Returns a ``dict`` (not the pydantic instance) so callers can dump
    it through ``BridgeTransport.post`` without an extra serialisation
    round-trip; the schema is validated on the bridge side anyway via
    ``StructuredIntent.model_validate``.

    ``ecm_id`` defaults to ``"<capability>:mcp-default"``. The bridge
    selects the active ECM version by capability name, so the ecm_id
    string is informational only — it lands in the audit trail.
    """
    skill = ProposedSkill(
        skill_id=capability,
        ecm_id=ecm_id or f"{capability}:mcp-default",
        parameters=dict(parameters),
        risk_hints=list(risk_hints or []),
    )
    intent = StructuredIntent(
        intent_id=str(uuid.uuid4()),
        planner_id=PLANNER_ID,
        timestamp=datetime.now(UTC).isoformat(),
        goal=GoalSpec(
            description=goal_description,
            natural_language=natural_language or goal_description,
            priority="normal",
        ),
        proposed_skills=[skill],
        context=IntentContext(world_state_snapshot=dict(world_state or {})),
    )
    return intent.model_dump()


__all__ = ["PLANNER_ID", "build_intent"]

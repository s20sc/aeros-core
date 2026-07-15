"""AdmissionEngine — Gate 1 of the AEROS bridge decision pipeline.

Checks whether AEROS has all capabilities requested by the planner.
"""

from __future__ import annotations

import logging

from bridge.schemas.aeros_decision import AdmissionResult
from bridge.schemas.structured_intent import StructuredIntent

logger = logging.getLogger(__name__)


def _requested_capabilities(intent: StructuredIntent) -> list[str]:
    """De-duplicated, order-preserving list of capability strings the intent requests.

    In the canonical schema, each ProposedSkill's `skill_id` is the namespaced
    capability (e.g., 'manipulation.grasp'); the bridge admission registry uses
    the same string keys.
    """
    seen: list[str] = []
    for s in intent.proposed_skills:
        if s.skill_id not in seen:
            seen.append(s.skill_id)
    return seen


class AdmissionEngine:
    """Determines whether AEROS can handle the requested capabilities.

    Compares the intent's requested capabilities against the registered
    capability set. Denies if any are missing or if the list is empty.
    """

    def __init__(self, registered_capabilities: list[str]) -> None:
        self._registered: frozenset[str] = frozenset(registered_capabilities)

    async def check(self, intent: StructuredIntent) -> AdmissionResult:
        """Admit or deny the intent based on capability availability.

        Returns an AdmissionResult with admitted=True only when every
        requested capability is present in the registered set.
        """
        requested = _requested_capabilities(intent)

        if not requested:
            logger.info("Admission denied: no capabilities requested")
            return AdmissionResult(
                admitted=False,
                reason="Intent requests no capabilities; nothing to execute",
                missing_capabilities=[],
            )

        missing = [cap for cap in requested if cap not in self._registered]

        if missing:
            logger.info("Admission denied: missing capabilities %s", missing)
            return AdmissionResult(
                admitted=False,
                reason=f"Missing capabilities: {', '.join(missing)}",
                missing_capabilities=missing,
            )

        logger.info("Admission granted for intent goal=%r", intent.goal.natural_language)
        return AdmissionResult(
            admitted=True,
            reason="All requested capabilities are registered",
            missing_capabilities=[],
        )

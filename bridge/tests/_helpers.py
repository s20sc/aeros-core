"""Shared StructuredIntent builders for bridge tests.

These helpers produce intents in the canonical aeros.providers.types
schema so test files don't each maintain their own copy of the
boilerplate.
"""

from __future__ import annotations

from bridge.schemas.structured_intent import (
    ContractAssertion,
    GoalSpec,
    IntentContext,
    PermAssertion,
    PhysicalPermission,
    ProposedSkill,
    StructuredIntent,
)


def make_skill(
    capability: str,
    ecm_id: str = "test.ecm",
    *,
    risk_level: str = "low",
    human_proximity_m: float | None = None,
    risk_hints: list[str] | None = None,
) -> ProposedSkill:
    """Build a ProposedSkill where `skill_id` is the namespaced capability string.

    The bridge keys its capability registry on `skill_id`, so tests
    that exercise admission / executor logic should use the registered string
    here (e.g., 'manipulation.grasp', 'perception.locate_object').
    """
    perm = PermAssertion(
        risk_level=risk_level,  # type: ignore[arg-type]
        physical=PhysicalPermission(human_proximity_m=human_proximity_m)
        if human_proximity_m is not None
        else None,
    )
    return ProposedSkill(
        skill_id=capability,
        ecm_id=ecm_id,
        risk_hints=risk_hints or [],
        contract=ContractAssertion(perm=perm),
    )


def make_intent(
    capabilities: list[str],
    *,
    goal: str = "test goal",
    risk_level: str = "low",
    zone: str | None = None,
    human_nearby: bool = False,
    object_fragility: str | None = None,
    environment: str | None = None,
    extra_context: dict[str, object] | None = None,
    planner_id: str = "test",
) -> StructuredIntent:
    """Build a canonical StructuredIntent for bridge tests.

    Args:
        capabilities: namespaced capability strings (each becomes a skill_id).
            Empty list is allowed so admission tests can verify "no capabilities".
        risk_level: applied to each skill's contract.perm.risk_level.
        zone: written into context.world_state_snapshot["zone"] (legacy policy key).
        human_nearby: if True, sets human_proximity_m=0.5 (under the 1.5m threshold).
        object_fragility / environment: surfaced as risk_hints[] strings the
            policy._legacy_risk_view helper parses ("fragility:..", "environment:..").
        extra_context: arbitrary additional world_state_snapshot entries.
        planner_id: identifier of the producing planner.
    """
    risk_hints: list[str] = []
    if object_fragility is not None:
        risk_hints.append(f"fragility:{object_fragility}")
    if environment is not None:
        risk_hints.append(f"environment:{environment}")

    proximity = 0.5 if human_nearby else None

    skills = [
        make_skill(
            cap,
            risk_level=risk_level,
            human_proximity_m=proximity,
            risk_hints=risk_hints,
        )
        for cap in capabilities
    ]

    world_state: dict[str, object] = {}
    if zone is not None:
        world_state["zone"] = zone
    if extra_context:
        world_state.update(extra_context)

    return StructuredIntent(
        planner_id=planner_id,
        goal=GoalSpec(description=goal, natural_language=goal),
        proposed_skills=skills,
        context=IntentContext(world_state_snapshot=world_state),
    )

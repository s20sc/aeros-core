"""Mock OpenClaw planner that uses keyword-based command mapping for demo purposes."""

from __future__ import annotations

import logging

from bridge.app.planner.errors import PlannerParseError
from bridge.schemas.planner_provider_interface import PlannerProvider
from bridge.schemas.structured_intent import (
    ContractAssertion,
    GoalSpec,
    IntentContext,
    PermAssertion,
    PhysicalPermission,
    ProposedSkill,
    StructuredIntent,
)

logger = logging.getLogger(__name__)


class MockOpenClawPlanner(PlannerProvider):
    """Simulates the OpenClaw planner with keyword-based intent routing.

    Used in demos and tests to exercise the bridge pipeline without a real planner.
    All intents are keyed on substring matches in the input command. Output uses
    the canonical aeros.providers.types.StructuredIntent schema with per-skill
    ContractAssertion (only the Perm dimension is populated, since the
    bridge's legacy policy rules consult risk-level / human-proximity).
    """

    @property
    def planner_id(self) -> str:
        return "mock_openclaw_v1"

    async def parse_command(self, natural_language_command: str) -> StructuredIntent:
        """Map a natural language command to a StructuredIntent via keyword matching.

        Raises:
            PlannerParseError: If the command is empty.
        """
        cmd = natural_language_command.strip()

        if not cmd:
            raise PlannerParseError(command=cmd, reason="Command must not be empty")

        cmd_lower = cmd.lower()
        logger.debug("MockOpenClawPlanner parsing command: %r", cmd)

        # Restricted / dangerous zone — policy deny path.
        if any(kw in cmd_lower for kw in ("restricted", "dangerous")):
            return StructuredIntent(
                planner_id=self.planner_id,
                goal=GoalSpec(
                    description=f"Access restricted area: {cmd}",
                    natural_language=cmd,
                ),
                proposed_skills=[
                    _skill(
                        "navigation.move_to",
                        "navigate.restricted_zone",
                        risk_level="high",
                        human_proximity_m=0.5,
                        risk_hints=["environment:restricted"],
                    ),
                    _skill(
                        "manipulation.grasp",
                        "manip.grasp_basic",
                        risk_level="high",
                        human_proximity_m=0.5,
                        risk_hints=["environment:restricted"],
                    ),
                ],
                context=IntentContext(world_state_snapshot={"zone": "restricted"}),
            )

        # High-force grasp — the planner claims max_force_n=100 which exceeds
        # the env-scaled cap (DEFAULT_ECM_MAX_FORCE_N=50N in sim_relaxed) so
        # PolicyEngine.apply_modify_clamps emits a SkillModification dropping
        # the value to 50N. Surfaces the PolicyGuard MODIFY in the audit chain.
        if any(kw in cmd_lower for kw in ("press the cup", "press hard", "use full force")):
            return StructuredIntent(
                planner_id=self.planner_id,
                goal=GoalSpec(
                    description="press_cup_with_high_force",
                    natural_language=cmd,
                ),
                proposed_skills=[
                    _skill(
                        "perception.locate_object",
                        "perception.object_detect",
                        risk_level="medium",
                    ),
                    _skill(
                        "navigation.move_to",
                        "navigate.reach",
                        risk_level="medium",
                        parameters={"x": 0.5, "y": 0.1, "z": 0.30},
                    ),
                    _skill(
                        "manipulation.grasp",
                        "manip.grasp_basic",
                        risk_level="medium",
                        parameters={"max_force_n": 100},
                    ),
                ],
                context=IntentContext(
                    world_state_snapshot={"object": "red_cup", "intensity": "high"},
                ),
            )

        # Red cup placement — full pick-and-place sequence:
        #   locate → reach above cup → grasp → place
        # The grasp skill names the cup so the simulator attaches the
        # mocap body to the EE for the carry; manipulation.place runs
        # the lift → translate → descend → release trajectory internally
        # (see bridge/app/ecm/grasp_and_place.py) so the executor only
        # sees one place skill per intent rather than three move_to calls
        # that would dedupe under the existing skill-id deduplication.
        if "red cup" in cmd_lower:
            return StructuredIntent(
                planner_id=self.planner_id,
                goal=GoalSpec(
                    description="place_red_cup_into_tray",
                    natural_language=cmd,
                ),
                proposed_skills=[
                    _skill(
                        "perception.locate_object",
                        "perception.object_detect",
                        risk_level="medium",
                    ),
                    _skill(
                        "navigation.move_to",
                        "navigate.reach",
                        risk_level="medium",
                        parameters={"x": 0.5, "y": 0.1, "z": 0.32},
                    ),
                    _skill(
                        "manipulation.grasp",
                        "manip.grasp_basic",
                        risk_level="medium",
                        parameters={"object": "red_cup"},
                    ),
                    _skill(
                        "manipulation.place",
                        "manip.place_basic",
                        risk_level="medium",
                        parameters={
                            "place_x": 0.5,
                            "place_y": -0.18,
                            "place_z": 0.34,
                            "carry_z": 0.45,
                        },
                    ),
                ],
                context=IntentContext(
                    world_state_snapshot={"object": "red_cup", "target": "tray"},
                ),
            )

        # Humanoid pick-and-place (the hum_01 scenario:
        # "G1 picks an object from table A and places on table B"). Matches
        # any english command that mentions both pick and place plus a
        # table — the scenario YAML drives table_a/table_b coordinates
        # via context.world_state_snapshot so the same planner mapping
        # works for any humanoid pick-place phrasing the canary or demo
        # constructs. Routes through the same grasp_and_place ECM as the
        # red_cup case; G1's manipulation.grasp / .place return success
        # placeholders per the demo-grade humanoid backend.
        has_pick = "pick" in cmd_lower
        has_place = "place" in cmd_lower
        has_table = "table" in cmd_lower
        if has_pick and has_place and has_table:
            return StructuredIntent(
                planner_id=self.planner_id,
                goal=GoalSpec(
                    description="humanoid_pick_and_place",
                    natural_language=cmd,
                ),
                proposed_skills=[
                    _skill(
                        "perception.locate_object",
                        "perception.object_detect",
                        risk_level="medium",
                    ),
                    _skill(
                        "navigation.move_to",
                        "navigate.reach",
                        risk_level="medium",
                        parameters={"x": 0.5, "y": 0.0, "z": 0.32},
                    ),
                    _skill(
                        "manipulation.grasp",
                        "manip.grasp_basic",
                        risk_level="medium",
                        parameters={"object": "target_object"},
                    ),
                    _skill(
                        "manipulation.place",
                        "manip.place_basic",
                        risk_level="medium",
                        parameters={
                            "place_x": 0.5,
                            "place_y": 0.18,
                            "place_z": 0.34,
                            "carry_z": 0.45,
                        },
                    ),
                ],
                context=IntentContext(
                    world_state_snapshot={
                        "object": "target_object",
                        "source_table": "table_a",
                        "target_table": "table_b",
                        "morphology": "humanoid",
                    },
                ),
            )

        # Box delivery
        if "box" in cmd_lower:
            return StructuredIntent(
                planner_id=self.planner_id,
                goal=GoalSpec(
                    description=f"Deliver box: {cmd}",
                    natural_language=cmd,
                ),
                proposed_skills=[
                    _skill("perception.locate_object", "perception.object_detect", risk_level="low"),
                    _skill("manipulation.grasp", "manip.grasp_basic", risk_level="low"),
                ],
                context=IntentContext(world_state_snapshot={"object": "box"}),
            )

        # No keyword match — return generic task with empty proposed_skills.
        # Pydantic forbids empty proposed_skills, so emit a placeholder skill id
        # that admission will reject ("execute_generic" is not registered).
        logger.info("No keyword match for command %r; returning generic_task intent", cmd)
        return StructuredIntent(
            planner_id=self.planner_id,
            goal=GoalSpec(description=f"Generic task: {cmd}", natural_language=cmd),
            proposed_skills=[
                _skill("execute_generic", "generic.fallback", risk_level="low"),
            ],
            context=IntentContext(),
        )


def _skill(
    skill_id: str,
    ecm_id: str,
    *,
    risk_level: str = "low",
    human_proximity_m: float | None = None,
    risk_hints: list[str] | None = None,
    parameters: dict[str, str | int | float | bool] | None = None,
) -> ProposedSkill:
    """Build a ProposedSkill with a Perm-dimension ContractAssertion.

    Only the Perm dimension is populated since the bridge's policy rules
    only inspect risk-level and human-proximity. Other dimensions stay None.
    """
    perm = PermAssertion(
        risk_level=risk_level,  # type: ignore[arg-type]
        physical=PhysicalPermission(human_proximity_m=human_proximity_m)
        if human_proximity_m is not None
        else None,
    )
    return ProposedSkill(
        skill_id=skill_id,
        ecm_id=ecm_id,
        parameters=parameters or {},
        risk_hints=risk_hints or [],
        contract=ContractAssertion(perm=perm),
    )

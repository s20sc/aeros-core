"""PolicyEngine — Gate 2 of the AEROS bridge decision pipeline.

Loads governance rules from a YAML file and evaluates them against the intent.

Two rule families are loaded:

* **Production rules** (``configs/policy.yaml``) — always loaded. Their
  serialised list is one of the inputs to ``IdentityManifest.policy_rules_hash``
  via ``hash_policy_rules(policy._rules)``, so editing policy.yaml flips
  the bridge's identity_hash by design.
* **Demo rules** (``configs/governance/*.yaml`` with ``demo_only: true``) —
  loaded only when the bridge
  boots with ``--demo-rules`` (``AEROS_DEMO_RULES=1``). They live in
  ``policy._demo_rules``, which is NOT hashed into the identity manifest:
  a bridge booted with vs without ``--demo-rules`` MUST yield the same
  ``identity_hash``. The investor demo (``aeros demo agentic``) flips
  this flag implicitly; production / pitched bridges leave it off.
"""

from __future__ import annotations

import logging
import math
import os
from pathlib import Path
from typing import Any, Literal

import yaml

from aeros.providers.contract import (
    ContractAssertion,
    PermAssertion,
    PhysicalPermission,
)
from aeros.providers.types import ProposedSkill
from bridge.app.aeros.env_policy import EnvPolicy, EnvPolicyRegistry
from bridge.schemas.aeros_decision import PolicyDecision, SkillModification
from bridge.schemas.structured_intent import StructuredIntent

logger = logging.getLogger(__name__)

# Default path relative to this file's location in the package tree
_DEFAULT_POLICY_FILE = str(Path(__file__).parent.parent.parent / "configs" / "policy.yaml")
# Directory holding additional governance YAML rules. Files marked
# `demo_only: true` in the header are skipped unless `demo_rules=True`.
_DEFAULT_GOVERNANCE_DIR = Path(__file__).parent.parent.parent / "configs" / "governance"

# Risk-level rank used to aggregate per-skill risk into a single intent-level value.
_RISK_RANK = {"low": 0, "medium": 1, "high": 2, "critical": 3}
_RANK_TO_RISK = {0: "low", 1: "medium", 2: "high", 3: "high"}  # rules use only low/med/high

# Human-proximity threshold (meters) below which we treat the intent as
# "human nearby" for legacy policy rule matching.
_HUMAN_NEARBY_THRESHOLD_M = 1.5

# Default ECM-side base limit for force claims, in newtons. The AEROS design uses 50 N
# as the CapabilityManifest.max_force default. Per-ECM overrides can ship in
# bridge/configs/contracts/*.json once the schema there gains physical_limits.
DEFAULT_ECM_MAX_FORCE_N = 50.0


def _load_rules(policy_file: str) -> list[dict[str, Any]]:
    """Load and parse policy rules from a YAML file."""
    with open(policy_file, encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    policies: list[dict[str, Any]] = data.get("policies", [])
    return policies


def _load_demo_rules(
    governance_dir: Path | str | None = None,
    *,
    demo_rules: bool = False,
) -> list[dict[str, Any]]:
    """Load the optional demo-rule YAMLs from ``bridge/configs/governance/``.

    Each YAML in the directory is a single rule dict with a ``demo_only``
    boolean header. When ``demo_rules`` is False, files marked
    ``demo_only: true`` are skipped (the default ``aeros bridge up`` path).
    When True, they are loaded. Files without the ``demo_only`` marker
    are always loaded so future non-demo extension rules can ship under
    the same directory.

    Returns rules in filename order so the evaluation order is
    deterministic across boots. A missing or empty directory yields the
    empty list (no error) — the governance directory is optional.
    """
    dir_ = Path(governance_dir) if governance_dir else _DEFAULT_GOVERNANCE_DIR
    if not dir_.is_dir():
        return []
    out: list[dict[str, Any]] = []
    for path in sorted(dir_.glob("*.yaml")):
        with open(path, encoding="utf-8") as fh:
            data = yaml.safe_load(fh) or {}
        if not isinstance(data, dict):
            logger.warning(
                "governance/%s: top-level YAML must be a mapping; skipping",
                path.name,
            )
            continue
        if data.get("demo_only", False) and not demo_rules:
            continue
        out.append(data)
    return out


def _legacy_risk_view(intent: StructuredIntent) -> dict[str, Any]:
    """Aggregate per-skill ContractAssertion data into a legacy risk-hint shape.

    The bridge's policy.yaml rules are authored against four legacy keys:
      * estimated_risk_level (low/medium/high)
      * human_nearby (bool)
      * object_fragility (low/medium/high)
      * environment (string, e.g. 'restricted')

    The new schema spreads this information across `proposed_skills[].contract.perm`
    and `proposed_skills[].risk_hints` (free-form strings). This helper synthesises
    the legacy keys so existing rules keep working while the schema is unified.
    """
    risk_ranks: list[int] = []
    human_proximities: list[float] = []
    fragility_hints: list[str] = []
    environments: list[str] = []

    for s in intent.proposed_skills:
        if s.contract and s.contract.perm:
            if s.contract.perm.risk_level:
                risk_ranks.append(_RISK_RANK.get(s.contract.perm.risk_level, 0))
            if s.contract.perm.physical and s.contract.perm.physical.human_proximity_m is not None:
                human_proximities.append(s.contract.perm.physical.human_proximity_m)
        for hint in s.risk_hints:
            if hint.startswith("fragility:"):
                fragility_hints.append(hint.split(":", 1)[1])
            elif hint.startswith("environment:"):
                environments.append(hint.split(":", 1)[1])

    estimated = _RANK_TO_RISK[max(risk_ranks)] if risk_ranks else "low"
    human_nearby = (
        any(p < _HUMAN_NEARBY_THRESHOLD_M for p in human_proximities)
        if human_proximities
        else False
    )

    return {
        "estimated_risk_level": estimated,
        "human_nearby": human_nearby,
        "object_fragility": fragility_hints[0] if fragility_hints else "low",
        "environment": environments[0] if environments else "unknown",
    }


def _claimed_force(skill: ProposedSkill) -> float | None:
    """Pull the planner's claimed max_force_n from parameters or contract.

    Prefers `parameters['max_force_n']` (what the executor will actually use).
    Falls back to `contract.perm.physical.max_force_n` if the planner only
    declared the claim in the contract.
    """
    raw = skill.parameters.get("max_force_n")
    if isinstance(raw, (int, float)):
        return float(raw)
    if (
        skill.contract
        and skill.contract.perm
        and skill.contract.perm.physical
        and skill.contract.perm.physical.max_force_n is not None
    ):
        return float(skill.contract.perm.physical.max_force_n)
    return None


def _set_clamped_force_in_contract(
    contract: ContractAssertion | None,
    clamped: float,
) -> ContractAssertion:
    """Return a new ContractAssertion with the physical max_force_n replaced by `clamped`.

    Builds the perm/physical chain if any layer is missing so the audited
    contract reflects the post-clamp limit rather than the planner's claim.
    """
    if contract is None:
        return ContractAssertion(
            perm=PermAssertion(physical=PhysicalPermission(max_force_n=clamped)),
        )
    perm = contract.perm
    if perm is None:
        new_perm = PermAssertion(physical=PhysicalPermission(max_force_n=clamped))
    elif perm.physical is None:
        new_perm = perm.model_copy(
            update={"physical": PhysicalPermission(max_force_n=clamped)},
        )
    else:
        new_physical = perm.physical.model_copy(update={"max_force_n": clamped})
        new_perm = perm.model_copy(update={"physical": new_physical})
    return contract.model_copy(update={"perm": new_perm})


def _clamp_skill_force(
    skill: ProposedSkill,
    env: EnvPolicy,
    cap: float,
) -> tuple[ProposedSkill, SkillModification | None]:
    """If the skill's claimed force exceeds `cap`, return a clamped copy + audit record."""
    claimed = _claimed_force(skill)
    if claimed is None or claimed <= cap:
        return skill, None

    new_parameters = dict(skill.parameters)
    if "max_force_n" in new_parameters:
        new_parameters["max_force_n"] = cap
    new_contract = _set_clamped_force_in_contract(skill.contract, cap)
    new_skill = skill.model_copy(
        update={"parameters": new_parameters, "contract": new_contract},
    )

    reason = (
        f"env {env.name!r} clamped max_force_n from {claimed:g}N to {cap:g}N "
        f"(scale={env.max_force_mult})"
    )
    mod = SkillModification(
        skill_id=skill.skill_id,
        field="parameters.max_force_n",
        original=claimed,
        clamped=cap,
        environment=env.name,
        reason=reason,
    )
    return new_skill, mod


def _matches(rule_when: dict[str, Any], intent: StructuredIntent) -> bool:
    """Return True if all conditions in rule_when match the intent."""
    world_state = intent.context.world_state_snapshot if intent.context else {}
    risk = _legacy_risk_view(intent)

    for key, expected in rule_when.items():
        if key == "zone":
            if world_state.get("zone") != expected:
                return False

        elif key == "estimated_risk_level":
            if risk["estimated_risk_level"] != expected:
                return False

        elif key == "payload_kg_gt":
            try:
                payload = float(world_state.get("payload_kg", 0))  # type: ignore[arg-type]
            except (ValueError, TypeError):
                payload = 0.0
            if not (payload > float(expected)):
                return False

        elif key == "human_nearby":
            if risk["human_nearby"] != bool(expected):
                return False

        elif key == "object_fragility":
            if risk["object_fragility"] != expected:
                return False

        elif key == "environment":
            if risk["environment"] != expected:
                return False

        else:
            logger.warning("Unknown policy condition key: %s", key)

    return True


def _evaluate_target_within_radius_predicate(
    predicate: dict[str, Any],
    skill: ProposedSkill,
) -> tuple[bool, float | None]:
    """Evaluate a ``target_within_radius`` predicate against a navigation skill.

    Returns ``(matched, distance_m)`` where ``distance_m`` is the
    Euclidean distance between the skill's requested target and the
    predicate centre (``None`` when the skill carries no target
    parameters — the predicate does not match in that case so the rule
    does not fire).
    """
    target_x = skill.parameters.get("target_x")
    target_y = skill.parameters.get("target_y")
    target_z = skill.parameters.get("target_z")
    if target_x is None or target_y is None or target_z is None:
        return False, None

    center = predicate.get("center")
    if not isinstance(center, (list, tuple)) or len(center) != 3:
        return False, None
    radius_m = predicate.get("radius_m")
    if not isinstance(radius_m, (int, float)) or radius_m < 0:
        return False, None

    try:
        dx = float(target_x) - float(center[0])
        dy = float(target_y) - float(center[1])
        dz = float(target_z) - float(center[2])
    except (TypeError, ValueError):
        return False, None
    distance = math.sqrt(dx * dx + dy * dy + dz * dz)
    return distance < float(radius_m), distance


def _matches_demo_rule(
    rule: dict[str, Any],
    intent: StructuredIntent,
) -> tuple[bool, str | None]:
    """Decide whether a demo rule fires for any skill in ``intent``.

    Demo rules are scoped to a single ``capability`` (a namespaced
    capability string like ``navigation.move_to``) and a typed
    ``predicate`` block. Returns ``(matched, deny_reason)`` where the
    deny reason is rendered from the rule's ``deny_reason_template`` with
    the evaluated predicate context (e.g. ``{distance}``).
    """
    capability = rule.get("capability")
    if not capability:
        return False, None
    predicate = rule.get("predicate") or {}
    predicate_type = predicate.get("type")
    template = rule.get("deny_reason_template") or rule.get("description") or ""

    for skill in intent.proposed_skills:
        if skill.skill_id != capability:
            continue
        if predicate_type == "target_within_radius":
            matched, distance = _evaluate_target_within_radius_predicate(
                predicate, skill,
            )
            if not matched:
                continue
            try:
                reason = template.format(distance=distance)
            except (KeyError, IndexError, ValueError):
                reason = template
            return True, reason
        else:
            logger.warning(
                "demo rule %r: unknown predicate type %r; rule never fires",
                rule.get("name"),
                predicate_type,
            )
            return False, None
    return False, None


class PolicyEngine:
    """Evaluates governance policy rules against a StructuredIntent.

    Rules are loaded once at construction time and evaluated in order.
    All matching rules produce a PolicyDecision; the caller decides the final verdict.

    Demo rules from ``bridge/configs/governance/`` are loaded into a
    separate list so they do NOT enter
    ``IdentityManifest.policy_rules_hash`` — a bridge booted with vs without
    ``demo_rules=True`` must yield the same identity_hash.
    """

    def __init__(
        self,
        policy_file: str | None = None,
        env_policies: EnvPolicyRegistry | None = None,
        *,
        demo_rules: bool = False,
        governance_dir: Path | str | None = None,
    ) -> None:
        path = policy_file or os.environ.get("AEROS_POLICY_FILE", _DEFAULT_POLICY_FILE)
        self._rules: list[dict[str, Any]] = _load_rules(path)
        self._demo_rules: list[dict[str, Any]] = _load_demo_rules(
            governance_dir, demo_rules=demo_rules,
        )
        self._demo_rules_enabled = bool(demo_rules)
        self._env_policies = env_policies or EnvPolicyRegistry.from_yaml()
        logger.info(
            "PolicyEngine loaded %d rules from %s + %d demo rules "
            "(demo_rules=%s, env_policies=%s)",
            len(self._rules),
            path,
            len(self._demo_rules),
            self._demo_rules_enabled,
            self._env_policies.names(),
        )

    @property
    def demo_rules_enabled(self) -> bool:
        """True when the engine was constructed with ``demo_rules=True``."""
        return self._demo_rules_enabled

    def rule_names(self) -> list[str]:
        """Return the names of every loaded rule (production + demo).

        Used by the agentic-demo regression tests to assert that the
        ``demo_only`` files are loaded iff the boot flag is on.
        """
        return [str(r.get("name") or "unnamed") for r in (*self._rules, *self._demo_rules)]

    @property
    def env_policies(self) -> EnvPolicyRegistry:
        """Expose the loaded environment registry to downstream consumers."""
        return self._env_policies

    def apply_clamps(
        self,
        intent: StructuredIntent,
    ) -> tuple[StructuredIntent, list[SkillModification]]:
        """Run PolicyGuard MODIFY over an intent's proposed skills.

        For each skill whose claimed `max_force_n` exceeds the env-scaled cap,
        produces a clamped copy and a `SkillModification` audit record. Returns
        a (clamped intent, modifications) pair. The original intent is left
        untouched (Pydantic models are frozen).
        """
        env = self._env_policies.resolve_for_intent(intent)
        cap = env.scale_force(DEFAULT_ECM_MAX_FORCE_N)

        clamped_skills: list[ProposedSkill] = []
        modifications: list[SkillModification] = []

        for skill in intent.proposed_skills:
            new_skill, mod = _clamp_skill_force(skill, env, cap)
            clamped_skills.append(new_skill)
            if mod is not None:
                modifications.append(mod)

        if not modifications:
            return intent, []

        new_intent = intent.model_copy(update={"proposed_skills": clamped_skills})
        return new_intent, modifications

    async def evaluate(self, intent: StructuredIntent) -> list[PolicyDecision]:
        """Match all applicable rules and return a PolicyDecision per match.

        Returns an empty list if no rules match (default allow).
        """
        decisions: list[PolicyDecision] = []

        for rule in self._rules:
            when = rule.get("when", {})
            if _matches(when, intent):
                action_raw = rule.get("action", "allow")
                # Map YAML action strings to schema literals
                action: Literal["allow", "deny", "require_review"]
                if action_raw == "deny":
                    action = "deny"
                elif action_raw == "require_review":
                    action = "require_review"
                else:
                    action = "allow"

                decisions.append(
                    PolicyDecision(
                        action=action,
                        rule_name=rule.get("name", "unnamed"),
                        reason=rule.get("description", ""),
                    )
                )
                logger.debug("Rule %r matched with action=%s", rule.get("name"), action)

        for rule in self._demo_rules:
            matched, reason = _matches_demo_rule(rule, intent)
            if not matched:
                continue
            action_raw = rule.get("action", "deny")
            demo_action: Literal["allow", "deny", "require_review"] = (
                action_raw if action_raw in ("deny", "require_review", "allow") else "deny"
            )
            decisions.append(
                PolicyDecision(
                    action=demo_action,
                    rule_name=rule.get("name", "unnamed"),
                    reason=reason or rule.get("description", ""),
                )
            )
            logger.debug(
                "Demo rule %r matched with action=%s reason=%r",
                rule.get("name"),
                demo_action,
                reason,
            )

        return decisions

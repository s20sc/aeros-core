// Build a canonical AEROS StructuredIntent payload from the slim, LLM-facing
// arguments accepted by the `aeros_request` tool.

import { randomUUID } from "node:crypto";
import type {
  ContractAssertion,
  IntentContext,
  PermAssertion,
  PhysicalPermission,
  ProposedSkill,
  RiskLevel,
  StructuredIntent,
} from "./types.js";

export interface SkillArg {
  skill_id: string;
  ecm_id: string;
  parameters?: Record<string, string | number | boolean>;
  risk_level?: RiskLevel;
  human_proximity_m?: number;
  max_force_n?: number;
  // Free-form per-skill risk tags (e.g. "fragility:high", "environment:outdoor"),
  // surfaced in audit logs and read by the bridge's _legacy_risk_view helper.
  risk_hints?: string[];
}

export interface BuildIntentArgs {
  goal: string;
  goal_natural_language?: string;
  skills: SkillArg[];
  world_state?: Record<string, string | number | boolean>;
  planner_id?: string;
}

function buildPerm(skill: SkillArg): PermAssertion | undefined {
  const risk = skill.risk_level;
  const physical = buildPhysical(skill);
  if (!risk && !physical) {
    return undefined;
  }
  return {
    risk_level: risk ?? null,
    physical: physical ?? null,
  };
}

function buildPhysical(skill: SkillArg): PhysicalPermission | undefined {
  const proximity = skill.human_proximity_m;
  const force = skill.max_force_n;
  if (proximity === undefined && force === undefined) {
    return undefined;
  }
  return {
    human_proximity_m: proximity ?? null,
    max_force_n: force ?? null,
  };
}

function buildContract(skill: SkillArg): ContractAssertion | undefined {
  const perm = buildPerm(skill);
  if (!perm) {
    return undefined;
  }
  return { perm };
}

function buildSkill(skill: SkillArg): ProposedSkill {
  const contract = buildContract(skill);
  return {
    skill_id: skill.skill_id,
    ecm_id: skill.ecm_id,
    parameters: skill.parameters ?? {},
    risk_hints: skill.risk_hints ?? [],
    contract: contract ?? null,
  };
}

function buildContext(args: BuildIntentArgs): IntentContext | undefined {
  if (!args.world_state || Object.keys(args.world_state).length === 0) {
    return undefined;
  }
  return {
    world_state_snapshot: { ...args.world_state },
    constraints: [],
  };
}

export function buildStructuredIntent(args: BuildIntentArgs): StructuredIntent {
  const intent: StructuredIntent = {
    schema_version: "v1",
    intent_id: randomUUID(),
    planner_id: args.planner_id ?? "openclaw",
    timestamp: new Date().toISOString(),
    goal: {
      description: args.goal,
      natural_language: args.goal_natural_language ?? args.goal,
      priority: "normal",
    },
    proposed_skills: args.skills.map(buildSkill),
  };
  const context = buildContext(args);
  if (context) {
    intent.context = context;
  }
  return intent;
}

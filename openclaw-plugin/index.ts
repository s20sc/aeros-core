// AEROS plugin entry point.
//
// Registers two LLM-facing tools that submit robot-action intents to the AEROS
// FastAPI bridge for governance-checked execution:
//
//   * aeros_request — primary path. The LLM proposes a structured intent
//     (goal + ordered list of skills, optional per-skill risk + contract
//     assertions). The plugin builds a canonical StructuredIntent and POSTs
//     it to the bridge's /api/intent endpoint.
//
//   * aeros_quick_command — debug path. Sends a raw natural-language command
//     to the bridge's /api/command endpoint, which parses it server-side
//     using the in-tree mock planner. Useful for confirming the bridge is
//     reachable without crafting structured arguments.
//
// Both tools render the AEROSDecision (admission / policy / contract / audit
// trace + execution result if approved) as Markdown so the verdict is visible
// in the TUI and re-injected into the LLM's context.

import { Type } from "typebox";

import { AerosClient, AerosClientError } from "./src/client.js";
import { buildStructuredIntent, type SkillArg } from "./src/intent-builder.js";
import { renderResponse } from "./src/render.js";
import { definePluginEntry, type OpenClawPluginApi } from "./runtime-api.js";

const PLANNER_ID = "openclaw";

const RiskLevelEnum = Type.Union(
  [
    Type.Literal("low"),
    Type.Literal("medium"),
    Type.Literal("high"),
    Type.Literal("critical"),
  ],
  { description: "Risk level claim under the Perm dimension" },
);

const SkillSchema = Type.Object(
  {
    skill_id: Type.String({
      description:
        "Namespaced capability the AEROS bridge knows, e.g. 'manipulation.grasp', 'navigation.move_to'.",
    }),
    ecm_id: Type.String({
      description:
        "Versioned ECM package that supplies the skill, e.g. 'manip.grasp_basic'.",
    }),
    parameters: Type.Optional(
      Type.Record(Type.String(), Type.Union([Type.String(), Type.Number(), Type.Boolean()]), {
        description: "Skill arguments (primitives only).",
      }),
    ),
    risk_level: Type.Optional(RiskLevelEnum),
    human_proximity_m: Type.Optional(
      Type.Number({
        description:
          "Closest expected distance to a human in meters; AEROS treats <1.5 m as 'human nearby'.",
        minimum: 0,
      }),
    ),
    max_force_n: Type.Optional(
      Type.Number({
        description: "Maximum force this skill is permitted to apply, in newtons.",
        minimum: 0,
      }),
    ),
    risk_hints: Type.Optional(
      Type.Array(Type.String(), {
        description:
          "Free-form risk tags consumed by the bridge audit log, e.g. 'fragility:high', 'environment:outdoor'.",
      }),
    ),
  },
  { description: "One step of the plan." },
);

const RequestParams = Type.Object(
  {
    goal: Type.String({
      description:
        "Short imperative description of the user's goal, e.g. 'Pick up the red cup and place it into the tray'.",
    }),
    goal_natural_language: Type.Optional(
      Type.String({
        description: "Original wording of the user's request; defaults to `goal`.",
      }),
    ),
    skills: Type.Array(SkillSchema, {
      minItems: 1,
      description: "Ordered list of skill invocations to submit for governance.",
    }),
    world_state: Type.Optional(
      Type.Record(Type.String(), Type.Union([Type.String(), Type.Number(), Type.Boolean()]), {
        description:
          "Salient world-state hints the bridge's policy may key on (e.g., {'zone': 'restricted', 'object': 'red_cup'}).",
      }),
    ),
  },
  {
    additionalProperties: false,
    description:
      "Submit a structured robot-action intent to AEROS. The bridge runs admission, policy, contract, and execution gates, and returns the verdict + audit trace.",
  },
);

const QuickCommandParams = Type.Object(
  {
    command: Type.String({
      description:
        "Natural-language command. The bridge parses it server-side with the in-tree mock planner; primarily for debugging.",
    }),
  },
  {
    additionalProperties: false,
    description:
      "Send a raw natural-language command to AEROS for server-side parsing + governance. For real usage prefer aeros_request.",
  },
);

function describeError(err: unknown): string {
  if (err instanceof AerosClientError) {
    return [
      `## AEROS bridge error`,
      ``,
      `- HTTP status: \`${err.status}\``,
      `- Body: \`${err.body}\``,
    ].join("\n");
  }
  if (err instanceof Error && err.name === "AbortError") {
    return [
      `## AEROS bridge timeout`,
      ``,
      `Bridge did not respond within the configured timeout. Is it running?`,
      `Start with: \`uvicorn bridge.app.main:app --port 8000\``,
    ].join("\n");
  }
  if (err instanceof Error) {
    return `## AEROS bridge call failed\n\n\`${err.message}\``;
  }
  return `## AEROS bridge call failed\n\n\`${String(err)}\``;
}

export default definePluginEntry({
  id: "aeros",
  name: "AEROS",
  description:
    "Submit structured robot-action intents to the AEROS governance runtime.",
  register(api: OpenClawPluginApi) {
    const client = new AerosClient();

    api.registerTool({
      name: "aeros_request",
      description:
        "Submit a structured robot-action intent to AEROS for governance + execution. " +
        "Use this when the user asks the robot to do something physical. AEROS runs " +
        "admission (capability registry), policy (YAML rules), contract (per-ECM " +
        "compatibility), and (if approved) executes the skills in order. The response " +
        "is the verdict and full audit trace.",
      parameters: RequestParams,
      async execute(_id, params) {
        const intent = buildStructuredIntent({
          goal: params.goal,
          goal_natural_language: params.goal_natural_language,
          skills: params.skills as SkillArg[],
          world_state: params.world_state,
          planner_id: PLANNER_ID,
        });
        try {
          const response = await client.submitIntent(intent);
          return { content: [{ type: "text", text: renderResponse(response) }] };
        } catch (err) {
          return { content: [{ type: "text", text: describeError(err) }] };
        }
      },
    });

    api.registerTool({
      name: "aeros_quick_command",
      description:
        "Send a raw natural-language command to AEROS (parsed server-side via the bridge's mock planner). For quick smoke-testing only; prefer aeros_request for real planning.",
      parameters: QuickCommandParams,
      async execute(_id, params) {
        try {
          const response = await client.submitCommand(params.command);
          return { content: [{ type: "text", text: renderResponse(response) }] };
        } catch (err) {
          return { content: [{ type: "text", text: describeError(err) }] };
        }
      },
    });
  },
});

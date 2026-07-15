// Smoke test for the AEROS openclaw plugin's internal modules.
//
// Bypasses the OpenClaw runtime — directly imports the plugin's own code to
// prove the wire to the bridge works end-to-end (intent construction → HTTP
// post → render). The actual LLM-calls-tool path can only be verified by
// opening the OpenClaw TUI / chat once the gateway has registered the plugin.
//
// Usage:
//   .venv/bin/uvicorn bridge.app.main:app --port 8000   # (in another terminal)
//   node --experimental-strip-types openclaw-plugin/test/smoke-test.ts

import { strict as assert } from "node:assert";

import { AerosClient } from "../src/client.ts";
import { buildStructuredIntent } from "../src/intent-builder.ts";
import { renderResponse } from "../src/render.ts";

const BRIDGE_URL = process.argv[2] ?? "http://localhost:8000";

async function main(): Promise<void> {
  console.log(`smoke-test → ${BRIDGE_URL}\n`);

  const intent = buildStructuredIntent({
    goal: "Pick up the red cup and place it into the tray",
    skills: [
      {
        skill_id: "perception.locate_object",
        ecm_id: "perception.object_detect",
        parameters: { target: "red_cup" },
        risk_level: "medium",
      },
      {
        skill_id: "manipulation.grasp",
        ecm_id: "manip.grasp_basic",
        parameters: { object: "red_cup", max_force_n: 5 },
        risk_level: "medium",
        max_force_n: 5,
      },
    ],
    world_state: { object: "red_cup", target: "tray" },
    planner_id: "openclaw-plugin-smoke",
  });

  // Sanity check the constructed intent before sending.
  assert.equal(intent.schema_version, "v1", "schema_version");
  assert.equal(intent.proposed_skills.length, 2, "proposed_skills length");
  assert.equal(
    intent.proposed_skills[0].contract?.perm?.risk_level,
    "medium",
    "skill 0 perm.risk_level",
  );
  assert.equal(
    intent.proposed_skills[1].contract?.perm?.physical?.max_force_n,
    5,
    "skill 1 physical.max_force_n",
  );
  assert.equal(
    intent.context?.world_state_snapshot?.object,
    "red_cup",
    "world_state.object",
  );
  console.log("✓ buildStructuredIntent shape correct");

  const client = new AerosClient({ bridgeUrl: BRIDGE_URL, timeoutMs: 15_000 });
  const response = await client.submitIntent(intent);

  assert.equal(response.decision.final_verdict, "execute", "verdict");
  assert.equal(response.decision.admission.admitted, true, "admitted");
  assert.equal(response.execution_result?.success, true, "execution success");
  console.log("✓ POST /api/intent returned execute verdict");

  const md = renderResponse(response);
  assert.match(md, /AEROS verdict: \*\*EXECUTE\*\*/, "render verdict heading");
  assert.match(md, /Audit trace/, "render trace section");
  assert.match(md, /Execution ✓ success/, "render execution success line");
  console.log("✓ renderResponse produced expected Markdown");

  console.log("\nrendered output preview:");
  console.log("─".repeat(72));
  console.log(md);
  console.log("─".repeat(72));
}

await main();

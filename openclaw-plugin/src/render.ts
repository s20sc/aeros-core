// Render an AEROS bridge response as compact, human-readable Markdown so the
// LLM (and the user looking at the TUI) can see admission, policy, contract,
// and execution outcomes without parsing raw JSON.

import type { CommandResponse, ExecutionTraceEvent } from "./types.js";

const VERDICT_LABEL: Record<string, string> = {
  execute: "EXECUTE",
  deny: "DENY",
  require_human_review: "REQUIRE HUMAN REVIEW",
};

function renderTraceLine(evt: ExecutionTraceEvent): string {
  const stage = evt.stage.padEnd(9);
  const type = evt.event_type.padEnd(5);
  return `- \`[${stage}] ${type}\` ${evt.message}`;
}

export function renderResponse(response: CommandResponse): string {
  const { decision, execution_result, execution_id } = response;
  const lines: string[] = [];
  const verdictLabel = VERDICT_LABEL[decision.final_verdict] ?? decision.final_verdict;

  lines.push(`## AEROS verdict: **${verdictLabel}**`);
  lines.push("");
  lines.push(`**Reason:** ${decision.verdict_reason}`);
  lines.push("");

  // Admission
  lines.push("### Admission");
  lines.push(
    `- admitted: \`${decision.admission.admitted}\` — ${decision.admission.reason}`,
  );
  if (decision.admission.missing_capabilities.length > 0) {
    lines.push(
      `- missing capabilities: ${decision.admission.missing_capabilities.map((c) => `\`${c}\``).join(", ")}`,
    );
  }

  // Policy
  if (decision.policy_decisions.length > 0) {
    lines.push("");
    lines.push("### Policy decisions");
    for (const pd of decision.policy_decisions) {
      lines.push(`- \`${pd.action}\` rule **${pd.rule_name}** — ${pd.reason}`);
    }
  }

  // Contracts
  if (decision.contract_results.length > 0) {
    lines.push("");
    lines.push("### Contract checks");
    for (const cr of decision.contract_results) {
      const flag = cr.compatible ? "✓" : "✗";
      lines.push(
        `- ${flag} \`${cr.capability}\` (ecm: ${cr.ecm_name}) — ${cr.reason}`,
      );
    }
  }

  // Trace
  if (decision.trace.length > 0) {
    lines.push("");
    lines.push("### Audit trace");
    for (const evt of decision.trace) {
      lines.push(renderTraceLine(evt));
    }
  }

  // Execution result (only present when verdict was "execute")
  if (execution_result) {
    lines.push("");
    lines.push(
      `### Execution${execution_result.success ? " ✓ success" : " ✗ failed"}`,
    );
    if (execution_id) {
      lines.push(`- execution_id: \`${execution_id}\``);
    }
    for (const evt of execution_result.trace) {
      lines.push(renderTraceLine(evt));
    }
  } else if (decision.final_verdict === "require_human_review" && execution_id) {
    lines.push("");
    lines.push("### Pending human review");
    lines.push(`- execution_id: \`${execution_id}\``);
    lines.push(
      `- approve / abort / retry via \`POST /api/execution/${execution_id}/override\``,
    );
  }

  return lines.join("\n");
}

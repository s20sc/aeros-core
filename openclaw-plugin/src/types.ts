// Plain TypeScript shapes mirroring the AEROS bridge's StructuredIntent and
// AEROSDecision JSON schemas. We don't validate on the plugin side — the bridge
// returns 400 with a Pydantic error if the payload is malformed, and we surface
// that error verbatim to the user/LLM.

export type RiskLevel = "low" | "medium" | "high" | "critical";

export interface PhysicalPermission {
  motion?: string[];
  restricted_zones?: string[];
  human_proximity_m?: number | null;
  max_force_n?: number | null;
  human_contact_allowed?: boolean;
}

export interface PermAssertion {
  risk_level?: RiskLevel | null;
  physical?: PhysicalPermission | null;
  network_access?: boolean;
  audit_level?: "minimal" | "standard" | "enhanced" | null;
}

export interface ContractAssertion {
  // Currently only Perm is exercised end-to-end. The other dimensions accept
  // arbitrary objects and are passed through to the bridge unchanged.
  sig?: Record<string, unknown> | null;
  beh?: Record<string, unknown> | null;
  res?: Record<string, unknown> | null;
  perm?: PermAssertion | null;
  rec?: Record<string, unknown> | null;
  ver?: Record<string, unknown> | null;
}

export interface ProposedSkill {
  skill_id: string;
  ecm_id: string;
  parameters?: Record<string, string | number | boolean>;
  risk_hints?: string[];
  estimated_duration_seconds?: number | null;
  contract?: ContractAssertion | null;
}

export interface GoalSpec {
  description: string;
  natural_language: string;
  priority?: "normal" | "high" | "urgent";
}

export interface IntentContext {
  session_id?: string;
  world_state_snapshot?: Record<string, unknown>;
  constraints?: string[];
}

export interface StructuredIntent {
  schema_version: "v1";
  intent_id: string;
  planner_id: string;
  timestamp: string;
  goal: GoalSpec;
  proposed_skills: ProposedSkill[];
  context?: IntentContext;
}

// ---------------------------------------------------------------------------

export interface AdmissionResult {
  admitted: boolean;
  reason: string;
  missing_capabilities: string[];
}

export interface PolicyDecision {
  action: "allow" | "deny" | "require_review";
  rule_name: string;
  reason: string;
}

export interface ContractCheckResult {
  capability: string;
  ecm_name: string;
  compatible: boolean;
  reason: string;
}

export interface ExecutionTraceEvent {
  timestamp: string;
  stage: "admission" | "policy" | "contract" | "execution" | "recovery";
  event_type: "info" | "pass" | "warn" | "deny" | "error";
  message: string;
  metadata?: Record<string, string>;
}

export interface AEROSDecision {
  intent_goal: string;
  admission: AdmissionResult;
  policy_decisions: PolicyDecision[];
  contract_results: ContractCheckResult[];
  final_verdict: "execute" | "deny" | "require_human_review";
  verdict_reason: string;
  trace: ExecutionTraceEvent[];
}

export interface ExecutionResult {
  success: boolean;
  trace: ExecutionTraceEvent[];
}

export interface CommandResponse {
  execution_id: string | null;
  intent: Record<string, unknown>;
  decision: AEROSDecision;
  execution_result: ExecutionResult | null;
}

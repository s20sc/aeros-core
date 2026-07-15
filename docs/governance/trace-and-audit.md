# Trace and Audit

This document defines the role of execution trace and audit records in AEROS governance.

---

## Core Principle

> A decision explains whether execution was admissible.
> A trace explains what happened during execution.
> An audit record preserves governance-relevant evidence for accountability.

These must not be conflated.

---

## Trace vs Audit

| Concept | Primary Purpose | Typical Consumer |
|---------|-----------------|------------------|
| Trace | execution outcome and runtime sequence | planner/provider, developer, operator |
| Audit | accountability, review, and governance evidence | governance system, operator, reviewer |

### Trace focuses on:
- execution path, step outcomes, durations, final state, runtime governance events

### Audit focuses on:
- admissibility rationale, policy/review context, approvals/denials, operator actions, recovery/override history

---

## TraceReport Semantics

`TraceReport` is the provider-facing execution outcome object returned after execution completes, partially completes, or fails.

Core fields: `trace_id`, `intent_id`, `outcome`, `steps`, `governance_events`, `final_world_state`.

A trace is the factual summary of runtime behavior for a single intent. It does not replace the original `AEROSDecision`.

### Outcome Semantics

- **`success`** -- all approved steps completed successfully
- **`partial`** -- some steps completed, at least one failed or was interrupted
- **`failure`** -- execution did not successfully complete the intended work

These are execution outcomes, not governance verdicts.

---

## TraceStep Semantics

Each `TraceStep` records one skill-level execution result.

- `step_index` reflects execution ordering
- `skill_id` identifies the executed or attempted skill
- `outcome` describes actual runtime result, not planner expectation
- `error_message` present only when needed to explain failure

Trace steps should remain factual and avoid speculative reasoning.

---

## Governance Events in Trace

`governance_events` capture governance-relevant events during runtime:

- admission passed / contract check passed / policy allow
- execution started / watcher triggered / recovery attempted
- escalation raised / human override applied / execution completed

These explain not just what the robot did, but what governance events shaped the execution path.

---

## Decision, Trace, and Audit Lifecycle

1. provider submits `StructuredIntent`
2. AEROS returns `AEROSDecision`
3. if allowed, AEROS runs approved skills
4. AEROS returns `TraceReport`
5. AEROS preserves audit records throughout

| Object | Question it answers |
|--------|---------------------|
| `AEROSDecision` | Was the intent admissible? |
| `TraceReport` | What actually happened during execution? |
| Audit record | Why did the system make these governance choices? |

---

## Denied Intents and Audit

Denied intents produce no execution trace, but they should still be auditable.

Auditable denied events: policy denial, review required, contract incompatibility, operator rejection, invalid override attempt.

> Lack of execution does not mean lack of audit significance.

---

## Review, Override, and Recovery in Audit

### Review and Approval

If an intent enters `review`, audit should preserve: why review was required, who approved/rejected, when, what scope was granted, whether the intent changed before execution.

### Human Override

Every override should be auditable: actor identity, override type, timestamp, target intent/skill, rationale, resulting action.

Human override should never disappear into an unstructured log line.

### Recovery

Auditable recovery events: retry initiated, alternate skill selected, task downgraded, escalation triggered, recovery budget exhausted.

---

## Trace Visibility vs Audit Visibility

| Provider-visible | Governance-internal |
|------------------|---------------------|
| Final outcome, executed steps, governance events summary, final world state | Detailed policy match evidence, internal operator IDs, privileged approval metadata, compliance annotations |

This supports both usability and governance accountability.

---

## Logging Is Not Audit

| Raw Logs | Audit Records |
|----------|---------------|
| Verbose, implementation-specific, unstable | Structured, durable, reviewable |
| May be incomplete | Linked to intent/decision/trace IDs |
| Difficult to interpret | Meaningful for governance review |

AEROS should not assume generic logs alone are sufficient for auditability.

---

## Minimal Audit Expectations

At minimum, AEROS should preserve linkage across:

- `intent_id`, `decision_id`, `trace_id`
- governing verdict
- denial or review rationale
- escalation or override events
- final outcome

---

## Examples

### Successful Execution

Intent: `pick(cup)` + `place(tray)`. Decision: `allow`. Trace: both succeed, outcome = `success`. Audit: decision + execution linked, approval path recorded.

### Denied Execution

Intent: `pick(knife)` + `handover(person)`. Decision: `deny`. Trace: none. Audit: denial reason preserved, no execution occurred, decision path reviewable.

### Runtime Failure with Recovery

Intent: `move_to` + `pick(box)`. Decision: `allow`. Runtime: move succeeds, pick fails, watcher triggers, retry fails, operator notified. Trace: outcome = `failure`, governance events include watcher + recovery. Audit: failure not silent, recovery path visible, escalation preserved.

---

## Provider Responsibilities

1. treat `TraceReport` as the authoritative execution outcome
2. preserve linkage using `intent_id`
3. not reinterpret trace outcomes as governance verdicts
4. not assume absence of trace means absence of governance significance

---

## Pre-Execution Incompatibility

Pre-execution incompatibilities should be represented as governance/audit events rather than misreported as runtime failures. See [Contract Checking](contract-checking.md).

---

## Conservative Handling Rule

- decision semantics govern admissibility
- trace semantics govern execution outcome
- audit semantics govern accountability

Do not collapse these into a single "status" concept.

---

## Summary

- a **decision** determines whether execution is admissible
- a **trace** records what happened during execution
- an **audit record** preserves governance-relevant evidence for later review

> Trace tells the story of execution.
> Audit preserves the evidence of governance.

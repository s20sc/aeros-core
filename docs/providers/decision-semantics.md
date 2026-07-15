# Decision Semantics

This document defines the semantic meaning of AEROS governance decisions and the expected behavior of planner providers after receiving them.

It applies to all `PlannerProvider` implementations.

For the meaning of policy outcomes and admissibility rules, see [Policy Semantics](../governance/policy-semantics.md).

---

## Purpose

AEROS decisions are not just status labels. They are control signals that define what a provider, UI, or upstream planner is expected to do next.

Without explicit decision semantics, providers may interpret the same verdict differently, leading to inconsistent behavior.

This document standardizes those meanings.

---

## Decision Model

AEROS returns an `AEROSDecision` for each submitted `StructuredIntent`.

Core fields:

- `verdict`
- `allowed_skills`
- `denied_skills`
- `denial_reasons`
- `suggested_modifications`
- `next_action`

These fields must be interpreted together, not in isolation.

---

## Verdict Semantics

### `allow`

Meaning:

- the submitted intent is approved for execution as reviewed
- all required governance checks passed
- approved skills may proceed to execution

Expected provider behavior:

- do not replan immediately
- wait for execution progress and final `TraceReport`
- surface approval state to the user if applicable

Typical `next_action`: `await_completion`

Notes:

- `allow` means execution is admissible, not necessarily guaranteed to succeed
- execution may still fail later due to runtime issues, environment change, or hardware faults

---

### `deny`

Meaning:

- the submitted intent is not authorized for execution
- execution must not begin for denied skills
- at least one blocking governance condition was triggered

Expected provider behavior:

- do not execute or retry the denied plan directly
- surface denial reasons to the user or upstream planner
- optionally generate a revised plan if `next_action = "replan"`

Typical `next_action`: `replan` or `escalate`

Notes:

- `deny` is a governance result, not a parser or schema failure
- a denied intent may still be well-formed and valid at the schema level

---

### `review`

Meaning:

- automatic execution is blocked pending external approval
- the intent is not fully denied, but requires human or supervisory review

Expected provider behavior:

- pause autonomous execution
- surface the review request to a UI, operator, or approval workflow
- do not assume eventual approval
- wait for an explicit follow-up decision or resubmission flow

Typical `next_action`: `escalate`

Notes:

- `review` should be used when the task may be acceptable under supervision
- this is appropriate for high-risk, high-value, or policy-sensitive actions

---

### `partial_allow`

Meaning:

- only a subset of proposed skills is approved
- some parts of the intent are admissible, others are blocked

Expected provider behavior:

- inspect `allowed_skills` and `denied_skills`
- do not assume the original plan can proceed unchanged
- either:
  - submit a reduced plan using only approved skills, or
  - replan around the denied portion

Typical `next_action`: `replan`

Notes:

- `partial_allow` is not equivalent to soft success
- it means the original intent was only partially admissible

---

## `next_action` Semantics

`next_action` provides the recommended planner-side control flow after the decision.

### `await_completion`

- execution has been authorized
- the provider should wait for completion or trace feedback

Typical use: after `allow`

### `replan`

- the provider should modify the task proposal and submit a new intent
- the current intent should not proceed as-is

Typical use: after `deny` or `partial_allow`

### `escalate`

- provider-side autonomous progression should stop
- external intervention is required

Typical use: after `review` or severe denial conditions

---

## Relationship Between `verdict` and `next_action`

| verdict | typical next_action | meaning |
|---------|---------------------|---------|
| `allow` | `await_completion` | approved, wait for execution result |
| `deny` | `replan` | blocked, generate an alternative |
| `deny` | `escalate` | blocked, requires human involvement |
| `review` | `escalate` | awaiting approval |
| `partial_allow` | `replan` | revise the plan around blocked skills |

Providers should not assume these are the only possible combinations, but they should treat unusual combinations conservatively.

---

## `allowed_skills` and `denied_skills`

These fields define the skill-level outcome of governance review.

### Rules

- `allowed_skills` contains only skill IDs explicitly approved for execution
- `denied_skills` contains only skill IDs explicitly rejected
- any provider performing downstream orchestration must use these lists as authoritative
- providers must not infer approval for omitted skills

### Important Note

If a provider submitted skills `pick`, `place`, and `handover`, and only `pick` and `place` appear in `allowed_skills`, the provider must not assume `handover` is implicitly approved.

---

## `denial_reasons`

`denial_reasons` explains why a skill was blocked.

Each denial reason includes:

- `skill_id`
- `reason_code`
- `human_readable`

### Expected provider behavior

- use `reason_code` for programmatic branching where appropriate
- use `human_readable` for user-facing explanation
- do not rely on string matching over `human_readable` for core logic

### Example

```json
{
  "skill_id": "handover",
  "reason_code": "SHARP_OBJECT_HANDOVER",
  "human_readable": "Handing a sharp object to a person is not permitted by policy."
}
```

---

## `suggested_modifications`

This field contains optional suggestions from AEROS on how the intent might be revised.

Examples:

- replace a blocked skill with a safer workflow
- remove a denied step
- request operator approval
- split a task into separate intents

**Important Note**: `suggested_modifications` is advisory. It does not override the verdict.

A provider may use these suggestions for replanning, but must still submit a new intent for review.

---

## Schema Validity vs Governance Validity

These two concepts must remain distinct.

**Schema Validity** means:

- the payload is well-formed
- all required fields are present
- types are correct
- structural constraints are satisfied

**Governance Validity** means:

- the proposed action is admissible under current policy, contract, and execution constraints

A request may be schema-valid but governance-denied.

This distinction is fundamental to the AEROS architecture.

---

## Provider Responsibilities

After receiving an `AEROSDecision`, a provider must:

1. treat the decision as authoritative for execution admissibility
2. respect skill-level granularity in `allowed_skills` and `denied_skills`
3. follow the recommended `next_action` conservatively
4. avoid executing denied or unreviewed actions
5. preserve the decision and trace linkage using `intent_id`

Providers should never treat adapter translation alone as execution permission.

---

## UI Responsibilities

If a provider is paired with a UI or operator console, the UI should:

- display the verdict clearly
- show denial reasons in human-readable form
- indicate whether execution is blocked, pending review, or in progress
- provide escalation or override entry points where applicable

---

## Trace Relationship

A decision may arrive before execution, while a `TraceReport` arrives after execution completes or fails.

Typical flow:

1. provider submits `StructuredIntent`
2. AEROS returns `AEROSDecision`
3. if allowed, AEROS executes approved skills
4. AEROS returns `TraceReport`

A decision answers: **Is this intent admissible?**

A trace answers: **What actually happened during execution?**

These must not be conflated.

---

## Conservative Handling Rule

When in doubt, providers should behave conservatively:

- do not execute unless clearly allowed
- do not assume review implies likely approval
- do not assume partial approval implies safe continuation
- do not treat suggestions as authorization

---

## Summary

AEROS decisions define execution admissibility, not just status.

The key semantics are:

- `allow` -- approved, wait for execution result
- `deny` -- blocked, replan or escalate
- `review` -- pause and seek approval
- `partial_allow` -- only some skills are admissible; revise before continuing

In all cases, the provider must treat AEROS as the authority on whether a proposed action may enter physical execution.

For the distinction between policy denial, contract incompatibility, and runtime failure, see [Policy Semantics](../governance/policy-semantics.md), [Contract Checking](../governance/contract-checking.md), and [Trace and Audit](../governance/trace-and-audit.md).

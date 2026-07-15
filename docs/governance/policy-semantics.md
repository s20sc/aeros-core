# Policy Semantics

This document defines the semantic role of policy in AEROS governance.

It explains what policy acts on, how policy interacts with planner proposals, how policy decisions affect execution admissibility, and how policy outcomes are reflected in `AEROSDecision`.

---

## Core Principle

> A schema-valid intent is not necessarily policy-admissible.

A planner may produce a well-formed `StructuredIntent` that passes structural validation, yet the proposed action may still be denied, restricted, or escalated by policy.

Policy operates after translation/validation and before physical execution authorization.

---

## What Policy Acts On

### 1. Goal-Level Intent

- overall task category, urgency, whether the goal involves a human, hazardous object, or restricted area
- example: "hand a knife to a person" may trigger a goal-level denial

### 2. Skill-Level Proposals

- each proposed skill evaluated independently (`pick`, `handover`, `move_to`)
- this allows AEROS to deny one skill while approving another (basis for `partial_allow`)

### 3. ECM-Level Constraints

- certain ECMs may be disallowed in regulated environments
- experimental or untrusted ECMs may require review or be blocked

### 4. Parameter-Level Conditions

- target object = `"knife"`, payload weight > threshold, destination zone = `"restricted"`
- allows policy to deny otherwise valid skills under unsafe arguments

### 5. Contextual Conditions

- current zone, world state, session constraints, human nearby, operational mode, time-based restrictions
- policy depends not only on what was proposed, but also on when and where

---

## Policy Is Authoritative

Policy decisions are authoritative with respect to execution admissibility:

- providers must not override a deny decision autonomously
- adapters must not treat translation success as permission
- UI layers must not interpret review as implicit approval
- execution must not begin unless governance has permitted it

Policy is not advisory metadata. It is a control boundary.

---

## Relationship to Planner Hints

Planners may supply `risk_hints`, world-state assumptions, urgency, or inferred environmental tags. These are useful but not authoritative.

**Rule**: planner-provided hints are advisory inputs to governance, not substitutes for policy evaluation.

- a planner may label a task as `"low"` risk; policy may still deny it
- absence of a planner risk hint does not imply safety
- a misleading risk hint must not weaken governance enforcement

---

## Relationship to Schema Validation

| Stage | Question |
|-------|----------|
| Schema validation | Is this intent structurally well-formed? |
| Policy evaluation | Is this intent admissible under current governance rules? |

A request can be schema-valid and policy-denied. Providers and UIs must not conflate these.

---

## Policy Outcomes

### `allow`

- policy found no blocking condition
- execution may proceed subject to other governance checks
- does not guarantee execution success

### `deny`

- one or more policy rules prohibit execution
- blocked skills must not enter physical execution
- final for that submitted intent unless a revised intent is submitted

### `review`

- policy does not fully prohibit the action
- autonomous execution is blocked pending external approval
- review is not soft approval

### `partial_allow`

- policy approves only a subset of proposed skills
- providers must inspect `allowed_skills` and `denied_skills`
- the original plan cannot proceed unchanged

---

## Policy and `next_action`

| policy outcome | typical next_action | meaning |
|---------------|---------------------|---------|
| `allow` | `await_completion` | execution may proceed |
| `deny` | `replan` | planner should revise |
| `deny` | `escalate` | human intervention required |
| `review` | `escalate` | approval required |
| `partial_allow` | `replan` | revise around blocked skills |

---

## Policy and Human Override

Policy may require human review, but human override does not erase policy semantics.

- a denied action may require explicit privileged override through a separate mechanism
- a review state may transition to approval only through authorized supervisory action
- all such transitions should be auditable

Human override is an additional control path, not a replacement for policy.

---

## Policy and Runtime Changes

If context changes materially during execution, runtime governance may need to halt, trigger recovery, escalate, or re-evaluate admissibility.

Policy is not only a submission-time concept. It may also influence runtime monitoring and enforcement.

---

## Policy Failure Modes to Avoid

1. **Treating planner metadata as policy truth** -- `"risk": "low"` from a planner accepted without policy review
2. **Treating schema-valid as policy-approved** -- valid `StructuredIntent` sent directly to execution
3. **Treating `review` as likely approval** -- UI proceeds as if execution is only slightly delayed
4. **Treating `partial_allow` as soft success** -- provider continues original plan despite denied skills
5. **Applying policy only at goal level** -- whole task accepted or rejected without skill-level analysis

---

## Examples

### Policy Allow

- `pick(cup)` + `place(tray)`, tabletop zone, low-risk object
- result: `allow`

### Policy Deny

- `pick(knife)` + `handover(person)`, human interaction + sharp object
- result: `deny`, reason: `SHARP_OBJECT_HANDOVER`

### Policy Review

- `open_container(secure_box)`, authorized lab, high-value object
- result: `review`, autonomous execution blocked until approval

### Partial Allow

- `move_to(room_a)` allowed, `open_cabinet` allowed, `handover(person)` denied
- result: `partial_allow`, planner should replan around denied skill

---

## Trace and Audit

Policy outcomes should be reflected not only in decisions, but also in trace and audit records where relevant. See [Trace and Audit](trace-and-audit.md).

---

## Provider Responsibilities

1. treat policy outcomes as authoritative
2. respect skill-level granularity in allow/deny outcomes
3. never execute denied or unreviewed actions autonomously
4. use `next_action` conservatively
5. preserve decision context using `intent_id`

---

## Summary

In AEROS, policy is the governance boundary that determines execution admissibility.

- policy is authoritative, not advisory
- planner hints are useful, but not trusted policy facts
- schema-valid does not mean policy-allowed
- policy may act at goal, skill, ECM, parameter, and context level
- providers and UIs must treat policy outcomes conservatively

> Policy is the layer that turns planner proposals into governed physical-world admissibility decisions.

Policy admissibility is distinct from executability. For invocation compatibility rules, see [Contract Checking](contract-checking.md).

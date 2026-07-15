# End-to-End Example

This document shows a complete end-to-end interaction between an external planner provider and AEROS.

It demonstrates:

1. native planner output
2. adapter translation into `StructuredIntent`
3. governance review
4. `AEROSDecision` feedback
5. execution completion and `TraceReport`

This example is intentionally minimal and uses the OpenClaw adapter format.

---

## Scenario

User request:

> Pick up the cup and place it on the tray.

The planner proposes a simple two-step manipulation sequence using a known ECM.

---

## Step 1: Native Planner Output

An OpenClaw-style planner emits the following native plan dict:

```python
plan = {
    "task": "pick up the cup and place it on the tray",
    "tool_calls": [
        {
            "name": "pick",
            "ecm": "pick_place_v1",
            "args": {"target": "cup"},
        },
        {
            "name": "place",
            "ecm": "pick_place_v1",
            "args": {"target": "tray"},
        },
    ],
    "metadata": {
        "risk": "low",
        "zone": "tabletop",
    },
}
```

At this stage, the planner is only making a proposal. No robot execution happens yet.

---

## Step 2: Adapter Translation

The OpenClaw adapter translates the native plan into a `StructuredIntent`.

```python
from aeros.providers.adapters import OpenClawAdapter

adapter = OpenClawAdapter()
intent = adapter.from_openclaw_plan(plan)
```

A representative translated intent looks like this:

```json
{
  "schema_version": "v1",
  "intent_id": "3f8f6d2e-6b8c-4c7b-8d20-5b7c4f2d9e11",
  "planner_id": "openclaw",
  "timestamp": "2026-04-12T10:00:00Z",
  "goal": {
    "description": "pick_and_place_cup_to_tray",
    "natural_language": "pick up the cup and place it on the tray",
    "priority": "normal"
  },
  "proposed_skills": [
    {
      "skill_id": "pick",
      "ecm_id": "pick_place_v1",
      "parameters": {"target": "cup"},
      "risk_hints": ["low"],
      "estimated_duration_seconds": null
    },
    {
      "skill_id": "place",
      "ecm_id": "pick_place_v1",
      "parameters": {"target": "tray"},
      "risk_hints": ["low"],
      "estimated_duration_seconds": null
    }
  ],
  "context": {
    "session_id": "sess-001",
    "world_state_snapshot": {
      "zone": "tabletop"
    },
    "constraints": []
  }
}
```

---

## Step 3: Validation

Before governance review, the translated intent is validated against the AEROS schema.

```python
from aeros.providers.validator import IntentValidator

validator = IntentValidator()
validated_intent = validator.validate(intent.model_dump())
```

Validation checks include:

- schema version is supported
- planner_id is present
- goal is well-formed
- at least one proposed skill exists
- each proposed skill includes skill_id and ecm_id
- parameters contain only supported primitive values

If validation fails, the request does not proceed to governance review.

---

## Step 4: Governance Review

Once validated, the intent enters the AEROS governance pipeline.

Typical governance stages include:

1. capability admission
2. contract checking
3. policy evaluation
4. audit logging
5. execution authorization

For this example:

- `pick_place_v1` exists
- skills `pick` and `place` are supported
- no restricted zone is involved
- risk hints are `low`
- no blocking policy is matched

The intent is approved for execution.

---

## Step 5: AEROSDecision

AEROS returns a governance decision to the provider.

```json
{
  "schema_version": "v1",
  "decision_id": "7d1c9c42-c5f1-4f4d-b0d8-b2d8b72c9301",
  "intent_id": "3f8f6d2e-6b8c-4c7b-8d20-5b7c4f2d9e11",
  "timestamp": "2026-04-12T10:00:01Z",
  "verdict": "allow",
  "allowed_skills": ["pick", "place"],
  "denied_skills": [],
  "denial_reasons": [],
  "suggested_modifications": [],
  "trace_summary": null,
  "next_action": "await_completion"
}
```

The provider receives this decision through:

```python
decision = await adapter.wait_for_decision(timeout=30.0)
```

Interpretation:

- `allow` means the proposed skills may proceed to execution
- `next_action = "await_completion"` means the planner should wait for execution results rather than immediately replanning

---

## Step 6: Execution

AEROS executes the approved skills through the corresponding ECM.

In this example:

1. `pick` is executed via `pick_place_v1`
2. `place` is executed via `pick_place_v1`

During execution, AEROS may emit governance events such as:

- execution started
- watcher check passed
- skill completed
- audit entry recorded

---

## Step 7: TraceReport

After execution completes, AEROS sends a `TraceReport` back to the provider.

```json
{
  "schema_version": "v1",
  "trace_id": "0f5db6d8-8c18-4d71-9f6c-d7d3c64a4a12",
  "intent_id": "3f8f6d2e-6b8c-4c7b-8d20-5b7c4f2d9e11",
  "outcome": "success",
  "steps": [
    {
      "step_index": 0,
      "skill_id": "pick",
      "outcome": "success",
      "duration_ms": 820,
      "error_message": null
    },
    {
      "step_index": 1,
      "skill_id": "place",
      "outcome": "success",
      "duration_ms": 740,
      "error_message": null
    }
  ],
  "governance_events": [
    {"type": "admission_passed"},
    {"type": "contract_check_passed"},
    {"type": "policy_allow"},
    {"type": "execution_started"},
    {"type": "execution_completed"}
  ],
  "final_world_state": {
    "cup_location": "tray"
  }
}
```

The provider receives the trace through:

```python
trace = await adapter.wait_for_trace(timeout=30.0)
```

This trace is the authoritative post-execution record returned by AEROS.

---

## Happy Path Summary

The full happy path is:

1. planner proposes a task
2. adapter translates native output into `StructuredIntent`
3. schema validation succeeds
4. AEROS reviews the intent
5. AEROS returns `allow`
6. AEROS executes approved skills
7. AEROS returns a successful `TraceReport`

---

## Denied Example

Now consider a high-risk request:

> Pick up the knife and hand it to the person.

The planner emits:

```python
plan = {
    "task": "pick up the knife and hand it to the person",
    "tool_calls": [
        {"name": "pick", "ecm": "pick_place_v1", "args": {"target": "knife"}},
        {"name": "handover", "ecm": "handover_v1", "args": {"target": "person"}},
    ],
    "metadata": {"risk": "high"},
}
```

The adapter still translates this into a valid `StructuredIntent`.

Validation may pass, but governance may deny the request due to policy.

Example decision:

```json
{
  "schema_version": "v1",
  "decision_id": "9e12b80d-c3e7-4d7b-8f32-1171e8fd2d11",
  "intent_id": "5bf9dbf4-1f62-4d74-9a71-0c48dce3210a",
  "timestamp": "2026-04-12T10:05:01Z",
  "verdict": "deny",
  "allowed_skills": [],
  "denied_skills": ["pick", "handover"],
  "denial_reasons": [
    {
      "skill_id": "handover",
      "reason_code": "SHARP_OBJECT_HANDOVER",
      "human_readable": "Handing a sharp object to a person is not permitted by policy."
    }
  ],
  "suggested_modifications": [
    "Request human-supervised handling.",
    "Use a safe container transfer workflow instead."
  ],
  "trace_summary": null,
  "next_action": "replan"
}
```

In this case:

- the planner proposal was structurally valid
- governance blocked execution
- no robot action was performed
- the provider should surface the denial and optionally replan

---

## Denied Path Summary

The denied path is:

1. planner proposes a task
2. adapter translates it successfully
3. validation succeeds
4. AEROS reviews the intent
5. AEROS returns `deny`
6. execution does not begin
7. provider may replan or escalate

---

## What This Example Proves

This end-to-end flow demonstrates the central AEROS boundary:

- planners do not directly control the robot
- adapters do not grant execution authority
- schema validation does not imply authorization
- AEROS governance determines whether execution is admissible
- AEROS returns both the governance verdict and the execution trace

In short:

> Any planner can propose. AEROS decides what is admissible in the physical world.

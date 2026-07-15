# Schema Reference

All AEROS Provider SDK types are Pydantic v2 frozen models. All fields marked `auto` are generated at construction time.

For interpretation and evolution rules, see:

- [Decision Semantics](decision-semantics.md)
- [Versioning and Compatibility](versioning-and-compatibility.md)

---

## StructuredIntent

Full intent submitted by a planner provider to AEROS for governance review.

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `schema_version` | `str` | `"v1"` | Schema version identifier |
| `intent_id` | `str` | auto UUID | Unique identifier for this intent |
| `planner_id` | `str` | required | Provider that generated this intent |
| `timestamp` | `str` | auto ISO 8601 UTC | Creation timestamp |
| `goal` | `GoalSpec` | required | Structured goal specification |
| `proposed_skills` | `list[ProposedSkill]` | required (min 1) | Skills proposed for execution |
| `context` | `IntentContext` | default | Session and world state context |

---

## GoalSpec

Structured representation of a planner goal.

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `description` | `str` | required | Structured goal description |
| `natural_language` | `str` | required | Human-readable goal |
| `priority` | `"normal" \| "high" \| "urgent"` | `"normal"` | Execution priority |

---

## ProposedSkill

A skill proposed by the planner for execution.

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `skill_id` | `str` | required | Skill identifier |
| `ecm_id` | `str` | required | ECM that provides this skill |
| `parameters` | `dict[str, str \| int \| float \| bool]` | `{}` | Skill execution parameters |
| `risk_hints` | `list[str]` | `[]` | Risk tags from the planner |
| `estimated_duration_seconds` | `float \| None` | `None` | Optional duration estimate |

---

## IntentContext

Contextual metadata accompanying a structured intent.

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `session_id` | `str` | auto UUID | Session identifier |
| `world_state_snapshot` | `dict[str, object]` | `{}` | World state at time of submission |
| `constraints` | `list[str]` | `[]` | Execution constraints |

---

## AEROSDecision

Governance decision returned by AEROS for a submitted intent.

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `schema_version` | `str` | `"v1"` | Schema version |
| `decision_id` | `str` | auto UUID | Unique decision identifier |
| `intent_id` | `str` | required | Intent this decision applies to |
| `timestamp` | `str` | auto ISO 8601 UTC | Decision timestamp |
| `verdict` | `"allow" \| "deny" \| "review" \| "partial_allow"` | required | Governance verdict |
| `allowed_skills` | `list[str]` | `[]` | Skill IDs approved for execution |
| `denied_skills` | `list[str]` | `[]` | Skill IDs denied |
| `denial_reasons` | `list[DenialReason]` | `[]` | Reasons for each denial |
| `suggested_modifications` | `list[str]` | `[]` | Suggested changes from AEROS |
| `trace_summary` | `TraceSummary \| None` | `None` | Attached trace summary if available |
| `next_action` | `"await_completion" \| "replan" \| "escalate"` | `"await_completion"` | Recommended next action |

---

## DenialReason

Reason a specific skill was denied.

| Field | Type | Description |
|-------|------|-------------|
| `skill_id` | `str` | The denied skill |
| `reason_code` | `str` | Machine-readable reason code (e.g. `ZONE_VIOLATION`) |
| `human_readable` | `str` | Human-readable explanation |

---

## TraceReport

Full execution trace report sent back to the planner after execution.

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `schema_version` | `str` | `"v1"` | Schema version |
| `trace_id` | `str` | auto UUID | Unique trace identifier |
| `intent_id` | `str` | required | Intent this trace corresponds to |
| `outcome` | `"success" \| "partial" \| "failure"` | required | Overall execution outcome |
| `steps` | `list[TraceStep]` | required | Per-skill step results |
| `governance_events` | `list[dict]` | `[]` | Governance events during execution |
| `final_world_state` | `dict[str, object]` | `{}` | World state after execution |

---

## TraceStep

Individual step in an execution trace.

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `step_index` | `int` | required | 0-based step index |
| `skill_id` | `str` | required | Skill that was executed |
| `outcome` | `"success" \| "failure" \| "skipped"` | required | Step outcome |
| `duration_ms` | `int` | `0` | Execution duration in milliseconds |
| `error_message` | `str \| None` | `None` | Error message if failed |

---

## TraceSummary

High-level summary of an execution trace (attached to `AEROSDecision`).

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `steps_completed` | `int` | `0` | Number of successfully completed steps |
| `steps_failed` | `int` | `0` | Number of failed steps |
| `duration_ms` | `int` | `0` | Total execution duration |
| `audit_ref` | `str \| None` | `None` | Reference to audit log entry |

---

## ProviderConfig

Configuration for a planner provider connection.

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `provider_id` | `str` | required | Provider identifier |
| `aeros_endpoint` | `str` | `"http://localhost:8000"` | AEROS governance endpoint |
| `protocol` | `"rest" \| "grpc"` | `"rest"` | Communication protocol |
| `auth_token` | `str \| None` | `None` | Bearer auth token |
| `timeout_seconds` | `float` | `30.0` | Request timeout |
| `extra` | `dict[str, object]` | `{}` | Provider-specific extra config |

---

## JSON Schema Validation

`StructuredIntent` is validated against the bundled JSON Schema before parsing:

```python
from aeros.providers.validator import IntentValidator

validator = IntentValidator()
intent = validator.validate(raw_dict)  # raises IntentValidationError on failure
```

Schema file: `aeros/providers/schemas/structured_intent.v1.json`

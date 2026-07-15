# StructuredIntent Schema Specification

**Schema**: `bridge.schemas.structured_intent.StructuredIntent`  
**Version**: 1.0  
**Status**: Normative  
**Boundary**: Planner → AEROS

---

## Purpose

`StructuredIntent` is the canonical boundary protocol between any external planner and AEROS. It is the only format AEROS's admission, policy, and contract pipelines accept. No planner may communicate with AEROS's execution layer by any other means.

See [ADR-003](../adr/ADR-003-structured-intent-as-boundary-protocol.md) for the architectural rationale.

---

## Schema Definition

```
StructuredIntent
├── goal: str                         [required]
├── plan: list[str]                   [required]
├── requested_capability: list[str]   [required]
├── risk_hint: RiskHint               [optional, defaults to low-risk]
│   ├── environment: str              [default: "unknown"]
│   ├── object_fragility: enum        [low|medium|high, default: low]
│   ├── human_nearby: bool            [default: false]
│   ├── estimated_risk_level: enum    [low|medium|high, default: low]
│   └── extra: dict[str, str]        [default: {}]
├── context: dict[str, str] | None    [optional, default: null]
└── planner_id: str | None            [optional, default: null]
```

---

## Field Definitions

### `goal` (str, required)

A human-readable description of the high-level objective.

- Used in audit logs, UI displays, and `AEROSDecision.intent_goal`.
- Should be concise (under 200 characters).
- Not parsed by AEROS for semantic content — governance decisions are made from structured fields (`plan`, `requested_capability`, `context`), not from `goal`.

**Examples**:
- `"Pick the red cube and place it in the recycling bin"`
- `"Locate the patient's medication tray and deliver it to Room 4"`

---

### `plan` (list[str], required)

An ordered list of sub-task names the planner wants AEROS to execute sequentially.

- Each entry is a short, named identifier (e.g., `"locate_object"`, `"grasp_and_place"`).
- Names are matched against registered ECM contracts during the contract check phase.
- Order is preserved. AEROS executes sub-tasks in list order unless an earlier step fails.
- Must be non-empty.

**Example**: `["locate_object", "navigate_to_bin", "grasp_and_place"]`

---

### `requested_capability` (list[str], required)

The set of robot capabilities required to execute this intent.

- Evaluated against AEROS's registered capability registry during admission.
- If any listed capability is not registered, admission fails with `missing_capabilities` populated.
- Capability names must exactly match registered ECM capability identifiers.
- Order does not matter (treated as a set for admission checking).
- Must be non-empty.

**Example**: `["locate_object", "grasp_and_place"]`

---

### `risk_hint` (RiskHint, optional)

Planner-supplied advisory risk metadata. AEROS treats this as an input to policy evaluation, not as a definitive risk assessment.

**Sub-fields**:

| Field | Type | Default | Description |
|---|---|---|---|
| `environment` | str | `"unknown"` | Operating environment label (e.g., `"warehouse"`, `"lab"`, `"outdoor"`) |
| `object_fragility` | `low\|medium\|high` | `"low"` | Fragility of the primary object being manipulated |
| `human_nearby` | bool | `false` | Whether a human is in or near the robot's workspace |
| `estimated_risk_level` | `low\|medium\|high` | `"low"` | Planner's overall risk estimate |
| `extra` | dict[str, str] | `{}` | Arbitrary risk metadata not covered by standard fields |

**Important**: AEROS may override planner risk estimates using its own sensor data and watcher system. `risk_hint` supplements but does not replace AEROS's assessment.

---

### `context` (dict[str, str] | None, optional)

An arbitrary key-value bag for information that policy rules may need but that does not fit other fields.

- All keys and values must be strings. Serialize non-string data before populating.
- Policy rules in `configs/policy.yaml` reference context keys by name.
- If `null`, the context is treated as empty during policy evaluation.

**Example**: `{"zone": "restricted", "operator_id": "OP-42", "shift": "night"}`

---

### `planner_id` (str | None, optional)

Identifier of the planner that submitted this intent.

- Used for audit logging in `ExecutionTraceEvent.metadata`.
- Should match the `PlannerProvider.planner_id` property of the submitting provider.
- If `null`, the intent is logged as originating from an anonymous planner.

---

## Lifecycle

```
Planner constructs StructuredIntent
         │
         ▼
Pydantic validation at construction (extra="forbid")
         │
         ▼
Submitted to AEROS bridge API
         │
         ▼
AEROS Admission Check (requested_capability vs registry)
         │
         ▼
AEROS Policy Evaluation (plan, risk_hint, context vs policy.yaml)
         │
         ▼
AEROS Contract Check (plan steps vs ECM contracts)
         │
         ▼
AEROSDecision returned to planner
```

The `StructuredIntent` object is immutable from the moment it is submitted to AEROS. AEROS does not modify it.

---

## Validation Rules

- `extra="forbid"`: Any field not defined in the schema causes a `ValidationError` at construction time. This prevents schema drift across planner implementations.
- `plan` must be a non-empty list.
- `requested_capability` must be a non-empty list.
- `risk_hint` enum fields accept only the defined literal values. Unknown values cause `ValidationError`.

---

## Versioning Rules

| Change Type | Version Impact | Migration Required |
|---|---|---|
| Add new optional field with default | Patch (backward compatible) | No |
| Remove existing field | Major | Yes — document in CHANGELOG.md |
| Change type of existing field | Major | Yes — document in CHANGELOG.md |
| Change enum values | Major | Yes — document in CHANGELOG.md |
| Add new required field | Major | Yes — all existing planners must be updated |

The schema version is tracked in the bridge package version (`bridge/__init__.py`), not embedded in the `StructuredIntent` schema itself. AEROS and planner adapters should be deployed at matching schema versions.

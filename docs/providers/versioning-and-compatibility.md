# Versioning and Compatibility

This document defines the versioning and compatibility rules for the AEROS Provider SDK, including schema evolution, adapter compatibility, and expectations for breaking vs non-breaking changes.

---

## Versioning Surfaces

AEROS has multiple versioning surfaces that should not be conflated.

| Surface | Example | What it describes |
|---------|---------|-------------------|
| Repository / Package Version | `0.5.0` | Overall software release |
| Schema Version | `"v1"` | Provider-facing data contract shape and semantics |
| Provider Version | `"1.0.0"` | A specific adapter implementation |
| ECM / Skill Version | `"2.0.0"` | Capability package, independent of SDK |

**Core principle**: repository version, schema version, and provider version are related but not interchangeable. A repository may move from `0.5.0` to `0.6.0` without changing `schema_version = "v1"` if the provider-facing contract remains compatible.

---

## Schema Compatibility Rules

### Backward-Compatible Changes (no new schema version needed)

- adding optional fields
- adding optional metadata entries
- clarifying documentation without changing behavior
- tightening validation only for previously invalid states

These changes do not require a new schema version if older clients can continue to parse and interpret payloads safely.

### Breaking Changes (new schema version required)

A new schema version (e.g., `v2`) is required when any of the following occurs:

- removing or renaming an existing field
- changing the meaning of a field
- changing a field type incompatibly
- changing required/optional status in a breaking direction
- changing core decision semantics (e.g., redefining `review`)
- introducing enum values that older consumers would mis-handle

**Examples of breaking changes**:

- `goal.natural_language` is removed
- `verdict = "review"` changes meaning from "pause pending approval" to "execute under restricted mode"
- `allowed_skills` changes from `list[str]` to `list[AllowedSkill]`

### Semantic Compatibility Matters

Compatibility is not only about field shape. It is also about meaning.

Even if a field name and type do not change, redefining its semantics is still a breaking change and requires a new schema version.

---

## Version Declaration Rules

### StructuredIntent

Every submitted `StructuredIntent` must include a supported `schema_version`. AEROS must reject intents using unsupported schema versions.

### AEROSDecision and TraceReport

Must declare the schema version under which they are emitted. The returned schema version should be compatible with the submitted intent's schema version.

### Adapter Support Declaration

Each adapter should explicitly document which schema versions it supports:

- supports `StructuredIntent` schema v1
- emits `AEROSDecision` schema v1
- emits `TraceReport` schema v1

---

## Compatibility Matrix

| Component | Supported Schema | Notes |
|-----------|-----------------|-------|
| OpenClawAdapter | v1 | native plan dict to StructuredIntent |
| ClaudeLLMAdapter | v1 | Anthropic tool_use to StructuredIntent |
| RuleEngineAdapter | v1 | deterministic world-state rules |
| Governance Engine | v1 | returns AEROSDecision and TraceReport |

This matrix should appear in release notes whenever compatibility changes.

---

## Unknown Fields

- unknown optional fields should be ignored unless explicitly marked critical
- unknown required fields must trigger validation failure
- unknown enum values should be treated conservatively and never assumed safe

**Unknown governance verdicts must never be interpreted permissively.**

---

## Enum Evolution Rules

### Safe Additions

Adding a new enum value may be backward-compatible only if all consumers are documented to treat unknown values conservatively.

### Unsafe Additions

Adding a new `verdict` such as `"allow_with_constraints"` is breaking unless all providers already know how to interpret it safely.

---

## Migration Guidance

When introducing a new schema version:

1. publish the new schema files
2. update reference documentation
3. document semantic differences clearly
4. provide migration examples from old to new payloads
5. declare adapter and governance support status
6. deprecate old versions gradually

**Recommended migration policy**:

- new schema version introduced as opt-in first
- overlap period where both old and new versions are accepted
- explicit deprecation notice before removing old support

---

## Deprecation Policy

Deprecation should include:

- what is deprecated
- what to use instead
- when removal is expected
- whether behavior remains identical during the overlap period

Deprecated fields should not silently change meaning before removal.

---

## Provider Responsibilities

Providers must:

1. emit supported schema versions only
2. reject unsupported decision or trace formats they cannot safely interpret
3. document their supported schema versions
4. avoid permissive fallback behavior for unknown governance semantics
5. preserve `intent_id` linkage across versions

Providers should fail explicitly if compatibility is uncertain.

---

## Recommended Strategy for v0.x Releases

During early-stage development:

- keep provider-facing schema at `v1` as long as possible
- evolve implementation behind the schema without unnecessary protocol churn
- reserve `v2` for real semantic or structural breaks
- prefer additive, optional extension over premature redesign

This stabilizes the ecosystem around the provider contract even while the codebase evolves.

---

## Examples

### Non-Breaking Change

**Change**: add optional field `IntentContext.operator_id: str | None = None`

**Result**: schema version remains `v1`. Older consumers can ignore the field.

### Breaking Structural Change

**Change**: replace `allowed_skills: list[str]` with `allowed_skills: list[AllowedSkill]`

**Result**: requires `v2`. Migration guide needed. Adapters must declare support.

### Breaking Semantic Change

**Change**: redefine `review` to mean "execute with supervision" instead of "pause pending approval"

**Result**: requires `v2`. Decision semantics document must be updated.

---

## Summary

Keep schema versions stable when compatibility is preserved. Introduce a new schema version whenever structure or meaning changes in a way that could break safe interoperability.

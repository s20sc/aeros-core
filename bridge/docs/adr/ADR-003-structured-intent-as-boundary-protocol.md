# ADR-003: StructuredIntent Is the Only Boundary Protocol

**Status**: Accepted  
**Date**: 2026-04-10  
**Deciders**: AEROS architecture team

---

## Context

AEROS must accept task requests from planners with different internal representations: natural language goals, symbolic plans, LLM tool-call sequences, behavior trees, etc. A boundary protocol is needed that:
- Is expressive enough to carry all information AEROS needs for governance.
- Is stable enough to version and maintain across planner implementations.
- Is simple enough that any planner can produce it without significant integration effort.

Without a single canonical format, each planner integration requires custom AEROS-side parsing, multiplying maintenance burden and introducing inconsistent governance behavior across planner types.

## Decision

**`StructuredIntent` is the only boundary protocol between any external planner and AEROS.**

Concretely:
- Every planner must serialize its task intent into a valid `StructuredIntent` before submitting to AEROS.
- AEROS's admission, policy, and contract pipelines operate exclusively on `StructuredIntent` — they do not accept raw natural language, JSON-RPC calls, behavior tree XML, or any other format.
- `StructuredIntent` is a versioned Pydantic schema with `extra="forbid"`. Unknown fields cause validation failure at the boundary, preventing accidental schema drift.
- AEROS returns an `AEROSDecision` — equally structured and versioned. The response format is also a single canonical schema.

### What StructuredIntent Carries

| Field | Purpose |
|---|---|
| `goal` | Human-readable intent summary (for logs and UI) |
| `plan` | Ordered sub-task names the planner wants executed |
| `requested_capability` | Required ECM capabilities (admission gate input) |
| `risk_hint` | Planner-supplied advisory risk metadata |
| `context` | Arbitrary key-value bag for policy rule evaluation |
| `planner_id` | Audit identity of the submitting planner |

### Versioning Rules
- The schema version is tracked in the package version, not embedded in the schema itself.
- Additive field additions (new optional fields with defaults) are backward compatible.
- Any removal or type change of an existing field requires a major version bump and a migration path documented in `CHANGELOG.md`.

## Consequences

**Positive:**
- Single parsing and validation path inside AEROS — governance logic does not branch per planner type.
- Schema validation at the boundary provides an early-failure guarantee: malformed intents are rejected before touching any robot state.
- New planners integrate without changing AEROS internals.

**Negative:**
- Planners with continuous or streaming action spaces (e.g., reactive controllers) cannot express their full intent in a single `StructuredIntent`. These use cases require wrapping in discrete checkpoints — a limitation that future work may address with a streaming extension.
- The `context` bag is untyped (`dict[str, str]`). Policy rules that depend on typed context values must document their key conventions explicitly.

## Alternatives Rejected

### Alternative 1: Raw Natural Language as Input
Rejected. Natural language is ambiguous and non-verifiable. AEROS cannot deterministically evaluate policy rules against it, and admission checking (does AEROS have the required capabilities?) is impossible without structured capability names.

### Alternative 2: Per-Planner API Endpoints
Rejected. Per-planner APIs multiply governance surface area linearly with the number of planners. Each new endpoint requires its own validation, policy mapping, and contract resolution logic. `StructuredIntent` collapses this to a single integration point.

---

*This protocol is the foundational contract of the AEROS bridge. All implementations must produce and consume only `StructuredIntent` / `AEROSDecision` at the boundary.*

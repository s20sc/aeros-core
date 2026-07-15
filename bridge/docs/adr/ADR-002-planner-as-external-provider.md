# ADR-002: OpenClaw/LLM Planners Are External Providers, Not Peers

**Status**: Accepted  
**Date**: 2026-04-10  
**Deciders**: AEROS architecture team

---

## Context

AEROS must interoperate with multiple AI planning systems: OpenClaw, Claude-based orchestrators, and future LLM agents. The relationship between AEROS and these planners must be defined precisely, because the chosen model determines:
- Where governance logic lives.
- Whether AEROS can be reused across planner ecosystems without modification.
- How trust and authority are allocated between the planning system and the execution runtime.

Two candidate models were considered: treating planners as **peers** (equal participants in a shared control loop) or treating them as **external providers** (clients that submit requests to AEROS).

## Decision

**OpenClaw, Claude, and any LLM planner are external Providers, not Peers.**

Concretely:
- A Provider connects to AEROS via the standard `PlannerProvider` interface and submits `StructuredIntent` objects.
- AEROS does not embed into any planner's process, plugin system, or state machine.
- AEROS does not expose an API that gives planners read/write access to internal AEROS state.
- Planners have no veto power over AEROS decisions. A planner may resubmit a revised `StructuredIntent` if denied, but AEROS's verdict is final for any given submission.
- The `PlannerProvider` interface is the only contract AEROS enforces on planners. Planners may implement any internal architecture they choose.

## Consequences

**Positive:**
- AEROS is fully planner-agnostic. Adding a new planner requires only implementing `PlannerProvider` — no changes to AEROS internals.
- Governance remains centralized in AEROS regardless of which planner is active.
- Planners can be tested in isolation using mock AEROS responses.

**Negative:**
- Planners cannot observe AEROS's internal state (capability registry, watcher data) directly. They must request this information through defined query endpoints. This requires additional API design work.
- Tight feedback loops (planner adapting based on live robot state) require AEROS to expose a state observation API, which must be designed carefully to avoid leaking execution authority.

## Alternatives Rejected

### Alternative 1: AEROS as a Built-in Tool Inside OpenClaw
Rejected. Making AEROS a tool in OpenClaw's tool registry subordinates AEROS's governance role to OpenClaw's orchestration logic. OpenClaw could choose not to invoke AEROS, bypassing governance entirely. AEROS must be outside the planner's control plane.

### Alternative 2: Shared State Machine Between AEROS and Planner
Rejected. A shared state machine creates tight coupling, making it impossible to swap planners without modifying AEROS internals. It also creates ambiguity about which system's state is authoritative when they diverge.

---

*This decision is binding. Future work may introduce a negotiation protocol (multi-turn `StructuredIntent` refinement) that gives planners more feedback, but the Provider/Runtime boundary remains intact.*

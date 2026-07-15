# ADR-001: AEROS Is the Sole Robot-Side Runtime Owner

**Status**: Accepted  
**Date**: 2026-04-10  
**Deciders**: AEROS architecture team

---

## Context

AEROS is designed as a physical-world governance and execution substrate for robotic systems. As external AI planners (OpenClaw, Claude-based agents, etc.) gain the ability to issue complex multi-step robot commands, a clear ownership model is required: who has final authority over what the robot actually does?

Without a clear answer, two failure modes arise:
1. Planners bypass safety checks by calling the execution layer directly.
2. Multiple runtimes contend for control, creating inconsistent state and unpredictable behavior.

## Decision

**AEROS is the sole robot-side runtime owner.**

Concretely:
- Only AEROS may invoke the robot execution layer (motion planners, actuator drivers, sensor pipelines).
- Any external planner — regardless of capability or trust level — must submit a `StructuredIntent` to AEROS and await an `AEROSDecision`.
- No planner may bypass AEROS to call robot APIs directly. This constraint is enforced architecturally: the execution layer is not exposed to external planner processes.
- AEROS holds the canonical capability registry. A planner requesting a capability that is not registered in AEROS is denied at admission, before any execution begins.

## Consequences

**Positive:**
- Single point of governance enforcement — policy and safety rules live in one place.
- Full audit trail: every execution event passes through AEROS's trace system.
- Planner diversity: any planner that speaks `StructuredIntent` is compatible without modification to the execution layer.

**Negative:**
- All planner output must be serializable into `StructuredIntent`. Planners with highly dynamic or continuous action spaces require adapter work.
- Latency: every command passes through AEROS's admission/policy/contract pipeline. Acceptable for deliberate manipulation tasks; may require optimization for high-frequency reactive control.

## Alternatives Rejected

### Alternative 1: Dual Ownership (Planner + AEROS share execution authority)
Rejected. Dual ownership introduces race conditions on robot state, ambiguous responsibility when a safety rule is violated, and makes audit logs untrustworthy (actions may originate from either owner).

### Alternative 2: AEROS as an OpenClaw Plugin
Rejected. Embedding AEROS inside OpenClaw inverts the dependency: AEROS's governance scope would be limited to whatever OpenClaw exposes. AEROS must remain planner-agnostic to govern any future planner. Making it a plugin of one specific planner defeats this purpose.

---

*This decision is binding for all bridge implementations. Revisit only if a new execution paradigm (e.g., real-time control loops at >1 kHz) fundamentally cannot route through AEROS's pipeline.*

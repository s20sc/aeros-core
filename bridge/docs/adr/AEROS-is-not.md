# AEROS Is Not

> This document defines AEROS by negation first, then by positive statement.
> Clarity about what AEROS is NOT prevents misuse, prevents wrong integrations,
> and prevents scope creep that would compromise its core governance role.

---

## AEROS Is NOT a General-Purpose Agent

AEROS does not reason about goals. It does not plan sequences of actions. It does not decide *what* a robot should do in an open-ended sense.

Planning is the job of the external planner (OpenClaw, Claude, or any other system). AEROS's job starts after the planner has decided what it wants and expressed that decision as a `StructuredIntent`.

## AEROS Is NOT a Robot Operating System

AEROS does not provide device drivers, sensor abstractions, real-time control loops, or hardware interfaces. Those are provided by the underlying robot platform (ROS, proprietary SDKs, etc.).

AEROS sits above the robot OS, consuming its outputs (capability registry, sensor events) and governing its inputs (execution commands).

## AEROS Is NOT a Planning System

AEROS does not generate plans, does not evaluate plan quality, and does not suggest better plans when it rejects one. If a `StructuredIntent` is denied, AEROS says why — but it is the planner's responsibility to generate a revised intent if it chooses to retry.

## AEROS Is NOT an OpenClaw Clone

AEROS does not replicate OpenClaw's task orchestration, tool-call routing, or LLM integration. AEROS and OpenClaw are complementary:

- OpenClaw (or any LLM planner): decides *what to do*.
- AEROS: decides *whether it is admissible to do it in the physical world*.

Embedding AEROS functionality inside OpenClaw, or vice versa, would violate ADR-001 and ADR-002.

## AEROS Is NOT a Middleware Bus

AEROS is not a message broker, event bus, or service mesh. It does not route arbitrary messages between system components. It has a specific, narrow role: evaluate `StructuredIntent`, return `AEROSDecision`.

## AEROS Is NOT Responsible for Planner Correctness

If a planner submits a `StructuredIntent` that is syntactically valid but semantically wrong (e.g., the goal description doesn't match the plan steps), AEROS processes it as submitted. AEROS is not a planner debugger. Planner correctness is the planner's responsibility.

---

## AEROS IS: Runtime Control Plane

AEROS is the runtime control plane that mediates between AI planners and robot execution. It is the system that decides whether a planner's intent may proceed to physical execution.

## AEROS IS: Physical-World Admissibility Layer

AEROS enforces the boundary between the digital world (plans, goals, language) and the physical world (actuators, forces, real-space motion). Before any physical action occurs, AEROS checks:
1. Does AEROS have the required capabilities? (Admission)
2. Do governance policies permit this action in this context? (Policy)
3. Are the requested capabilities contract-compatible with available ECMs? (Contract)

## AEROS IS: Governance and Execution Substrate

AEROS provides the governance substrate that makes robotic AI systems trustworthy: structured audit trails, policy-driven access control, human override hooks, and recovery mechanisms. These are not add-ons — they are the core product.

## AEROS IS: The Final Arbiter of Physical Action

> **Any agent can propose. AEROS decides what is admissible in the physical world.**

This is the core statement of AEROS's role. Planners propose. AEROS decides.

No planner, regardless of capability or trust level, may execute a physical action without AEROS's explicit `final_verdict: execute`. This constraint is not a configuration option — it is an architectural invariant.

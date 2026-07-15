# AEROS architecture

This document maps the **seven core beliefs** of AEROS to where each one
is implemented in this codebase. Read it once when you onboard, return to
it when you need to remember why a particular module exists, and update
it whenever a load-bearing belief is reified somewhere new.

It is not an API reference; the code is. It is a guide to the *why*.

```
+-----------------------------+        +------------------------------+
|  Any planner                |        |  Any backend                 |
|  (openclaw / Claude Code /  |        |  (MockRobot / SimulatedFranka|
|   custom LLM agent)         |        |   / ROS2Robot / RealRobot)   |
+--------------+--------------+        +---------------+--------------+
               |                                       ^
   StructuredIntent                                    |
        (boundary)                                ECM dispatch
               |                                       |
               v                                       |
        +--------------------------------------------------+
        |   AEROS bridge (FastAPI :8000)                  |
        |                                                  |
        |   admission → policy → MODIFY → human_override   |
        |          → contract → executor                   |
        |                                                  |
        |   AEROSDecision (boundary, with audit trace)     |
        +--------------------------------------------------+
```

---

## Belief 1 — Single-Agent Robot Principle

*One robot = one persistent agent. No multi-agent fragmentation inside a
single robot.*

- **`src/aeros/runtime/persistent_agent.py`**: `PersistentAgent =
  IdentityManifest + EpisodicMemory`. Constructed once per robot at
  bridge startup; the manifest is `frozen=True` so callsites cannot
  swap π_A or M_A^id mid-run.
- **`bridge/app/main.py:lifespan`**: builds exactly one PersistentAgent
  and stores it on `app.state.persistent_agent`. There is no path that
  spawns sibling agents inside the same bridge process.
- **`/api/agent/identity`**: exposes the singleton's identity hash so an
  external probe can confirm there is exactly one persistent identity per
  bridge instance.

If you ever feel the need to create a "sub-agent" or "coordinator agent"
inside a single robot, that is a smell. Look at federation (Belief 7)
instead.

---

## Belief 2 — Identity stays frozen, capabilities evolve

*π_A and M_A^id never change; only ECM versions evolve. "Learning without
losing identity."*

- **`IdentityManifest` (frozen dataclass)** holds `system_prompt`,
  `env_policies_hash`, `policy_rules_hash`, `ecm_registry_hash`,
  `persona_hash`, `runtime_version`, `schema_version`. The hash is over
  a sorted JSON serialisation, deterministic across dict orderings.
- **`hash_ecm_registry`** intentionally hashes only capability **names**,
  not versions. A safe ECM upgrade (v1 → v2 of the same capability)
  preserves the registry hash; an unsafe one (capability removed,
  renamed, or added) flips it.
- **`hash_persona`** folds the PersonaProfile into identity.
  Editing `bridge/configs/persona.yaml` flips identity by design — the
  robot's "soul" (risk appetite, human-check style, verbosity) is part
  of who it is. ECM version upgrades still preserve identity.
- **`PersistentAgent.identity_drift()`** returns 0.0 by construction; it
  becomes 1.0 only if a callsite mutated `_current_manifest` in place.
  `assert_identity_preserved()` is the hard-stop check at episode
  boundaries.
- **`/api/evolution/upgrade`** is the live demonstration:
  switching active ECM version returns a response carrying
  `identity_hash` byte-identical to the pre-upgrade hash. The most
  counter-intuitive product claim, made observable in 30 seconds.
- **`tests/runtime/test_persistent_agent.py`** has the invariance proofs
  as executable tests (ECM version change preserves identity; capability
  addition flips it; replacing the manifest flips it).
- **`tests/runtime/test_persona.py`** pins the persona-hash contributions
  (different persona → different identity).
- **`bridge/tests/integration/test_evolution_endpoints.py:test_upgrade_preserves_identity_hash`**
  asserts the live invariance.

If a future feature requires changing the manifest mid-run, that is a
violation of Belief 2. Negotiate the change explicitly: ship a new
manifest version + a migration path, do not edit in place.

### Persona — the soul layer

Governance answers *"is this allowed?"*. Persona answers *"how does
this robot prefer to act when it has a choice?"*. Each customer's
robot can ship with a different temperament — same governance code,
different "how" on top.

- **`bridge/configs/persona.yaml`** + `persona.cautious.yaml` +
  `persona.ambitious.yaml`. Every value constrained to a fixed
  enumeration (risk_appetite ∈ conservative/balanced/aggressive,
  human_check ∈ never/on_uncertainty/on_high_risk/always, value_ordering,
  verbosity, accept_unsoaked_ecm + min_ecm_soak_days, tags).
- **`src/aeros/runtime/persona.py:PersonaProfile`** — frozen dataclass
  + `load_persona()` with strict validation (typo at load time fails
  loudly).
- **`GET /api/agent/persona`** + **`aeros_query_persona`** MCP tool
  expose the loaded profile to the planner.
- Persona feeds `IdentityManifest.persona_hash` (above) — the soul is
  PART of identity. ECM upgrades preserve identity; persona edits flip it.

To swap the persona: copy `persona.cautious.yaml` (or any alternative)
to `persona.yaml` and restart the bridge. `identity_hash` will flip
intentionally — same governance, different soul = different agent.

---

## Belief 3 — Governance is a runtime, not prompt rules

*admission / policy / contract / runtime safety / human override / audit
live in an independent layer between LLM and actuator. Any LLM plugs in.*

- **`bridge/app/aeros/`**: every gate is its own module —
  `admission.py`, `policy.py`, `contract.py`, `runtime_safety.py`,
  `human_override.py`, `recovery_bridge.py`, `watcher_bridge.py`,
  `executor_bridge.py`. The orchestrator `bridge.py:AEROSBridge.process`
  is the only file that knows the gate ordering.
- **No gate calls back to the LLM.** Decisions are made from the
  StructuredIntent + the bridge's frozen configuration. This is what
  makes "any LLM plugs in" mean what it says.
- **`bridge/configs/env_policies.yaml`** and
  **`bridge/configs/policy.yaml`** are operator-editable. Changing them
  flips the manifest hash (Belief 2), which is intentional — the agent's
  identity is partly defined by its governance rules.
- **`src/aeros/governance/runtime_safety.py`**: the `RuntimeSafety`
  class does the per-step force/velocity/workspace/forbidden-zone check,
  with sub-millisecond overhead. Wired into
  `SimulatedFrankaRobot._settle()` via the optional `safety=` ctor arg.

The LLM never appears as a dependency in `bridge/app/aeros/`. If you
catch yourself adding `import anthropic` or similar there, you have
broken Belief 3.

---

## Belief 4 — Capabilities are versioned packages with contracts

*ECM is a contractually versioned package, not a tool or a skill.*

- **`src/aeros/providers/contract.py`**: the 6-dimensional
  `ContractAssertion` (Sig / Beh / Res / Perm / Rec / Ver). All six
  dimensions are optional at the boundary; the bridge fills in defaults
  from the registered ECM contract.
- **`src/aeros/providers/types.py:ProposedSkill`** carries the contract
  field on every skill the planner proposes; the bridge validates each
  invocation against the ECM-side declared contract during admission.
- **`bridge/configs/contracts/*.json`**: ECM-side contract declarations
  (what the ECM commits to). Loaded by `bridge/app/aeros/contract.py`.
  All six dimensions are enforced: violations
  hard-fail; Ver review signals (breaking_changes / resource_change /
  policy_change) escalate to require_human_review via Gate 3.5.
- **`aeros ecm` CLI**: `package` zips a directory
  with `manifest.json` + impl files into a `.aecm`; `install` extracts
  into `bridge/configs/contracts/` and `bridge/app/ecm/<slug>/`; `list`
  / `inspect` are read-side. Code-level registration in
  `bridge/app/main.py:_build_ecm_registry` is left to the operator —
  auto-rewriting bridge code is too risky to do silently.
- **`/api/evolution/*`**: `register` / `upgrade` /
  `rollback` / `active` / `registry` / `audit`. Per-capability version
  tracking with audit. The full gated/shadow/rollback machinery
  in `src/aeros/evolution/` is unused for now — when wired, /upgrade
  will run validations before flipping `active_ecm_versions`.

If you want to add a "tool" to the system, you are probably actually
adding an ECM. Define its contract first, the implementation second.

---

## Belief 5 — Boundary protocol, not API

*`StructuredIntent → AEROSDecision` is a specification. Any planner. Any
backend.*

- **`src/aeros/providers/types.py`** holds the canonical schema; the
  bridge re-exports it from `bridge/schemas/structured_intent.py` and
  `bridge/schemas/aeros_decision.py`. There is exactly one definition.
- **`POST /api/intent`** accepts the canonical StructuredIntent JSON
  from any planner that knows the schema. **`POST /api/intent/{planner}`**
  takes a planner-native shape (e.g. openclaw plan dict) and runs it
  through a server-side adapter. **`POST /api/command`** takes raw
  natural language and runs the bridge's internal mock parser.
- **`src/aeros/providers/adapters/`** hosts one adapter per planner
  family (openclaw, claude_llm, rule_engine, template). Adding a new
  planner = drop one adapter; no core changes.
- **`bridge/mcp/aeros_mcp_server.py`** ships a stdio MCP server with 9
  tools — both the action side (`aeros_request`, `aeros_quick_command`,
  `aeros_approve_review`, `aeros_upgrade_capability`) and the read side
  (`aeros_query_identity`, `aeros_query_persona`, `aeros_query_evolution`,
  `aeros_get_trace`, `aeros_list_capabilities`). Any MCP-aware LLM client
  drives the bridge through this.
- **`Robot` ABC** at `src/aeros/interfaces.py` is the symmetric story
  on the backend side. `MockRobot`, `ROS2Robot`, `RealRobot`,
  `SimulatedFrankaRobot` all implement the same minimal interface.

If a feature would force AEROS to know about a particular LLM brand or
a particular hardware backend in its core, push back. Add an adapter
instead.

---

## Belief 6 — Audit is structural, not a feature

*Every decision produces a structured, cause-id-linked trace. Compliance
is fabric, not a layer.*

- **`bridge/schemas/aeros_decision.py:ExecutionTraceEvent`** is the
  trace primitive: `timestamp`, `stage`, `event_type`, `message`,
  `metadata`. Every gate appends events; nothing in the orchestrator is
  exempt.
- **`AEROSDecision.trace`** is non-optional and returned on every
  response. **`AEROSDecision.modifications`** records every PolicyGuard
  MODIFY clamp with original/clamped values + reason.
  **`AEROSDecision.human_review`** records the authority mode and
  trigger when the verdict is `require_human_review`.
- **`/api/execution/{id}/trace`** retrieves the full audit chain after
  the fact. **`/api/execution/{id}/override`** records human approve/abort
  /retry actions back into the same chain.
- **`PersistentAgent.episodic_memory`** mirrors every processed intent
  into M_A^ep so an audit query at the agent level (not just per-run)
  has the data.

If you implement a new gate or a new event type, it must emit a trace
event. Silent decisions are not allowed.

---

## Belief 7 — Federation > swarm

*Multi-robot = federated single-agent runtimes. Each robot internally
remains a single coherent agent.*

- **`src/aeros/fleet/`**: registry, supervision, trust, delegation,
  comms. Built around the assumption that each entry is a complete
  AEROS bridge (federation member), not a thread or coroutine inside
  one bridge.
- The fleet wiring is not exercised end-to-end yet (it is a future
  product surface). When it lands, the contract is: each member exposes
  its own `/api/agent/identity` and `/api/intent`; the federation layer
  composes their decisions, never dissolves them.
- A "swarm" abstraction that owns multiple actuators inside one bridge
  process is *not* the AEROS pattern. If you find yourself building
  that, you are building Belief 7's opposite.

---

## Identity scope: two domains, two soul stacks

A clarification needed because the same words ("agent", "identity",
"soul", "memory") show up in both AEROS and the operator-side tooling
that drives it (typically Openclaw, sometimes Claude Code, GPT-X, a
custom client). Both have agents-with-identity. They are not the same
agents.

**AEROS PersistentAgent** is the **robot's** identity certificate. It
lives in the bridge process, ships with the deployed robot, is what
the customer buys, is what compliance / insurance / regulators attach
to. Its memory (`M_A^ep`, future `M_A^sem` on the
roadmap) is the robot's life history
— what *this physical machine* did and learned. Its `identity_hash`
is invariant across LLM swaps, ECM upgrades, and operator turnover.

**Operator-side agents** (e.g. Openclaw's orchestrator et al., a Claude Code
session, a custom GUI's chat persona) have their **own** identity
mechanism, scoped to the operator's daily work. Their memory is
"conversations with this user about their projects." They are
laptop-resident, operator-bought, operator-replaceable. When the
operator switches employer or the laptop is reimaged, that agent's
identity is gone — and that's fine because it never tracked a
physical robot.

The two soul stacks compose at exactly one seam: when an
operator-side agent acts as the **LLM Planner** for an AEROS robot,
it emits StructuredIntent over MCP / HTTP and the bridge processes it
through the six gates. That seam is a protocol, not a shared
identity. Same event, two perspectives:

| Event | Operator-side agent memory | AEROS PersistentAgent memory |
| --- | --- | --- |
| User says "pick up the red cup" | "today I had the operator do a cup demo" | — (operator-side only) |
| Bridge receives intent | — | `intent_id=...  goal=pick up the red cup` |
| Bridge gates run | — | full audit chain entry (admission/policy/MODIFY/...) |
| ECM executes | — | `manipulation.grasp success=True` |
| Demo ends | "demo went well, useful for next pitch" | "I (Xiao Bai) grasped red_cup at 14:23" |

Two streams, no contamination. Swap the operator-side agent and the
robot's `identity_hash` does not change. Swap the robot and the
operator's agent does not lose its conversation history with the
operator.

This is intentional. An AEROS robot must remain "the same robot" for
compliance reasons even when the operator's tooling changes; an
operator's agent must remain "the same assistant" even when the
operator works with a different robot. Conflating the two breaks both
properties.

**Implication for product positioning** — AEROS does not require any
specific operator-side agent. Openclaw is the development-time choice
because we built tight integration; deployments can use anything that
speaks StructuredIntent. The product boundary lives at the bridge
surface, not at the operator's laptop.

---

## How a request flows end-to-end

```
openclaw user types "pick up the red cup"
    |
    v
openclaw LLM picks tool: aeros__aeros_request(...)
    |
    v
MCP stdio (bridge/mcp/aeros_mcp_server.py)
    |
    v
HTTP POST /api/intent (StructuredIntent JSON)
    |
    v
AEROSBridge.process(intent)  ← bridge/app/aeros/bridge.py
    |
    +-- Gate 1: AdmissionEngine        capability registered?
    |   └ deny short-circuits with verdict=deny
    |
    +-- Gate 2: PolicyEngine            YAML rule eval
    |   └ deny short-circuits with verdict=deny
    |
    +-- Gate 2.5: PolicyGuard MODIFY    env-scaled clamp on max_force_n
    |   └ records SkillModification on AEROSDecision
    |
    +-- Gate 2.7: HumanOverrideInterface
    |   ├ blocking authority mode → verdict=require_human_review
    |   └ review_only → continues with human_review attached
    |
    +-- Gate 3: ContractChecker         ECM contract compatibility
    |   └ deny short-circuits with verdict=deny
    |
    +-- Gate 4: ExecutorBridge          dispatches each ProposedSkill
    |       to the corresponding ECM, which calls Robot.move_to / grasp / ...
    |
    └→ AEROSDecision returned to MCP, rendered as Markdown for the LLM
```

The ordering is load-bearing: MODIFY runs before HumanOverride so an
operator approving a held intent sees the already-clamped values, not
the planner's pre-clamp claim. ContractChecker runs after MODIFY so
clamped values are checked against ECM declarations. Don't reorder
without re-reading those tradeoffs.

---

## Things that look like architecture but aren't

These are deliberate non-decisions you'll see in the code:

- **No event bus.** The bridge is request/response per intent; the trace
  serves the audit role a bus would otherwise take. Adding a bus would
  add complexity for one-maintainer cost without product return.
- **No DB.** Execution state lives in `app.state.execution_store`
  (in-memory dict). For a solo-maintained product at this stage, durable
  state would be premature.
- **No multi-tenancy.** One bridge process owns one robot identity. SaaS
  multi-tenant deployment is a future-customer concern, not a today
  concern.
- **MuJoCo same-process, not subprocess.** A subprocess split is in the
  future-work list (4b) but not blocking. systemd restart is the
  current crash containment story.

When a customer pushes back on any of these, that's a real signal to
revisit. Until then, simplicity wins.

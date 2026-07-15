# Developing ECMs on AEROS

A guide for engineers writing new robot capabilities (ECMs) on top of
the AEROS runtime. Covers the orchestration model, the
PersistentAgent / Planner distinction (frequently confused), the ECM
class + contract surface, and two design styles for multi-step
behaviours like "fold clothes" or "pour water."

---

## TL;DR

- An **ECM** is one Python class plus a contract JSON file. It
  implements **one capability** (or a small fixed set), e.g.
  `manipulation.pour_water`. It is **not** a complete task.
- The **LLM Planner** (OpenClaw, Claude, GPT-X, a rule engine — any
  StructuredIntent emitter) is what decomposes a user goal into a
  sequence of skill calls. It sits **above** AEROS and is
  interchangeable.
- The **PersistentAgent** is **not** the planner. It is the runtime
  identity certificate of the robot — `identity_hash` plus a 1000-slot
  episodic memory ring buffer. It does not make decisions; it stamps
  them. **You can swap the LLM and `identity_hash` does not change.**
- The **AEROS Bridge** runs six governance gates (admission, policy,
  MODIFY, override, contract, executor) on every proposed skill, then
  dispatches to the ECM, then writes everything to the audit chain.
- ECM development is mostly: **decide if your skill is one atomic
  motion or a multi-step state machine, write the class, declare the
  contract, sign + publish.**

---

## The four orthogonal layers

```
┌──────────────────────────────────────────────────────────────────────────┐
│  Layer                What lives here              Owned by             │
├──────────────────────────────────────────────────────────────────────────┤
│  Planner              Natural language ↔ JSON    LLM provider           │
│                       Goal decomposition         (OpenClaw / Claude /   │
│                                                  GPT-X / yours)         │
├──────────────────────────────────────────────────────────────────────────┤
│  Bridge + Identity    Governance (six gates)     AEROS                  │
│                       PersistentAgent            (in-tree, not a vendor │
│                       Audit chain                concern)               │
├──────────────────────────────────────────────────────────────────────────┤
│  ECMs                 Skill implementations      You (the ECM author).  │
│                       e.g. perception.locate,    Each ECM is a          │
│                       manipulation.grasp,        separate package,      │
│                       manipulation.pour_water    versioned and signed.  │
├──────────────────────────────────────────────────────────────────────────┤
│  Robot ABC            move_to, grasp, release    Robot vendor           │
│                       follow_joint_path,         (AEROS provides the    │
│                       render_rgbd                interface; vendor      │
│                                                  provides the impl)    │
└──────────────────────────────────────────────────────────────────────────┘
```

These four layers are **independent**. Swap an LLM, identity stays.
Upgrade an ECM, identity stays. Swap a robot backend, identity stays.
Add a new capability, identity moves — and that's exactly what
identity should track.

---

## PersistentAgent is **not** the LLM

This is the most common confusion when AEROS is first read, so it gets
its own section.

The instinct from most agent frameworks is: **"agent = LLM."** Replace
the model, replace the agent. AEROS inverts that. Read
`src/aeros/runtime/persistent_agent.py`:

```python
identity_hash = SHA256(
    π_A           # system prompt + tool definitions + bridge gate config
    + M_A^id      # env_policies.yaml + policy.yaml + persona + capability NAMES
)

M_A^ep = ring_buffer(1000)   # episodic memory: what actually happened
```

PersistentAgent **does not**:

- Hold an LLM session
- Decompose tasks
- Call tools
- Talk to the user
- Generate text

PersistentAgent **does**:

- Compute `identity_hash` at bridge boot and freeze it
- Stamp every audited request with that hash
- Append episodic records (decision + outcome + cause_id chain)
- Detect drift if any of its hash inputs mutate unexpectedly

### What flips `identity_hash`?

| Change                                      | Hash flips? |
| ------------------------------------------- | ----------- |
| Swap LLM (OpenClaw → Claude → GPT-X)        | **No**      |
| Upgrade ECM version (grasp v1.0.0 → v1.1.0) | **No**      |
| Backend swap (Franka sim → Go2 → real arm)  | **No**      |
| Add a new capability NAME to the registry   | Yes         |
| Remove a capability                         | Yes         |
| Change persona                              | Yes         |
| Change env_policies.yaml                    | Yes         |
| Change policy.yaml                          | Yes         |
| Change bridge system prompt                 | Yes         |

The model is interchangeable. The capability set + governance
configuration + persona is what defines the robot's identity. This
matches Belief 2 ("identity stays frozen while capabilities evolve")
and Belief 5 ("any planner") in [`docs/ARCHITECTURE.md`](ARCHITECTURE.md).

### Why this is the load-bearing design choice

A medical-domain robot operating for three years through an LLM-vendor
generation change must remain **the same robot** for compliance,
insurance, and operator-trust purposes. If "agent = LLM," every
foundation-model upgrade re-issues the robot's identity from scratch.
That breaks the regulatory model.

AEROS makes the certificate of identity orthogonal to the model
provider. The LLM is a swappable inference engine for the agent's
policy. The agent's policy itself is held in AEROS configuration and
signed manifests.

---

## What an ECM looks like, concretely

The minimum viable ECM is one Python class. The reference template is
`bridge/app/ecm/manipulation_fold_and_pinch/ecm.py` — a 100-line
`DumplingECM` that implements `manipulation.fold_and_pinch`. The
shape:

```python
from aeros.interfaces import Position, Robot

class PourWaterECM:
    """Pour liquid from a held container into a target vessel."""
    capabilities = ["manipulation.pour_water"]

    def __init__(self, robot: Robot | None = None) -> None:
        self._robot = robot

    async def execute(self, *, skill, world_state) -> dict:
        params = skill.parameters or {}
        target_xyz = params["target_xyz"]    # planner-supplied
        tilt_deg   = params.get("tilt_deg", 75)
        duration_s = params.get("duration_s", 2.0)

        # Sensors / state available via world_state and self._robot.
        # Robot ABC: move_to / grasp / release / follow_joint_path / render_rgbd.

        # Step 1: position over the target.
        await self._robot.move_to(Position(*target_xyz))

        # Step 2: tilt the gripper. Real impl uses a quaternion; this
        # is a sketch.
        await self._tilt_until_pour(tilt_deg, duration_s)

        # Step 3: return upright.
        await self._tilt_until_pour(0, 0.5)

        return {
            "success": True,
            "volume_ml_estimated": params.get("volume_ml", 200),
            "duration_actual_s": duration_s,
        }
```

Plus a contract JSON declaring how AEROS should govern this skill,
e.g. `bridge/configs/contracts/manipulation_pour_water.json`:

```json
{
  "capability": "manipulation.pour_water",
  "contract_version": "1.0.0",
  "parameters": {
    "target_xyz": {"type": "array", "len": 3, "required": true},
    "tilt_deg":   {"type": "number", "min": 0, "max": 110, "default": 75},
    "duration_s": {"type": "number", "min": 0.1, "max": 30, "default": 2.0},
    "volume_ml":  {"type": "number", "min": 1, "max": 2000}
  },
  "preconditions": ["robot_holds_container"],
  "postconditions": ["target_volume_increased"],
  "risk_profile": "low",
  "timeout_seconds": 10
}
```

That's the minimum. ECM v2 schema additions —
`fallback`, `fallback_reason`, version-aware
dispatch — follow the AEROS design for when you need to ship a
v2 alongside a v1 fallback.

### ECM lifecycle

1. **Implement** — `bridge/app/ecm/<name>/ecm.py` plus
   `bridge/configs/contracts/<name>.json`. Add to
   `_REGISTERED_CAPABILITIES` and `_build_ecm_registry()` in
   `bridge/app/main.py`.
2. **Test locally** — `pytest tests/ecm/test_<name>.py`. Bridge picks
   it up after `make bridge-down && make bridge-up`.
3. **Package** — `aeros ecm package <ecm_dir>` produces a `.aecm`
   archive (manifest + Python module + contract JSON).
4. **Sign** — `aeros ecm sign <pkg>` produces a detached `.sig` with
   Ed25519. Required for hosted distribution; locally optional but
   recommended.
5. **Publish** — `aeros ecm publish <pkg> --registry <url>` uploads to
   a marketplace registry server (in-tree at
   `src/aeros/marketplace/registry_server.py`).
6. **Install on a customer's bridge** — `aeros ecm fetch
   <cap>@<ver> --registry <url>` then `aeros ecm install <pkg>`. The
   install gate verifies the signature against
   `bridge/configs/trusted_keys/`.

---

## Who orchestrates multi-step actions?

**The LLM Planner does. AEROS does not.** This is the answer to "who
sequences the steps when a user says 'fold the white shirt.'"

End-to-end flow:

```
User: "Please fold the white shirt on the table."
                       │
                       ▼
        ┌────────────────────────────────────┐
        │  LLM Planner (OpenClaw / Claude /  │
        │  GPT-X / your own)                 │
        │                                    │
        │  Reads /api/capabilities to know   │
        │  what skills exist on this robot.  │
        │  Decomposes goal → list of skills. │
        └─────────────────┬──────────────────┘
                          │  StructuredIntent (JSON over HTTP / MCP)
                          ▼
        ┌────────────────────────────────────────────────┐
        │  AEROS Bridge — six governance gates per skill │
        │                                                │
        │  admission  → capabilities all registered?     │
        │  policy     → params within env limits?        │
        │  MODIFY     → clamp parameters if needed       │
        │  override   → require human approval?          │
        │  contract   → preconditions met?               │
        │  executor   → call ECM.execute()               │
        └─────────────────┬──────────────────────────────┘
                          │
                          ▼
                ┌─────────────────────┐
                │  ECM.execute(skill) │
                │  per skill          │
                └──────────┬──────────┘
                           │
                           ▼
                     Robot ABC
                  (move_to, grasp,
                   release, ...)
```

The `StructuredIntent` is a JSON document with a `goal: GoalSpec` and
a `proposed_skills: list[ProposedSkill]`. Each `ProposedSkill` carries
a `skill_id` (the capability name), a `parameters` dict, and optional
`risk_hints` and `ContractAssertion`. Schema is canonical at
`src/aeros/providers/types.py`.

For "fold the shirt," a planner emits something like:

```json
{
  "goal": {"natural_language": "fold the white shirt"},
  "proposed_skills": [
    {"skill_id": "perception.locate_object",
     "parameters": {"target": "white_shirt"}},
    {"skill_id": "manipulation.grasp",
     "parameters": {"target": "left_collar", "force_n": 10}},
    {"skill_id": "manipulation.fold_along_axis",
     "parameters": {"axis": "midline"}},
    {"skill_id": "manipulation.place",
     "parameters": {"target": "folded_pile_xyz"}}
  ]
}
```

AEROS gates each, dispatches to the matching ECM, audits everything,
returns the verdict + execution result.

---

## Two design styles for "fold clothes / pour water" / multi-step skills

When you sit down to write the ECM, you face a granularity decision.

### Style A — small ECMs, planner sequences at runtime

You ship **atomic motion ECMs**: `grasp_corner`, `fold_along_axis`,
`smooth_surface`. The LLM planner composes them per situation.

```
LLM emits:  [locate, grasp_corner_a, fold_along_axis(midline),
             smooth, grasp_corner_b, fold_along_axis(crosswise),
             place]
```

- **Best for**: tasks with high variability — different shirts, towels,
  rags, blankets each fold differently.
- **Pros**: ECMs stay simple, well-tested, individually reviewable;
  LLM improvements directly help; small ECMs are easy to certify.
- **Cons**: LLM tokens add up; one wrong step compromises the
  sequence; debug story is harder.

### Style B — large ECMs, behaviour internal

You ship a **task ECM**: `manipulation.fold_tshirt`. Inside it, you
run a state machine, a learned policy, or a planning algorithm. The
LLM calls it once.

```
LLM emits:  [locate(shirt), fold_tshirt(shirt_pose, target_pile)]
```

- **Best for**: repetitive tasks with bounded variation — the same
  factory line folds 10,000 T-shirts the same way.
- **Pros**: behaviour deterministic; you can certify the ECM as a unit
  for safety; your specialised IP (the learned policy or the
  trajectory generator) lives inside, signed and gated.
- **Cons**: doesn't generalise; small variation breaks the ECM; can't
  be tweaked without re-shipping.

### Practical guidance

- **"Pour water"** is mostly Style B — single ECM with an internal
  observe-tilt-stop state machine. Variability is low (any container,
  any vessel, the action is the same). The ECM owns the algorithm.
- **"Stack three cups"** is mostly Style A — `[locate × 3,
  grasp_one, place_into_other] × 3`. The LLM sequences cleanly, each
  step is a primitive.
- **"Fold a shirt"** sits in between. Pragmatic recipe: ship two
  primitive ECMs first (`grasp_corner`, `fold_along_axis`), let the
  LLM compose. If you find yourself folding the same shirt the same
  way 1000 times, freeze the trajectory into a Style-B
  `fold_tshirt_v1` ECM and sell it on the marketplace.

You can also mix styles. AEROS does not force you into one
orchestration model — every ECM is just a `capabilities` declaration
plus an `execute()` method, regardless of how much logic lives inside.

---

## Who builds what

| Component                          | AEROS provides | You provide |
| ---------------------------------- | -------------- | ----------- |
| Natural-language → goal decomposition |              | LLM Planner (external — OpenClaw / Claude / GPT-X / yours) |
| StructuredIntent schema            | ✓              |             |
| Six governance gates (admission / policy / MODIFY / override / contract / executor) | ✓ |             |
| Persona + env_policies + policy YAML config files | ✓ template; ✓ schema |  ✓ values for your deployment |
| Audit chain + cause_id graph       | ✓              |             |
| Identity certificate (`identity_hash`) | ✓          |             |
| Episodic memory ring buffer        | ✓              |             |
| Robot ABC (`move_to`, `grasp`, ...) | ✓ interface   | ✓ implementation, if not using a bundled backend |
| Sim backends (Franka, Go2 in MuJoCo) | ✓             |             |
| Real-hardware adapters (Franka FCI skeleton) | ✓ skeleton | ✓ deployment, FCI license |
| ECM packaging + signing CLI        | ✓              |             |
| ECM marketplace (publish / fetch)  | ✓ in-tree      |             |
| **Individual capability behaviour (the ECM logic)** |  | **You** |
| Visual perception / force-feedback control / learned policies inside an ECM |  | **You** |
| Training data, models, datasets    |                | **You** |
| Domain knowledge (medical / industrial / household specifics) |  | **You** |

---

## What's possible today (honest)

✅ Pick-and-place a real workshop scene end-to-end (sim).
✅ Real RGB-D detection via YOLOX-tiny ONNX (perception ECM v2,
   shipped in v0.7.0).
✅ RRT-Connect path planning around obstacles (manipulation ECM v2).
✅ A* costmap navigation around obstacles (navigation ECM v2).
✅ Full evolution pipeline (shadow → canary → rollback monitor)
   for any ECM upgrade. Three real upgrades have shipped through it.
✅ Ed25519 signing + signed-only install gate.
✅ Marketplace registry (publish / fetch / immutable versions).
✅ MCP integration for OpenClaw + any MCP-speaking client.

⚠️ Real-Franka path: `RealFrankaRobot` adapter is in-tree, not yet
   exercised on physical hardware. Customer brings the FCI license;
   bring-up estimated 5–7 days.
⚠️ Real-Unitree Go2: same shape — adapter scaffolding, no live
   testing yet.
⚠️ Cloth manipulation, deformable objects, fluid dynamics: AEROS does
   not provide algorithms. Bring your own (your IP).

---

## Writing your first ECM — quick checklist

1. **Pick the capability name**. Lowercase
   `domain.verb_or_object`, e.g. `manipulation.pour_water`,
   `perception.detect_obstacles`, `navigation.follow_person`.
2. **Decide the granularity**. Style A (atomic) or Style B (task).
   When in doubt, start Style A — you can collapse atomic ECMs into a
   task ECM later, but splitting a task ECM is harder.
3. **Sketch the contract** — required parameters, preconditions,
   postconditions, risk profile, timeout.
4. **Write `ecm.py`** — class with `capabilities = [...]`,
   `__init__(robot=None)`, `async def execute(*, skill, world_state)`.
5. **Add to the bridge registry** — `bridge/app/main.py:_REGISTERED_CAPABILITIES`
   and `_build_ecm_registry()`. Restart the bridge.
6. **Write tests** — at minimum, mock `Robot=None` path that returns a
   canned success dict (governance-only test). Add an integration test
   against `SimulatedFrankaRobot` if behaviour matters.
7. **Run `make test-fast`** — confirm the fast test suite still passes
   end-to-end.
8. **Package + sign + publish** when ready for distribution.

The reference templates to clone:

- Single-version simple ECM: `bridge/app/ecm/manipulation_fold_and_pinch/`
- v1/v2 dispatcher with governed fallback (the modern shipping
  pattern): `bridge/app/ecm/locate_object.py`,
  `bridge/app/ecm/grasp_and_place.py`, `bridge/app/ecm/navigate.py`

---

## Further reading

- [`docs/ARCHITECTURE.md`](ARCHITECTURE.md) — the seven Beliefs that
  pin down why AEROS is shaped this way.
- [`docs/HARDWARE.md`](HARDWARE.md) — sim → real arm bring-up path.
- [`CHANGELOG.md`](../CHANGELOG.md) — the most recent capability batch.
- `src/aeros/runtime/persistent_agent.py` — the actual code that
  implements the identity certificate.
- `src/aeros/providers/types.py` — the canonical `StructuredIntent` /
  `ProposedSkill` schema.

---

*If something in this guide is wrong or out of date, file an
issue with the offending paragraph quoted; this is the single place
new ECM authors are expected to land first, so it has to stay
accurate.*

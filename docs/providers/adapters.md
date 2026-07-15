# Built-in Adapters

AEROS ships with three built-in `PlannerProvider` implementations. Each translates a different planner format into `StructuredIntent`.

## OpenClaw Adapter

**Class**: `aeros.providers.adapters.OpenClawAdapter`
**provider_id**: `"openclaw"`

Translates OpenClaw robot planner plan dicts into `StructuredIntent`.

### Input Format

```python
plan = {
    "task": "pick up the cup",
    "tool_calls": [
        {
            "name": "pick",          # → skill_id
            "ecm": "pick_place_v1",  # → ecm_id
            "args": {"target": "cup"},  # → parameters (primitives only)
        }
    ],
    "metadata": {"risk": "low"},     # → risk_hints on each skill
}
```

### Usage

```python
from aeros.providers.adapters import OpenClawAdapter

adapter = OpenClawAdapter()
intent = adapter.from_openclaw_plan(plan)

# Convert a governance decision back to OpenClaw format
result = adapter.to_openclaw_result(decision)

# Wait for a decision (async)
decision = await adapter.wait_for_decision(timeout=30.0)
```

### Rules

- `task` must be non-empty.
- `tool_calls` must have at least one entry.
- Each tool_call must have a non-empty `name` and `ecm`.
- Only `str`, `int`, `float`, and `bool` values from `args` are copied into `parameters`.

---

## Claude LLM Adapter

**Class**: `aeros.providers.adapters.ClaudeLLMAdapter`
**provider_id**: `"claude-llm"`

Translates Claude `tool_use` content blocks into `StructuredIntent`. Designed for use with the Anthropic Messages API.

### Input Format

```python
tool_use_block = {
    "type": "tool_use",
    "id": "toolu_abc123",
    "name": "submit_robot_intent",
    "input": {
        "goal": "pick up the cup",
        "skills": [
            {
                "skill_id": "pick",
                "ecm_id": "pick_place_v1",
                "parameters": {"target": "cup"},
            }
        ],
    },
}
```

### Usage

```python
from aeros.providers.adapters import ClaudeLLMAdapter

adapter = ClaudeLLMAdapter()

# Get the tool definition to pass to Claude
tool_def = ClaudeLLMAdapter.get_aeros_tool_definition()

# When Claude responds with a tool_use block:
intent = adapter.from_claude_tool_use(tool_use_block, session_id="sess-001")

# Wait for governance decision
decision = await adapter.wait_for_decision(timeout=30.0)
```

### Anthropic Tool Definition

`ClaudeLLMAdapter.get_aeros_tool_definition()` returns a ready-to-use Anthropic tool definition dict. Pass it to the `tools` parameter of `anthropic.Anthropic().messages.create()`.

### Rules

- Block `type` must be `"tool_use"`.
- Block `name` must be `"submit_robot_intent"`.
- `input.goal` must be non-empty.
- `input.skills` must have at least one entry, each with `skill_id` and `ecm_id`.

---

## Rule Engine Adapter

**Class**: `aeros.providers.adapters.RuleEngineAdapter`
**provider_id**: `"rule-engine"`

A deterministic, LLM-free planner. Evaluates a list of `Rule` objects against the current world state and returns the first matching rule's intent.

### Rule Format

```python
from aeros.providers.adapters import Rule

rule = Rule(
    name="pick_cup_rule",
    condition={"object": "cup", "action": "pick"},  # key-value equality
    skill_sequence=("pick", "move_to_shelf"),
    ecm_id="pick_place_v1",
    parameters={"force": 5},
)
```

### Usage

```python
from aeros.providers.adapters import RuleEngineAdapter, Rule

adapter = RuleEngineAdapter(rules=[rule1, rule2])

world_state = {"object": "cup", "action": "pick", "zone": "kitchen"}
intent = adapter.evaluate_rules(world_state)  # returns StructuredIntent or None

if intent is not None:
    # submit to AEROS
    pass
```

### Matching Semantics

- Matching is **key-value equality only** — no regex, no eval, no scripts.
- A rule matches when **all** condition keys are present in the world state with equal values.
- An empty condition matches any world state (vacuously true).
- Rules are evaluated **in insertion order**; the first match wins.

### Adding Rules at Runtime

```python
adapter.add_rule(Rule(name="new_rule", condition={"x": 1}, skill_sequence=("jump",), ecm_id="motion_v1"))
```

---

## Writing a Custom Adapter

Implement `PlannerProvider` from `aeros.providers.sdk`:

```python
from __future__ import annotations

import asyncio
from aeros.providers.sdk import PlannerProvider
from aeros.providers.types import AEROSDecision, ProviderConfig, StructuredIntent, TraceReport


class MyAdapter(PlannerProvider):
    def __init__(self) -> None:
        self._decisions: asyncio.Queue[AEROSDecision] = asyncio.Queue()
        self._traces: asyncio.Queue[TraceReport] = asyncio.Queue()

    @property
    def provider_id(self) -> str:
        return "my-adapter"

    @property
    def provider_version(self) -> str:
        return "1.0.0"

    async def initialize(self, config: ProviderConfig) -> None:
        # Set up connections using config
        pass

    def translate(self, native_output: dict) -> StructuredIntent:
        # Your translation logic here
        ...

    async def receive_decision(self, decision: AEROSDecision) -> None:
        await self._decisions.put(decision)

    async def receive_trace(self, trace: TraceReport) -> None:
        await self._traces.put(trace)

    async def shutdown(self) -> None:
        pass
```

Then register it:

```python
from aeros.providers import ProviderRegistry

registry = ProviderRegistry()
registry.register(MyAdapter())
```

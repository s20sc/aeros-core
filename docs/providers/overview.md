# Provider SDK Overview

The AEROS Provider SDK defines the standard interface through which external planner systems submit structured action intents and receive governance decisions.

## What is a PlannerProvider?

A `PlannerProvider` is an adapter that bridges an external planner (LLM, robot planner, rule engine, etc.) with the AEROS governance layer. It:

1. Translates the planner's native output format into a `StructuredIntent`.
2. Receives `AEROSDecision` objects from AEROS governance after review.
3. Receives `TraceReport` objects after skill execution completes.

All providers implement the `PlannerProvider` ABC defined in `aeros.providers.sdk`.

## Architecture

```
External Planner
      │
      │  native output (plan dict / tool_use block / world state)
      ▼
┌─────────────────────┐
│   PlannerProvider   │  (adapter layer)
│   (adapter)         │
└─────────┬───────────┘
          │  StructuredIntent
          ▼
┌─────────────────────┐
│  AEROS Governance   │  (policy engine + audit)
│  Engine             │
└─────────┬───────────┘
          │  AEROSDecision / TraceReport
          ▼
┌─────────────────────┐
│  FeedbackDispatcher │  (routes by intent_id → planner_id)
└─────────┬───────────┘
          │
          ▼
   PlannerProvider.receive_decision()
   PlannerProvider.receive_trace()
```

## Core Types

| Type | Description |
|------|-------------|
| `StructuredIntent` | Full intent with goal, skills, and context |
| `AEROSDecision` | Governance verdict (allow/deny/partial) |
| `TraceReport` | Post-execution trace with step outcomes |
| `ProviderConfig` | Connection config per provider |

See [schema-reference.md](schema-reference.md) for field-level documentation.

## Lifecycle

```
1. adapter.initialize(config)          # connect, set up state
2. intent = adapter.from_xxx(input)    # translate native format
3. dispatcher.register_intent(intent)  # track for routing
4. [AEROS reviews intent]
5. adapter.receive_decision(decision)  # governance verdict arrives
6. adapter.receive_trace(trace)        # execution trace arrives
7. adapter.shutdown()                  # release resources
```

## ProviderRegistry

The `ProviderRegistry` manages the lifecycle of all registered providers:

```python
from aeros.providers import ProviderRegistry, ProviderConfig

registry = ProviderRegistry()
registry.register(my_adapter)
await registry.initialize_all({"my-provider": ProviderConfig(provider_id="my-provider")})
# ... run workload ...
await registry.shutdown_all()
```

## AdapterRegistry (built-in)

`AdapterRegistry` is a `ProviderRegistry` pre-populated with all three built-in adapters:

```python
from aeros.providers.adapters import create_default_registry

registry = create_default_registry()
print(registry.list_all())
# ['claude-llm', 'openclaw', 'rule-engine']
```

## See Also

- [End-to-End Example](end-to-end-example.md) -- complete walkthrough of a planner-to-AEROS interaction
- [Decision Semantics](decision-semantics.md) -- what each verdict means and how providers should respond
- [Versioning and Compatibility](versioning-and-compatibility.md) -- schema evolution, breaking changes, migration
- [Schema Reference](schema-reference.md) -- field-level documentation for all data types
- [Built-in Adapters](adapters.md) -- OpenClaw, Claude, Rule Engine adapter documentation

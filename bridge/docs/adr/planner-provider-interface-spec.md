# PlannerProvider Interface Specification

**Version**: 1.0  
**Status**: Normative  
**Scope**: Static dispatch. Future extension points noted where applicable.

---

## Overview

`PlannerProvider` is the abstract Python interface that every external planner adapter must implement. It is the only integration contract AEROS enforces on planners. Implementing this interface is sufficient to make any planning backend (LLM, symbolic planner, behavior tree engine, etc.) compatible with the AEROS bridge.

The interface lives in `bridge/schemas/planner_provider_interface.py`.

---

## Contract

```python
class PlannerProvider(ABC):
    async def parse_command(self, natural_language_command: str) -> StructuredIntent: ...

    @property
    def planner_id(self) -> str: ...
```

### `parse_command(natural_language_command: str) -> StructuredIntent`

**Purpose**: Translate a natural language command (or any planner-native instruction) into a validated `StructuredIntent`.

**Async requirement**: Must be `async`. AEROS's bridge API is async throughout. Synchronous planner backends must be wrapped with `asyncio.to_thread` or an equivalent executor.

**Input**: A string. In practice this may be:
- A user-issued voice or text command.
- An orchestrator-generated instruction.
- An LLM-produced action description.

**Output**: A fully populated `StructuredIntent` that passes Pydantic validation. The returned object must never be mutated after creation — treat it as immutable from the call site.

**Error handling**:
- Raise `ValueError` for inputs that are malformed, ambiguous beyond resolution, or cannot be mapped to any known capability.
- Raise `RuntimeError` for transient backend failures (network timeout, LLM API unavailable).
- Never return `None`. Never swallow exceptions silently.
- Do not catch `pydantic.ValidationError` — let it propagate so the bridge can log schema violations distinctly from planner logic errors.

**Idempotency**: The same input may produce different `StructuredIntent` outputs if the planner is non-deterministic (e.g., LLM-based). This is acceptable. AEROS does not require idempotency from planners.

---

### `planner_id: str` (property)

**Purpose**: Unique identifier for this planner implementation, used in `ExecutionTraceEvent` metadata for audit logging.

**Requirements**:
- Must be stable across process restarts.
- Must be unique across all registered planners in a deployment.
- Recommended format: `<system>-v<major>` (e.g., `openclaw-v1`, `claude-planner-v2`, `symbolic-bt-v1`).
- Must not contain whitespace or special characters other than `-` and `_`.

---

## Implementation Rules

1. **No direct execution calls.** A `PlannerProvider` implementation must never call robot execution APIs directly. It may call planning APIs, LLM APIs, or any reasoning backend — but the resulting `StructuredIntent` must flow through AEROS before any physical action occurs.

2. **Populate `planner_id` in the returned StructuredIntent.** Set `structured_intent.planner_id = self.planner_id` before returning. This ensures the audit trace correctly attributes the intent source.

3. **Populate `risk_hint` when information is available.** If the planner has any knowledge of the operating environment, object fragility, or human presence, populate `RiskHint` accordingly. Do not leave all fields at defaults if better information exists — AEROS's policy engine uses these hints.

4. **Keep `plan` steps atomic and named.** Each entry in `plan` should be a short, named sub-task (e.g., `"locate_object"`, `"grasp_and_place"`), not a natural language sentence. These names are matched against registered ECM contracts.

5. **Use `context` for policy-relevant metadata.** If the planner has information that may affect policy evaluation (e.g., `{"zone": "restricted", "operator_clearance": "level2"}`), include it in `context`. Keys must be strings; values must be strings (serialize non-string values before populating).

---

## Minimal Implementation Example

```python
class EchoPlanner(PlannerProvider):
    """Minimal stub planner for testing."""

    @property
    def planner_id(self) -> str:
        return "echo-planner-v1"

    async def parse_command(self, natural_language_command: str) -> StructuredIntent:
        # Stub: always returns a fixed low-risk intent
        return StructuredIntent(
            goal=natural_language_command,
            plan=["locate_object", "grasp_and_place"],
            requested_capability=["locate_object", "grasp_and_place"],
            planner_id=self.planner_id,
        )
```

---

## Future Extension Points

The following capabilities are **not** part of the current contract but are reserved for future extension:

| Extension | Description |
|---|---|
| `stream_command(...)` | Async generator variant for streaming multi-step intent sequences |
| `negotiate(decision: AEROSDecision) -> StructuredIntent` | Multi-turn refinement: planner receives a `deny` decision and proposes a revised intent |
| `observe(state: RobotStateSnapshot) -> None` | Planner receives robot state observations for adaptive planning |

Future implementors must extend `PlannerProvider` in a backward-compatible way. Current implementations need not implement these methods.

---

## Testing Guidance

- Test each `PlannerProvider` implementation independently of AEROS using `pytest-asyncio`.
- Verify that `parse_command` returns a valid `StructuredIntent` by calling `StructuredIntent.model_validate(result.model_dump())`.
- Verify error propagation: confirm that invalid inputs raise `ValueError`, not return a default intent.
- Use `unittest.mock.AsyncMock` to mock LLM/backend calls in unit tests.

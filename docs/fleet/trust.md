# Trust

`src/aeros/fleet/trust.py`

Trust determines what one robot is allowed to ask another robot to do and under
what conditions.  The fleet layer uses a dual-approval model: both the
requesting robot's outbound policy and the executing robot's inbound policy
must agree before a delegation is granted.

## Trust levels

`TrustLevel` is an ordered enum.  Higher values convey broader authority.

| Level | Value | Scope |
|-------|-------|-------|
| `CAPABILITY` | 0 | Single capability, single invocation |
| `TASK` | 1 | Multiple capabilities, single task |
| `SESSION` | 2 | Multiple capabilities, session duration |
| `PERSISTENT` | 3 | Long-term, requires explicit establishment |

## TrustPolicyComposer

`TrustPolicyComposer` evaluates two async policy functions — one for the
requester and one for the executor — and combines them into a single
`ComposedPolicyDecision`.

### Policy function signature

```python
async def my_policy(capability: str) -> str:
    # Return one of: "allow", "deny", "require_review"
    ...
```

### evaluate()

```python
decision: ComposedPolicyDecision = await composer.evaluate(
    capability="grasp",
    requester_policy_fn=my_requester_policy,   # optional; defaults to "allow"
    executor_policy_fn=my_executor_policy,     # optional; defaults to "allow"
)
```

**Decision logic:**

- Either side returning `"deny"` produces `allowed=False` immediately.
- Both sides returning `"allow"` or `"require_review"` produce `allowed=True`
  with corresponding `requires_requester_approval` / `requires_executor_approval` flags.

### ComposedPolicyDecision fields

| Field | Type | Description |
|-------|------|-------------|
| `allowed` | `bool` | Whether the delegation may proceed |
| `requires_requester_approval` | `bool` | Requester side needs H_i approval |
| `requires_executor_approval` | `bool` | Executor side needs H_i approval |
| `deny_reason` | `str or None` | Human-readable rejection reason |

## TrustStore

`TrustStore` persists `TrustRelation` records in memory with async lock
protection.  It is used by `DelegationManager` to record relations created on
successful grants.

### Methods

| Method | Description |
|--------|-------------|
| `add(relation)` | Upsert a `TrustRelation` by `relation_id`. |
| `get(relation_id)` | Return relation or `None`. |
| `revoke(relation_id)` | Mark relation `is_revoked=True` (immutable update). |
| `find_active(requester_id, executor_id)` | Non-revoked, non-expired relations between two robots. |
| `purge_expired()` | Remove expired relations; return count removed. |
| `list_all()` | Return all relations regardless of state. |

### TrustRelation fields

| Field | Type | Description |
|-------|------|-------------|
| `relation_id` | `str` | Unique identifier (UUID) |
| `requester_id` | `str` | Robot that requested the relation |
| `executor_id` | `str` | Robot that executes under this relation |
| `level` | `TrustLevel` | Authority scope |
| `allowed_capabilities` | `frozenset[str]` | Capabilities covered |
| `established_at` | `float` | Unix timestamp of creation |
| `expires_at` | `float or None` | Expiry timestamp; `None` means no expiry |
| `is_revoked` | `bool` | Whether the relation has been revoked |

### Example

```python
store = TrustStore()
relation = TrustRelation(
    relation_id="rel-1",
    requester_id="robot-a",
    executor_id="robot-b",
    level=TrustLevel.TASK,
    allowed_capabilities=frozenset({"grasp"}),
    established_at=time.time(),
    expires_at=time.time() + 3600,
)
await store.add(relation)
active = await store.find_active("robot-a", "robot-b")
```

## Legacy synchronous components

`TrustPolicyComposerSync`, `InMemoryTrustStore`, and `TrustStoreFacade` are
retained for backward compatibility with synchronous callsites.  New code
should use `TrustPolicyComposer` and `TrustStore` (async API).

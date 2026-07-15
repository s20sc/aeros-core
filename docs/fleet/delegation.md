# Delegation

`src/aeros/fleet/delegation.py`

Delegation lets one robot (the requester) ask another (the executor) to run a
capability on its behalf.  `DelegationManager` handles the complete lifecycle:
policy evaluation, grant or denial, TTL enforcement, and revocation.

## Protocol flow

```mermaid
sequenceDiagram
    participant Req as Requester
    participant Mgr as DelegationManager (requester side)
    participant T as Transport
    participant ExecMgr as DelegationManager (executor side)

    Req->>Mgr: request_capability(executor_id, capability, ttl)
    Mgr->>Mgr: evaluate dual policy (requester + executor)
    alt policy denied
        Mgr-->>Req: DelegationDenial
    else policy allowed
        Mgr->>T: send_delegation_request(executor_id, request)
        T->>ExecMgr: handle_incoming_request(request)
        ExecMgr->>ExecMgr: evaluate executor policy
        alt executor denies
            ExecMgr-->>T: DelegationDenial
            T-->>Mgr: DelegationDenial
            Mgr-->>Req: DelegationDenial
        else executor allows
            ExecMgr->>ExecMgr: create ActiveDelegation + TrustRelation
            ExecMgr-->>T: DelegationGrant
            T-->>Mgr: DelegationGrant
            Mgr->>Mgr: track ActiveDelegation
            Mgr-->>Req: DelegationGrant
        end
    end
```

## DelegationManager

### Constructor

```python
manager = DelegationManager(
    robot_id="robot-a",
    transport=transport,
    trust_composer=TrustPolicyComposer(),
    trust_store=TrustStore(),
    audit_logger=None,   # optional; called with (event, **kwargs)
)
```

### Outbound: requesting a capability

#### request_capability()

```python
result = await manager.request_capability(
    executor_id="robot-b",
    capability="grasp",
    trust_level=TrustLevel.CAPABILITY,
    context={"task": "pick-and-place"},
    ttl_seconds=300.0,
    requester_policy_fn=None,   # async (cap: str) -> "allow"|"deny"|"require_review"
    executor_policy_fn=None,
)
# result is DelegationGrant or DelegationDenial
```

#### delegate() context manager

```python
async with manager.delegate(
    executor_id="robot-b",
    capability="grasp",
    ttl_seconds=60.0,
) as handle:
    result = await handle.invoke({"target": "object-7"})
# delegation is automatically revoked on context exit
```

### Inbound: handling a peer's request

#### handle_incoming_request()

Called by the transport when a peer sends a delegation request to this robot.

```python
grant_or_denial = await manager.handle_incoming_request(
    request=incoming_request,
    executor_policy_fn=my_policy,   # optional
)
```

### Lifecycle methods

| Method | Description |
|--------|-------------|
| `revoke(delegation_id)` | Revoke an active delegation (marks REVOKING). |
| `active_delegations()` | Snapshot of all tracked delegations. |
| `check_expired()` | Mark expired delegations and return their IDs. |

## DelegationHandle

`DelegationHandle` is the requester-side token returned by a successful grant.

| Property / Method | Description |
|-------------------|-------------|
| `delegation_id` | Unique ID for this grant. |
| `executor_id` | Robot ID of the executor. |
| `capability` | The delegated capability name. |
| `is_expired` | True if TTL has passed. |
| `invoke(args)` | Execute the capability; raises `DelegationExpiredError` if expired. |
| `revoke()` | Explicitly cancel the delegation. |

## DelegationStatus lifecycle

```
PENDING_APPROVAL -> ACTIVE -> REVOKING -> completed (removed)
                           -> EXPIRED
                -> DENIED
```

## Audit events

When `audit_logger` is provided (any callable `(event, **kwargs) -> None`),
`DelegationManager` emits the following event names:

| Event | When |
|-------|------|
| `request_denied` | Local policy denied before sending to peer |
| `grant` | Peer granted the delegation |
| `denied_by_peer` | Peer returned DelegationDenial |
| `incoming_denied` | This robot denied an incoming request |
| `incoming_granted` | This robot granted an incoming request |
| `revoked` | A delegation was revoked |
| `expired` | One or more delegations expired via check_expired() |

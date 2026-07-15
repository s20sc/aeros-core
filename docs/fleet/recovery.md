# Fleet Recovery

`src/aeros/fleet/recovery.py`

Fleet recovery handles failures that a single robot cannot resolve by itself.
It escalates monotonically through four levels, never skipping a level.
L1 and L2 are handled by the single-robot `RecoveryOrchestrator`.
L3 and L4 are handled by the fleet layer components described here.

## Recovery levels

| Level | Enum value | Handled by |
|-------|-----------|------------|
| LOCAL | 0 | Single-robot RecoveryOrchestrator |
| PEER | 1 | `PeerTakeoverCoordinator` |
| FLEET | 2 | `FleetReassignmentPlanner` |
| HUMAN | 3 | `FleetSupervisor` (H_F) |

Skipping a level raises `MonotoneViolationError`.

## Escalation flow

```mermaid
flowchart TD
    start([L2 exhausted]) --> l3[L3: find peer with capability]
    l3 --> found{peer found?}
    found -- yes --> takeover[initiate_takeover]
    takeover --> ok{success?}
    ok -- yes --> done([success, level=PEER])
    ok -- no --> exclude[exclude peer, try next]
    exclude --> found
    found -- no --> fleet[L3 exhausted]
    fleet --> escalate1[escalate PEER -> FLEET]
    escalate1 --> escalate2[escalate FLEET -> HUMAN]
    escalate2 --> notify[notify FleetSupervisor H_F]
    notify --> hf{approved?}
    hf -- yes --> done2([success, level=HUMAN])
    hf -- no --> fail([failure])
```

## FleetRecoveryOrchestrator

Entry point for L3/L4 recovery.  Accepts a failed robot ID and the capability
that needs to be taken over.

### Constructor

```python
orchestrator = FleetRecoveryOrchestrator(
    peer_coordinator=peer_coordinator,
    reassignment_planner=reassignment_planner,
    supervisor=fleet_supervisor,    # optional; required for L4
    config=FleetRecoveryConfig(),
    audit_logger=None,
)
```

### handle_l2_exhausted()

```python
result: FleetRecoveryResult = await orchestrator.handle_l2_exhausted(
    failed_robot_id="robot-1",
    capability="weld",
    task_context={"priority": "high"},   # optional metadata
)
print(result.success, result.level_reached, result.actions)
```

### FleetRecoveryConfig

| Field | Default | Description |
|-------|---------|-------------|
| `l3_timeout_seconds` | 30.0 | Timeout per L3 attempt |
| `l3_max_peer_attempts` | 3 | Maximum peer attempts before escalating |
| `l4_notification_timeout_seconds` | 300.0 | H_F decision deadline |
| `total_budget_seconds` | 600.0 | Maximum total recovery time |

### FleetRecoveryResult

| Field | Type | Description |
|-------|------|-------------|
| `success` | `bool` | Whether recovery succeeded |
| `level_reached` | `FleetRecoveryLevel` | Highest level used |
| `actions` | `tuple[str, ...]` | Human-readable action log |
| `duration` | `float` | Wall-clock seconds consumed |
| `error` | `str or None` | Error message if failed |

## PeerTakeoverCoordinator

Finds healthy peers and coordinates capability handoff at L3.

```python
coordinator = PeerTakeoverCoordinator(registry=registry, transport=transport)

# Find a candidate peer
peer = await coordinator.find_peer("weld", exclude_ids={"robot-failed"})

# Ask the peer to take over
result = await coordinator.initiate_takeover(peer.robot_id, PeerTakeoverRequest(
    failed_robot_id="robot-failed",
    capability="weld",
    task_context={},
))
```

The peer node must expose `handle_peer_takeover(request) -> TakeoverResult`.

## FleetReassignmentPlanner

Builds a `ReassignmentPlan` when an entire robot fails and its tasks need to
be redistributed across the fleet.

```python
planner = FleetReassignmentPlanner(registry=registry)
plan = await planner.plan_reassignment(
    failed_robot_id="robot-1",
    pending_tasks=[
        {"task_id": "t1", "capability": "grasp"},
        {"task_id": "t2", "capability": "unknown-cap"},
    ],
)
# plan.assignments: tasks assigned to peers
# plan.requires_approval: tasks with no capable peer
```

Tasks that cannot be reassigned are placed in `requires_approval` and should
be routed to H_F for manual resolution.

# Supervision

`src/aeros/fleet/supervision.py` and `src/aeros/fleet/dashboard.py`

Fleet supervision manages the human-in-the-loop (H_F) approval workflow and
provides a read-only dashboard data layer for operators.

## ApprovalQueue

`ApprovalQueue` is a priority queue for `FleetApprovalRequest` objects.  Each
submitted request resolves a `Future` when a human operator calls `decide()`.
Requests with a non-zero `deadline` are auto-denied when the deadline passes.

### Methods

| Method | Description |
|--------|-------------|
| `submit(request)` | Enqueue a request; return a `Future[FleetApprovalResponse]`. |
| `decide(request_id, approved, human_id, reason)` | Resolve the future with the human's decision. |
| `pending_requests()` | Return all undecided requests sorted by priority (CRITICAL first). |
| `pending_count` | Property: number of requests awaiting a decision. |

### Priority ordering

Requests are served in `CRITICAL > HIGH > NORMAL > LOW` order in
`pending_requests()`.  Auto-deny fires based on the `deadline` timestamp.

### Example

```python
queue = ApprovalQueue()
request = FleetApprovalRequest(
    request_id="req-1",
    request_type=FleetApprovalType.RECOVERY,
    priority=AlertPriority.CRITICAL,
    requesting_robot_id="robot-1",
    description="Robot failed, peer takeover needed",
    deadline=time.time() + 300,
)
future = await queue.submit(request)
# elsewhere: operator decides
await queue.decide("req-1", approved=True, human_id="op-alice", reason="cleared")
response = await future
```

## FleetSupervisor

`FleetSupervisor` is the H_F (fleet-level human supervisor).  It wraps
`ApprovalQueue` and adds alert collection.

### Constructor

```python
supervisor = FleetSupervisor(
    approval_queue=ApprovalQueue(),   # optional; creates a new one if omitted
    audit_logger=None,
)
```

### Approval workflow

```python
# Submit and await decision (blocks until decided or deadline passes)
response = await supervisor.submit_approval(request)

# Approve or deny from the operator side
await supervisor.approve("req-1", human_id="op-alice", reason="OK")
await supervisor.deny("req-1", human_id="op-alice", reason="invalid")
```

### Alerts

```python
supervisor.add_alert(FleetAlert(
    alert_id="alert-1",
    robot_id="robot-3",
    priority=AlertPriority.HIGH,
    message="Gripper sensor failure detected",
    timestamp=str(time.time()),
))
alerts = supervisor.get_alerts()
```

## FleetDashboard

`FleetDashboard` provides plain-dict status data for dashboard consumers (CLI,
web UI, monitoring systems).  It does not start an HTTP server.

### Constructor

```python
dashboard = FleetDashboard(registry=registry, supervisor=supervisor)
```

### Async methods

| Method | Returns | Description |
|--------|---------|-------------|
| `get_snapshot()` | `dict` | Fleet snapshot with robot list and status counts |
| `get_alerts()` | `list[dict]` | All fleet alerts, newest last |
| `get_pending_approvals()` | `list[dict]` | Undecided approvals, sorted by priority |
| `approve(request_id, human_id)` | `dict or None` | Approve and return response dict |
| `deny(request_id, human_id)` | `dict or None` | Deny and return response dict |

### Synchronous helpers

| Method | Returns | Description |
|--------|---------|-------------|
| `fleet_status()` | `dict` | High-level counts (total, by_status) |
| `health()` | `dict` | Readiness check (healthy, online_robots) |
| `all_robots()` | `list[dict]` | All registered robots as dicts |
| `robot_detail(robot_id)` | `dict or None` | Single robot detail |

### Snapshot dict structure

```json
{
  "timestamp": "1712000000.0",
  "total_robots": 4,
  "by_status": {"online": 3, "unreachable": 1},
  "robots": [
    {
      "robot_id": "robot-1",
      "address": "192.168.1.10",
      "port": 9090,
      "capabilities": ["grasp", "move"],
      "status": "online",
      "last_heartbeat": 1712000000.0,
      "metadata": {}
    }
  ]
}
```

## EscalationRouter

`EscalationRouter` routes a `FleetApprovalRequest` to H_F (`FleetSupervisor`).
All fleet-level requests go to H_F in the current implementation.

```python
router = EscalationRouter()
response = await router.route(request, fleet_supervisor=supervisor)
```

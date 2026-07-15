# Fleet Registry

`src/aeros/fleet/registry.py`

The registry is the source of truth for all robots in the fleet.  It tracks
each robot's operational status, capability set, and last heartbeat timestamp.
A background process can call `check_heartbeats()` to detect stale robots.

## FleetRegistry

`FleetRegistry` implements `IFleetRegistry` using an in-memory dict guarded by
an `asyncio.Lock`.  All mutations return or store new frozen `RobotRecord`
instances — no field is mutated in place.

### Constructor

```python
registry = FleetRegistry()
```

No arguments.  `heartbeat_timeout` defaults to 30 seconds.

### Async API

| Method | Signature | Description |
|--------|-----------|-------------|
| `async_register` | `(robot_id, address, port, capabilities) -> RobotRecord` | Register or update a robot. |
| `async_unregister` | `(robot_id) -> None` | Remove a robot from the registry. |
| `heartbeat` | `(robot_id) -> None` | Refresh the last_heartbeat timestamp. |
| `update_capabilities` | `(robot_id, capabilities) -> None` | Replace the robot's capability set. |
| `update_status` | `(robot_id, status) -> None` | Change the robot's `RobotStatus`. |
| `find_capable` | `(capability, exclude) -> list[RobotRecord]` | Find ONLINE robots with the given capability. |
| `async_get` | `(robot_id) -> RobotRecord or None` | Lock-protected record lookup. |
| `get_status` | `(robot_id) -> RobotStatus or None` | Return current status. |
| `async_snapshot` | `() -> FleetSnapshot` | Locked point-in-time snapshot. |
| `check_heartbeats` | `() -> list[str]` | Mark timed-out robots UNREACHABLE; return their IDs. |

### Synchronous shims (IFleetRegistry interface)

`register`, `deregister`, `get`, `all_robots`, `robots_with_capability`, `snapshot`
are synchronous versions required by the `IFleetRegistry` ABC.  They do not
acquire the async lock and are suitable for synchronous callsites only.

### RobotStatus transitions

```
ONLINE -> BUSY | DEGRADED | OFFLINE | UNREACHABLE
UNREACHABLE <- check_heartbeats() when heartbeat age > timeout
```

Robots in `OFFLINE` or `UNREACHABLE` status are excluded from `find_capable`
and `robots_with_capability` results.

### Example

```python
record = await registry.async_register(
    "robot-1",
    address="192.168.1.10",
    port=9090,
    capabilities=frozenset({"grasp", "move"}),
)
await registry.heartbeat("robot-1")
peers = await registry.find_capable("grasp")
```

## CapabilityAdvertiser

`CapabilityAdvertiser` runs a background `asyncio.Task` that calls
`advertise_now()` every `interval` seconds.  `advertise_now()` reads the
current capability set from the registry and broadcasts a `CapabilityAd` via
the transport.

### Constructor

```python
advertiser = CapabilityAdvertiser(
    robot_id="robot-1",
    registry=registry,
    transport=transport,   # optional; if None, no-op
    interval=30.0,         # seconds between broadcasts
)
```

### Methods

| Method | Description |
|--------|-------------|
| `advertise_now()` | Immediately broadcast current capabilities. |
| `start()` | Start the background loop (idempotent). |
| `stop()` | Cancel the background loop and await cleanup. |

### Example

```python
await advertiser.start()
# ... robot operates ...
await advertiser.stop()
```

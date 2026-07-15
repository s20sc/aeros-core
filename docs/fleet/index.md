# Fleet Coordination Layer

The Fleet coordination layer extends AEROS with multi-robot awareness.
It lets a group of robots form a fleet, discover each other's capabilities,
delegate work across trust boundaries, recover from peer failures, and surface
decisions to human fleet operators when autonomous resolution is not possible.

## Architecture

```mermaid
graph TD
    subgraph Fleet Layer
        REG[FleetRegistry]
        ADV[CapabilityAdvertiser]
        TRUST[TrustStore / TrustPolicyComposer]
        DEL[DelegationManager]
        REC[FleetRecoveryOrchestrator]
        SUP[FleetSupervisor / ApprovalQueue]
        DASH[FleetDashboard]
    end

    subgraph Transport
        IPT[InProcessTransport]
    end

    ADV -->|broadcast_capabilities| IPT
    DEL -->|send_delegation_request| IPT
    REC -->|send_peer_takeover| IPT
    IPT -->|routes to| REG
    DEL -->|policy check| TRUST
    REC -->|notify human| SUP
    SUP -->|pending approvals| DASH
    REG -->|snapshot| DASH
```

### Component responsibilities

| Component | Responsibility |
|-----------|---------------|
| `FleetRegistry` | Source of truth for online robots and their capabilities |
| `CapabilityAdvertiser` | Periodic broadcast of this robot's capability set |
| `TrustPolicyComposer` | Dual-approval policy evaluation (requester + executor) |
| `TrustStore` | In-memory persistence of `TrustRelation` records |
| `DelegationManager` | Full delegation lifecycle: request, grant, expire, revoke |
| `PeerTakeoverCoordinator` | L3 peer takeover: find a healthy peer and initiate handoff |
| `FleetReassignmentPlanner` | L3+ reassignment planning across the whole fleet |
| `FleetRecoveryOrchestrator` | Monotone escalation: PEER -> FLEET -> HUMAN |
| `ApprovalQueue` | Priority queue for H_F approval requests with timeout auto-deny |
| `FleetSupervisor` | Fleet-level human supervision (H_F); wraps ApprovalQueue |
| `FleetDashboard` | Read-only status data (no HTTP server) for dashboard consumers |
| `InProcessTransport` | In-process routing for tests and simulations |

## Quick start

```python
import asyncio
from aeros.fleet.registry import FleetRegistry
from aeros.fleet.comms import InProcessTransport
from aeros.fleet.trust import TrustPolicyComposer, TrustStore
from aeros.fleet.delegation import DelegationManager
from aeros.fleet.types import TrustLevel, RobotStatus

async def main() -> None:
    # 1. Build shared infrastructure
    registry = FleetRegistry()
    transport = InProcessTransport()
    trust_store = TrustStore()
    composer = TrustPolicyComposer()

    # 2. Register two robots
    await registry.async_register("robot-a", capabilities=frozenset({"move"}))
    await registry.async_register("robot-b", capabilities=frozenset({"grasp"}))

    # 3. Delegate capability from A to B
    manager_a = DelegationManager("robot-a", transport, composer, trust_store)
    result = await manager_a.request_capability(
        executor_id="robot-b",
        capability="grasp",
        trust_level=TrustLevel.CAPABILITY,
        ttl_seconds=60.0,
    )
    print(result)

asyncio.run(main())
```

## Documents in Reading Order

Read in this order to understand multi-robot coordination:

1. [Registry](registry.md) -- `FleetRegistry` and `CapabilityAdvertiser`; start here to understand how robots register and advertise capabilities
2. [Trust](trust.md) -- trust levels, `TrustPolicyComposer`, `TrustStore`; covers how cross-robot permissions are evaluated
3. [Delegation](delegation.md) -- `DelegationManager` and the delegation request/grant/revoke protocol
4. [Recovery](recovery.md) -- L3/L4 fleet recovery with monotone escalation (PEER -> FLEET -> HUMAN)
5. [Supervision](supervision.md) -- `FleetSupervisor`, `ApprovalQueue`, `FleetDashboard`; covers human-in-the-loop approval for fleet decisions

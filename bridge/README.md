# AEROS Bridge

**The coupling layer between external AI planners and the AEROS robot runtime.**

Any agent can propose. AEROS decides what is admissible in the physical world.

---

## Architecture

```mermaid
graph TD
    subgraph "External Planners (Providers)"
        OC[OpenClaw]
        CL[Claude Agent]
        XX[Any LLM Planner]
    end

    subgraph "AEROS Bridge"
        PP[PlannerProvider Interface]
        SI[StructuredIntent]
        AD[AEROSDecision]
    end

    subgraph "AEROS Runtime"
        ADM[Admission Gate]
        POL[Policy Engine]
        CON[Contract Checker]
        EXEC[Execution Dispatcher]
        WATCH[Watcher / Recovery]
    end

    subgraph "Robot Platform"
        ECM[ECM Library]
        HW[Hardware Drivers]
    end

    OC -->|implements| PP
    CL -->|implements| PP
    XX -->|implements| PP

    PP -->|parse_command| SI
    SI -->|submitted to| ADM
    ADM --> POL
    POL --> CON
    CON --> EXEC
    EXEC --> ECM
    ECM --> HW

    WATCH -.->|monitors| EXEC
    WATCH -.->|recovery| ECM

    ADM & POL & CON & EXEC -->|trace events| AD
    AD -->|returned to| PP
```

---

## Quick Start

```bash
# One-time: create venv and install runtime + bridge + mcp extras
make setup

# Foreground (Ctrl-C to stop, --reload-friendly):
make bridge-foreground

# Or run as a systemd-user service (auto-restart, starts on login):
make service-install   # registers ~/.config/systemd/user/aeros-bridge.service
make service-enable    # enable on login + start now
make bridge-status     # systemctl is-active + curl /api/capabilities
make bridge-logs       # tail /tmp/aeros-bridge.log
make bridge-logs-clean # truncate active + rotated bridge logs
make bridge-down       # stop until next make bridge-up

# Verify wiring end-to-end:
make smoke-mcp         # MCP-stdio path used by openclaw
```

The systemd unit lives at `~/.config/systemd/user/aeros-bridge.service` and
is the recommended long-running mode — OpenClaw / Claude Code MCP clients
spawn the bridge subprocess on demand, so the bridge needs to already be
listening on `127.0.0.1:8000` for those calls to succeed.

The active bridge log is `/tmp/aeros-bridge.log`. It rotates at 10 MB and
keeps 3 backups; `make bridge-logs` follows the active file, while
`make bridge-logs-clean` truncates the active file and rotated tails after
confirmation. Use `make bridge-logs-clean Y=1` when scripting cleanup, or
`make -- bridge-logs-clean -y` when you want the `-y` target form under GNU
Make.

---

## Project Structure

```
bridge/
├── app/                        # Application layer
│   ├── planner/                # Planner adapter implementations
│   ├── aeros/                  # AEROS runtime bridge wiring
│   ├── ecm/                    # ECM capability registry bridge
│   ├── api/                    # HTTP/RPC API endpoints
│   └── ui/                     # Operator UI integration
├── schemas/                    # Canonical data contracts
│   ├── structured_intent.py    # StructuredIntent — planner → AEROS boundary protocol
│   ├── aeros_decision.py       # AEROSDecision — AEROS → planner response
│   └── planner_provider_interface.py  # Abstract planner adapter interface
├── configs/
│   ├── policy.yaml             # Governance policy rules
│   └── contracts/              # ECM capability contracts
│       ├── grasp_and_place.json
│       └── locate_object.json
├── demos/                      # End-to-end demo scripts
├── tests/
│   ├── bridge/                 # Unit tests for bridge components
│   └── integration/            # Integration tests against AEROS runtime
└── docs/
    ├── adr/                    # Architecture Decision Records
    │   ├── ADR-001-aeros-runtime-ownership.md
    │   ├── ADR-002-planner-as-external-provider.md
    │   ├── ADR-003-structured-intent-as-boundary-protocol.md
    │   ├── AEROS-is-not.md
    │   └── planner-provider-interface-spec.md
    └── schemas/
        └── structured-intent-spec.md
```

---

## Scope Statement

This `bridge/` package implements the **coupling route** between external AI planners and the AEROS robotic runtime.

**In scope for the contract layer:**
- Canonical schemas: `StructuredIntent`, `AEROSDecision`, `RiskHint`
- Abstract `PlannerProvider` interface
- Architecture Decision Records (ADR-001 through ADR-003)
- Governance policy configuration (`policy.yaml`)
- ECM capability contracts (`grasp_and_place.json`, `locate_object.json`)

**Out of scope for the contract layer (owned by the application layer or future work):**
- Live AEROS runtime wiring
- HTTP/RPC API server
- Concrete planner adapter implementations (OpenClaw, Claude)
- Streaming and multi-turn negotiation (future work)
- UI operator interface

---

## Key Architectural Decisions

| ADR | Decision |
|---|---|
| [ADR-001](docs/adr/ADR-001-aeros-runtime-ownership.md) | AEROS is the sole robot-side runtime owner |
| [ADR-002](docs/adr/ADR-002-planner-as-external-provider.md) | Planners are external Providers, not Peers |
| [ADR-003](docs/adr/ADR-003-structured-intent-as-boundary-protocol.md) | `StructuredIntent` is the only boundary protocol |
| [AEROS-is-not](docs/adr/AEROS-is-not.md) | Scope boundaries — what AEROS is and is not |

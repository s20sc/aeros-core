# AEROS Bridge Architecture

## Full Pipeline Flowchart

```mermaid
flowchart TD
    User([User / External System]) -->|Natural Language Command| API[POST /api/command]

    API --> Planner[PlannerAdapter\nMockOpenClawPlanner]
    Planner -->|StructuredIntent| Gate1

    subgraph Gates["Three-Gate Safety Pipeline"]
        Gate1{Gate 1\nAdmission\nEngine}
        Gate2{Gate 2\nPolicy\nEngine}
        Gate3{Gate 3\nContract\nChecker}

        Gate1 -->|admitted=True| Gate2
        Gate2 -->|all policies allow| Gate3
    end

    Gate1 -->|missing capabilities| Deny1[final_verdict: deny\nexecution_id: null]
    Gate2 -->|rule: deny| Deny2[final_verdict: deny\nexecution_id: null]
    Gate2 -->|rule: require_review| Review[final_verdict: require_human_review\nexecution_id: null]
    Gate3 -->|incompatible contract| Deny3[final_verdict: deny\nexecution_id: null]

    Gate3 -->|all compatible| Executor[ExecutorBridge\nDispatches to ECMs]

    subgraph ECMs["Execution Context Modules"]
        ECM1[LocateObjectECM]
        ECM2[GraspAndPlaceECM]
        ECM3[NavigateECM]
    end

    Executor --> ECMs
    ECMs -->|ExecutionResult| Store[(Execution Store\nin-memory)]

    Store --> Response[CommandResponse\nexecution_id + trace]
    Response --> User

    Override([Human Operator]) -->|POST /override| RecoveryBridge[RecoveryBridge\napprove / abort / retry]
    RecoveryBridge --> Store

    WatcherBridge[WatcherBridge\nstatus monitor] -.->|reads| Store
```

## Component Responsibilities

| Component | Role |
|-----------|------|
| `PlannerAdapter` | Wraps any `PlannerProvider` implementation; translates raw output into `StructuredIntent` |
| `AdmissionEngine` | Gate 1 — checks that every requested capability is registered in AEROS |
| `PolicyEngine` | Gate 2 — evaluates governance rules (zone restrictions, risk level, etc.) |
| `ContractChecker` | Gate 3 — verifies that requested capabilities are ECM-contract-compatible |
| `ExecutorBridge` | Dispatches approved intents to the correct ECM instances |
| `WatcherBridge` | Monitors in-flight executions and updates execution store status |
| `RecoveryBridge` | Applies human override actions (approve / abort / retry) to an execution |

## Data Flow

```
NL Command
  -> StructuredIntent       (boundary protocol: planner -> AEROS)
  -> AdmissionResult        (Gate 1 output)
  -> [PolicyDecision]       (Gate 2 output, one per rule)
  -> [ContractCheckResult]  (Gate 3 output, one per capability)
  -> AEROSDecision          (final verdict + full audit trace)
  -> ExecutionResult        (ECM output, only when verdict = execute)
  -> CommandResponse        (API response to caller)
```

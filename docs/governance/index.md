# Governance Engine

The AEROS Governance Engine determines whether proposed actions are admissible for physical execution.

---

## Concepts and Semantics

Start here to understand how governance works:

- [Policy Semantics](policy-semantics.md) -- what policy acts on, how it determines admissibility
- [Contract Checking](contract-checking.md) -- executability vs admissibility, contract failure categories
- [Trace and Audit](trace-and-audit.md) -- execution trace vs governance audit, what gets recorded

---

## Subsystems

| Subsystem | Purpose |
|-----------|---------|
| Policy Engine | Evaluates YAML-defined rules against agent actions |
| Contract Engine | Validates six-dimension compatibility contracts |
| Watcher Framework | Monitors runtime signals and fires alerts |
| Recovery Orchestrator | Four-level structured recovery |
| Audit System | Persists structured events with multi-format export |

---

## API References

Detailed API documentation for each subsystem:

- [Policy Engine](policy.md) -- PolicyParser, PolicyEvaluator, PolicyAnalyzer
- [Contracts](contracts.md) -- ECMContract model, CompatibilityChecker, SemverEngine
- [Watcher](watcher.md) -- WatcherEngine, DriftDetector, ResourceMonitor
- [Recovery](recovery.md) -- RecoveryOrchestrator, four-level strategies
- [Audit](audit.md) -- AuditLogger, AuditStore, AuditExporter

---

## Key Distinction

| Document Type | Purpose | Example |
|---------------|---------|---------|
| Semantics docs | Define what concepts mean | policy-semantics.md |
| API docs | Show how to use the code | policy.md |

Read semantics docs first to understand the concepts, then API docs to implement.

---

## Architecture

```mermaid
graph TB
    Agent --> PolicyEngine
    Agent --> RuntimeGateway
    RuntimeGateway --> PolicyEngine
    RuntimeGateway --> AuditLogger
    WatcherEngine --> AlertHandler
    AlertHandler --> RecoveryOrchestrator
    AlertHandler --> AuditLogger
    RecoveryOrchestrator --> AuditLogger
    ContractEngine --> PolicyEngine
```

## Quick Start

```python
import asyncio
from aeros.governance.policy import PolicyParser, PolicyEvaluator
from aeros.governance.audit import AuditLogger, SQLiteAuditStore

async def main():
    # Load policies from YAML
    parser = PolicyParser()
    policies = parser.load_file("policies/robot_safety.yaml")

    # Build evaluator
    evaluator = PolicyEvaluator(policies)

    # Set up audit logger
    store = SQLiteAuditStore("audit.db")
    logger = AuditLogger(store)

    # Evaluate an action
    context = {
        "agent_id": "arm_agent",
        "action": "move",
        "target": {"x": 0.5, "y": 0.0, "z": 0.3},
        "velocity": 0.2,
    }
    result = evaluator.evaluate(context)

    if result.allowed:
        print("Action permitted")
    else:
        print(f"Action denied: {result.reason}")

    # Log the decision
    await logger.log("policy_decision", {"context": context, "result": result.allowed})

asyncio.run(main())
```

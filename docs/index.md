# AEROS Documentation

AEROS is a governed runtime for embodied robots.

Start at the repository [README.md](../README.md), then
[QUICKSTART.md](QUICKSTART.md).
The current architecture is documented in [ARCHITECTURE.md](ARCHITECTURE.md)
(the seven core beliefs); hardware bring-up is [HARDWARE.md](HARDWARE.md).

---

## Reading Paths

### New to AEROS?

Start here:

1. [Quickstart](QUICKSTART.md) -- install, run, first governed intent
2. [Architecture](ARCHITECTURE.md) -- system layers and data flow
3. [ECM Guide](ECM_GUIDE.md) -- write your first capability module

### Connecting a Planner?

Provider SDK documentation:

1. [Provider Overview](providers/overview.md) -- what is a PlannerProvider
2. [End-to-End Example](providers/end-to-end-example.md) -- full walkthrough
3. [Decision Semantics](providers/decision-semantics.md) -- what verdicts mean
4. [Schema Reference](providers/schema-reference.md) -- field-level details
5. [Built-in Adapters](providers/adapters.md) -- OpenClaw, Claude, Rule Engine
6. [Versioning](providers/versioning-and-compatibility.md) -- schema evolution

### Understanding Governance?

How AEROS decides what is admissible:

1. [Governance Overview](governance/index.md) -- subsystems and architecture
2. [Policy Semantics](governance/policy-semantics.md) -- what policy means
3. [Contract Checking](governance/contract-checking.md) -- executability rules
4. [Trace and Audit](governance/trace-and-audit.md) -- what gets recorded

API references:

- [Policy Engine API](governance/policy.md)
- [Contract Engine API](governance/contracts.md)
- [Watcher API](governance/watcher.md)
- [Recovery API](governance/recovery.md)
- [Audit API](governance/audit.md)

### Working with ECM Evolution?

- [Evolution Overview](evolution/index.md) -- version registry, gated pipeline
- [Registry](evolution/registry.md) / [Pipeline](evolution/pipeline.md) / [Shadow Mode](evolution/shadow.md) / [Rollback](evolution/rollback.md)

### Multi-Robot Fleet?

- [Fleet Overview](fleet/index.md) -- multi-robot coordination
- [Registry](fleet/registry.md) / [Trust](fleet/trust.md) / [Delegation](fleet/delegation.md) / [Recovery](fleet/recovery.md) / [Supervision](fleet/supervision.md)

### ECM Marketplace?

- [Marketplace Overview](marketplace/index.md) -- publish, certify, route, bill
- [Registry](marketplace/registry.md) / [Gateway](marketplace/gateway.md)

---

## Reference

- [ECM Guide](ECM_GUIDE.md)
- [Contributing](contributing.md)

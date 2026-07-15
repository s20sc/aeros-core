# Contract Checking

This document defines the role of contract checking in AEROS governance.

---

## Core Principle

> A policy-allowed intent is not necessarily contract-compatible.

A request may be acceptable from a policy perspective but still fail contract checking because the skill does not exist, the ECM is missing, required parameters are absent, or preconditions are not met.

Contract checking is distinct from both schema validation and policy evaluation.

---

## What Contract Checking Acts On

### 1. Skill Identity
- does the requested skill exist, is it exported by the referenced ECM

### 2. ECM Identity and Availability
- does the ECM exist, is it installed, loadable, allowed, not deprecated

### 3. Parameter Compatibility
- are all required parameters present, are values within acceptable constraints

### 4. Preconditions
- are declared operational preconditions satisfied (object detected, gripper ready, etc.)

### 5. Version and Compatibility
- does the ECM version satisfy runtime constraints, is the invocation contract version acceptable

---

## Contract Checking Is About Executability

Contract checking is not about whether the system *should* do something. It is about whether the system *can meaningfully and correctly attempt* the requested invocation under the declared interface and runtime assumptions.

---

## Relationship to Schema Validation

| Stage | Question |
|-------|----------|
| Schema validation | Is the payload structurally well-formed? |
| Contract checking | Is the invocation compatible with the referenced capability surface? |

Schema validity is necessary but not sufficient for contract compatibility.

---

## Relationship to Policy Evaluation

| Stage | Question |
|-------|----------|
| Policy | Is this action admissible under governance rules? |
| Contract | Is this action invocable under the current capability contract? |

Examples:
- handing a knife may be contract-compatible but policy-denied
- calling a skill with missing parameters may be policy-neutral but contract-incompatible

---

## Recommended Evaluation Order

1. schema validation
2. capability admission
3. contract checking
4. policy evaluation
5. execution authorization

Contract checking should occur before execution authorization and should not be silently skipped.

---

## Contract Outcomes

### Contract Pass
- the skill/ECM/parameter/precondition combination is compatible
- does not imply policy allow; means the request is executable in principle

### Contract Fail
- the invocation is not compatible with the referenced capability surface
- execution must not proceed for the affected skill
- occurs before execution should begin

### Partial Contract Compatibility
- some proposed skills are compatible, others are not
- may lead to `partial_allow`, `deny`, or replanning

---

## Capability Admission vs Contract Checking

| Concept | Question |
|---------|----------|
| Capability Admission | Is this general capability present and eligible? |
| Contract Checking | Is this specific invocation through this specific ECM valid? |

A capability may be admitted in general while a specific invocation still fails contract checking.

---

## Contract Failures Must Be Explicit

Typical machine-readable categories:

- `UNKNOWN_SKILL`
- `UNKNOWN_ECM`
- `MISSING_PARAMETER`
- `INVALID_PARAMETER_TYPE`
- `PRECONDITION_UNSATISFIED`
- `ECM_NOT_INSTALLED`
- `ECM_DISABLED`
- `VERSION_INCOMPATIBLE`

Contract failures should be distinguishable from policy denials and runtime failures.

---

## Contract Checking and Trace

Pre-execution incompatibility should not be misrepresented as runtime execution failure.

- if a skill is rejected before execution, it appears in decision-level denial data
- it should not appear as a failed execution step unless explicitly modeled
- governance events in trace or audit may still record that a contract check failed

---

## Contract Checking and Audit

Contract failures are governance-relevant and auditable:

- intent referenced missing ECM
- required parameter absent
- invocation blocked due to incompatible version
- repeated contract failures may indicate schema drift or provider mismatch

---

## Examples

### Policy-Allow, Contract-Fail

`pick(cup)` passes, `place()` missing required target parameter. Policy allows all actions. Contract: `place` fails `MISSING_PARAMETER`. Result: `partial_allow`, `next_action = "replan"`.

### Contract-Pass, Policy-Deny

`pick(knife)` + `handover(person)` — both contract-compatible, but policy denies due to dangerous human interaction.

### Unknown ECM

`pick(cup)` with `ecm_id = "pick_place_experimental_v9"` — ECM unknown. Contract fails `UNKNOWN_ECM`.

### Unsatisfied Precondition

`grasp(cup)` but object not yet detected and gripper unavailable. Contract fails precondition. Resolvable by preceding perception actions.

---

## Provider Responsibilities

1. treat contract-related denials as authoritative
2. distinguish contract failures from policy denials when possible
3. use denial reasons to support replanning
4. avoid resubmitting the same incompatible invocation unchanged
5. preserve `intent_id` linkage

---

## Conservative Handling Rule

- schema validity means the payload is well-formed
- contract compatibility means the invocation is executable in principle
- policy admissibility means the invocation is allowed to enter execution
- runtime trace means execution actually occurred

Do not collapse these into a single "valid/invalid" concept.

---

## Summary

Contract checking defines whether a proposed skill invocation is compatible with the referenced capability surface and runtime assumptions.

- contract checking is distinct from schema validation and policy
- contract checking is about executability, not desirability
- contract failures must be explicit and distinguishable
- contract-incompatible skills must not enter execution

> Contract checking determines whether a proposed action can be meaningfully invoked.
> Policy determines whether that action may be allowed to proceed.

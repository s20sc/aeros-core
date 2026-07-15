# Persona adaptation — operator guide

> Read this if you operate a deployed AEROS bridge
> and need to inspect, sign, freeze, or migrate adaptation events.

The robot's "soul" lives in two layers:

* **`PersonaCore`** — frozen operator commitments (risk appetite,
  human-check style, verbosity, value ordering, ECM soak policy). Hashed
  into `identity_hash`. Editing it is intentional: changing
  `bridge/configs/persona.yaml` flips identity by design.
* **`PersonaAdaptive`** — the lived-in calibration overlay. Per-skill
  confidence, per-action human-check thresholds, an operational risk
  dial inside the cap implied by `PersonaCore`, and a free-form
  `tendencies` bucket. **Not** in `identity_hash` (HR-1) — adaptive
  drift cannot bend the robot's identity certificate.

Adaptive state changes only through **typed events** appended to
`episodic.db`. The resolver (`aeros.runtime.persona_resolver`) folds the
event log into a runtime read-model on every read. This document covers
what kinds of events exist, who is allowed to emit them, and how the
operator inspects, freezes, and migrates the chain.

The seven hard rules (HR-1 through HR-7) govern every path here. They are pinned
in `tests/integration/test_persona_hard_rules.py`; if you ever feel a
new operator-side workflow tugging against one of them, check the test
first — the workflow is wrong, not the rule.

## The seven event kinds

| Kind                                  | Direction | Auto-emit | Operator-signed | Effect on `PersonaAdaptive`                                       |
| ------------------------------------- | --------- | --------- | --------------- | ----------------------------------------------------------------- |
| `skill_confidence_decrease`           | tighten   | yes       | yes             | Lowers `skill_confidence[capability]` by `delta.magnitude`.       |
| `drift_event`                         | tighten   | yes       | yes             | Nudges `risk_appetite_actual` by severity; appends `tendencies.drift_history`. |
| `risk_appetite_calibration_tighten`   | tighten   | yes       | yes             | Lowers `risk_appetite_actual` by `delta.magnitude`.               |
| `skill_confidence_increase`           | relax     | no        | required        | Raises `skill_confidence[capability]` by `delta.magnitude`.       |
| `human_check_threshold_relax`         | relax     | no        | required        | Lowers `human_check_threshold[action_kind]` by `delta.magnitude`. |
| `risk_appetite_calibration_relax`     | relax     | no        | required        | Raises `risk_appetite_actual` by `delta.magnitude`.               |
| `human_check_threshold_tighten`       | tighten   | no        | required        | Raises `human_check_threshold[action_kind]` by `delta.magnitude`. |

`skill_confidence_decrease` magnitude is bounded to `(0, 0.5]` and the
resolver clamps the result into `[0, 1]`. The same magnitude bound
applies to every numeric kind. `drift_event` carries a `severity`
(`low`, `medium`, `high`) and a free-text `reason` rather than a
magnitude.

### Asymmetric trust

The bridge's auto-emit path may write **tighten** kinds (this
asymmetry is the load-bearing safety claim of the adaptation layer: the runtime
can become more conservative on its own evidence, but it can never
relax its own constraints unsupervised).

Concretely, three auto-emit paths produce signed tighten rows without
operator action:

* **Failure-threshold path** — `RuntimeGateway` observes N consecutive
  failures of the same skill and emits one
  `skill_confidence_decrease` (`magnitude=0.1` by default).
* **Emergency-stop path** — `record_emergency_stop` emits a
  `drift_event` with `severity=high`.
* **Runtime-safety advisory path** — a `RuntimeSafety.enforce`
  violation emits a `drift_event` with `severity=medium` and
  `reason=runtime_safety:<violation_type>`.

All four **relax-direction** kinds and the always-signed
`human_check_threshold_tighten` require an `operator_signature`. The
resolver's gate (HR-4) refuses to fold any relax event without one,
fail-closed:

```
ResolverRejection: event kind='skill_confidence_increase' requires operator_signature (HR-4)
```

## `aeros agent review` walkthrough (~10 lines)

The review CLI is the operator's daily entry point — surface
`applied=False` rows, scroll recent decisions, sign new events:

```bash
$ aeros agent review --episodic-db ~/.aeros/episodic.db --recent 10
NEEDS-REVIEW: 2 applied=False row(s) await operator action:
  [NEEDS-REVIEW] 2026-05-04T14:23:01Z kind=skill_confidence_decrease  capability=manipulation.grasp  fingerprint=a3f9b1d8…

recent episodic rows (10):
  1. 2026-05-04T14:23:00Z  kind=execution    grasp red_cup → success
  2. 2026-05-04T14:22:11Z  kind=intent       pick up the red cup
  ...
pick a row to anchor the event (or 'q'): 1

event kind options:
  1. skill_confidence_decrease
  ...
  4. skill_confidence_increase
pick kind (or 'q'): 4
capability (e.g. manipulation.grasp): manipulation.grasp
magnitude (0, 0.5]: 0.1
signed: kind=skill_confidence_increase capability=manipulation.grasp fingerprint=a3f9b1d8…
```

The signed event lands in `episodic.db` with the same payload schema
the auto-emit path uses; the resolver folds it on the next call.

For headless / scripted operator tooling, `aeros agent review
--non-interactive --kind <K> --magnitude <M>` (with the per-kind delta
flags) signs one event without a prompt.

`aeros agent persona-events` is the read-only audit-log dump:

```bash
$ aeros agent persona-events --kind skill_confidence_decrease --output text
persona_adaptation history (12 row(s)) for identity 4d9040b2…
needs-review (2 row(s) — applied=False):
  ...
applied (10 row(s)):
  ...
```

`aeros agent sign-event` is a one-shot sign-and-persist (no prompt, no
review listing) — useful for incident tooling that already knows the
event shape.

## Freeze semantics (HR-5)

Operators can disable the adaptive surface entirely. While frozen, the
resolver returns `effective_persona(core, [])` regardless of what is in
`episodic.db`. Auto-emit and operator-signed paths continue to write
rows (HR-2: every adaptation is a typed audit event) — only the fold's
read pathway is suppressed.

```bash
aeros agent freeze-persona              # disable resolver fold (host-wide)
aeros agent unfreeze-persona            # re-enable; events reapply on the next read
```

The flag lives in `bridge/configs/runtime_state.json` and survives
bridge restarts. Pass `--identity-hash <hex>` to scope the freeze to a
specific agent on multi-tenant hosts; the default key is `default` and
applies host-wide.

Freeze is a kill-switch, not a graceful degradation. Use it when:

* You need to investigate a corrupted bridge without the resolver
  blowing up on a bad row (the freeze short-circuits HR-4 / HR-6
  enforcement, so a bad row stays in the chain but doesn't fold).
* You are migrating, swapping bridge configs, or otherwise want to
  bottom out the read-model at "no adaptation" temporarily.

Unfreeze is symmetric — it re-runs the fold on the full episodic.db
event log on the next resolver call. Rows written under freeze reapply
at once.

## Rate-limit policy (HR-7)

Three classes, three ceilings, evaluated over a rolling 24-hour window:

| Class                 | Daily ceiling                          | Member kinds                                                                                                |
| --------------------- | -------------------------------------- | ----------------------------------------------------------------------------------------------------------- |
| `automatic_tighten`   | 50 / day per agent                     | `skill_confidence_decrease`, `drift_event`, `risk_appetite_calibration_tighten`                             |
| `operator_relax`      | 10 / day per agent                     | `skill_confidence_increase`, `human_check_threshold_relax`, `risk_appetite_calibration_relax`               |
| `operator_tighten`    | unlimited                              | `human_check_threshold_tighten`                                                                             |

Above any per-class ceiling, the offending event is **clamped** to
`applied=False`: the audit row is still written (HR-2), but the
resolver fold ignores it. The operator sees it under "NEEDS-REVIEW" in
`aeros agent persona-events` / `aeros agent review` and can
counter-sign to flip the row.

A separate **aggregate** ceiling of 100/day across all kinds trips the
**circuit breaker**: every subsequent event lands `applied=False`
(`governance_reason=circuit_breaker`) until the window slides off, and
the runtime emits a one-shot synthetic
`drift_event(severity=high, reason=rate_limit_circuit_breaker)`
notification so the operator notices the degraded mode without
polling.

The aggregate threshold is a "something is wrong" signal: a normally
operating fleet emits well under 100 adaptations per agent per day. If
the breaker trips routinely, the answer is to investigate root cause,
not raise the ceiling.

## Signature requirement (relax direction)

Every relax event — and `human_check_threshold_tighten` — must carry
an `operator_signature`. Auto-emit paths cannot produce these; only
`aeros agent sign-event` / `aeros agent review` (which use the
resident Ed25519 key under `~/.aeros/keys/export_signing.key`) do.

The resident key is the same one Layer 3 export bundles use for their
detached signature (a deliberate reuse — co-locating audit and export
signing under one key means a Layer 3 import that trusts the source's
pubkey also trusts the source's signed events with no second trust
pass).

Pass `--generate-key` on first use to bootstrap a keypair; the public
key lands in `~/.aeros/trusted_keys/` so the host trusts its own
signed events on a clean import.

## When events go to the review queue (safety floor crossings)

The adaptation layer enforces three **auto-tighten safety floors** so
the runtime can't drive itself off the bottom of its own scales
without operator confirmation:

* `skill_confidence` floor — `0.05`. Auto-tighten emits that would
  push a skill below this land `applied=False`
  (`governance_reason=floor`). Operator counter-signs via
  `aeros agent review` if the lower confidence is genuinely warranted.
* `human_check_threshold` ceiling — `0.95`. Same logic on the upper
  side: a runtime drive past this clamps with `applied=False`.
* `risk_appetite_actual` floor — `0.1 × risk_appetite_cap`. The cap
  itself comes from `PersonaCore.risk_appetite`
  (conservative→0.4 / balanced→0.7 / aggressive→1.0).

Floors apply only to **automatic-tighten** kinds. Operator-signed
events bypass: the operator IS the human in the loop, by definition,
and the resolver still hard-clamps the numeric output to the
[0, 1] / cap envelope so a bad operator signature can't escape.

When a floor activates, the row sits in the queue at the top of
`aeros agent review` until the operator picks it up and either
counter-signs (flipping it to `applied=True`) or leaves it (keeping
the safety floor in effect). The audit chain holds either way — that
is the point of HR-2.

## Inspecting the chain across deployments (Layer 3)

`aeros migrate export` carries the entire signed adaptation log into
the bundle's `episodic.db`, plus a `persona_adaptive.json` slot with
the resolver's current fold output (a quick sanity check on the
import side before re-folding). The destination's
`aeros migrate import` verifies every signed envelope on read; a
tampered row never folds into the new deployment's `PersonaAdaptive`.

The end-to-end path is pinned by
`tests/integration/test_persona_adaptation_e2e.py`: bridge A signs N
events, exports the bundle, bridge B imports it, the resolver fold on
the imported episodic.db produces a `PersonaProfile` byte-equal to
the source-side fold. If you are debugging a Layer 3 round-trip
issue, that test is the reference for what "correct" looks like.

## Quick reference: HR enforcement points

| HR  | What it says                                                                | Where it's enforced                                                                  |
| --- | --------------------------------------------------------------------------- | ------------------------------------------------------------------------------------ |
| HR-1 | `PersonaAdaptive` not in `identity_hash`.                                   | `PersonaProfile.to_manifest_payload` delegates to `PersonaCore`.                     |
| HR-2 | Every adaptation is a typed audit event (incl. `applied=false`).            | Auto-emit and `_persist_signed_event` both write `persona_adaptation` rows.          |
| HR-3 | `PersonaAdaptive` carried in the Layer 3 bundle.                            | `migrate.SIGNATURE_FILES` includes `persona_adaptive.json`.                          |
| HR-4 | Every update gates through governance (auto = tighten only; relax signed).  | `persona_resolver._gate_event`; `PersonaAdaptationEmitter._emit` rejects relax kinds.|
| HR-5 | Freeze can disable the adaptive surface.                                    | `effective_persona(..., frozen=True)` short-circuits before gate + fold.             |
| HR-6 | Source identity verified on each event.                                     | `audit.chain.make_chain_verifier` + `audit.signer.verify_event` on every fold.       |
| HR-7 | Rate limiting.                                                              | `persona_governance.evaluate_governance` (per-kind class + aggregate breaker).       |

If you find a path that touches adaptive state but doesn't pass through
one of these enforcement points, it is a bug.

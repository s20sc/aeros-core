"""Pure-function resolver: fold ``PersonaCore`` + adaptation events into a
runtime ``PersonaProfile`` (the AEROS design).

The resolver is the only legal way to derive a ``PersonaProfile`` from
its constituent parts. This file implements:

- the typed-event fold producing the ``PersonaAdaptive`` overlay
- the asymmetric-trust gate (HR-4): relax-direction events without an
  ``operator_signature`` are rejected
- the cause-chain verification hook (HR-6): events whose
  ``triggering_cause_ids`` cannot be verified are rejected.
  ``aeros.audit.chain`` wires the real Ed25519 verifier; this module
  ships only the hook so the resolver shape is stable.
- the ``applied=False`` skip (the floor-clamp rule):
  events written with ``applied=False`` (auto-emit clamped at the
  safety floor) stay in the audit chain but the fold ignores
  them, so resolver state does not move past the floor.
- the ``frozen`` parameter: an operator-driven
  kill-switch that makes the resolver behave as ``(core, [])`` while
  events stay in episodic.db unchanged for reapplication on unfreeze.

Out of scope here:
- Real Ed25519 chain verify (``aeros.audit.chain`` supplies the
  verifier callable)
- Auto-emit hooks (``persona_emit``)
- The runtime-state freeze flag itself lives in
  :mod:`aeros.runtime.persona_governance`; this resolver only consumes
  the boolean (so the resolver stays pure / IO-free).
"""

from __future__ import annotations

import dataclasses
from collections.abc import Callable, Container, Sequence
from typing import TYPE_CHECKING

from aeros.runtime.persona_adaptive import PersonaAdaptive
from aeros.runtime.persona_event import (
    PersonaAdaptiveEvent,
    is_signature_required,
)

if TYPE_CHECKING:
    from aeros.audit.chain import SignedPersonaEvent
    from aeros.runtime.persona import PersonaProfile
    from aeros.runtime.persona_core import PersonaCore


class ResolverRejection(ValueError):
    """Resolver refused to fold an event (HR-4 / HR-6 violation).

    Two failure modes feed this:
      - relax-direction event without ``operator_signature`` (HR-4)
      - cause-chain verifier returned False (HR-6)
    The resolver itself is pure; the caller (route handler / CLI)
    chooses how to surface the rejection (log, 403, alert).
    """


# Cause-chain verifier: pure predicate over an event. ``aeros.audit.chain``
# supplies the real Ed25519 implementation; tests use the default
# permissive verifier so fold behaviour can be exercised without crypto
# setup. HR-6 is enforced regardless: the resolver always calls the
# verifier and rejects on False, so wiring the real verifier flips
# enforcement on without any resolver-side change.
CauseChainVerifier = Callable[[PersonaAdaptiveEvent], bool]


def _accept_all(_event: PersonaAdaptiveEvent) -> bool:
    return True


# The AEROS design maps the discrete ``PersonaCore.risk_appetite`` to a numeric
# cap on ``PersonaAdaptive.risk_appetite_actual``. The numbers are
# initial proposals; operational data may calibrate them.
_RISK_APPETITE_CAPS: dict[str, float] = {
    "conservative": 0.4,
    "balanced": 0.7,
    "aggressive": 1.0,
}


def _risk_cap(core: PersonaCore) -> float:
    return _RISK_APPETITE_CAPS.get(core.risk_appetite, 0.7)


def _clamp(value: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, value))


def _apply_event(
    adaptive: PersonaAdaptive,
    event: PersonaAdaptiveEvent,
    risk_cap: float,
) -> PersonaAdaptive:
    """Return a new ``PersonaAdaptive`` with ``event``'s delta applied.

    Pure: never mutates ``adaptive``; copies the affected dict before
    writing the new entry.
    """
    kind = event.kind
    delta = event.delta

    if kind == "skill_confidence_decrease":
        cap = event.capability or ""
        magnitude = float(delta["magnitude"])
        new_conf = dict(adaptive.skill_confidence)
        # Skills not yet observed default to confidence 1.0; first
        # decrease clamps them down by ``magnitude``. Hard floor 0.0;
        # the safety floor clamps with applied=False higher up.
        current = new_conf.get(cap, 1.0)
        new_conf[cap] = _clamp(current - magnitude, 0.0, 1.0)
        return dataclasses.replace(adaptive, skill_confidence=new_conf)

    if kind == "skill_confidence_increase":
        cap = event.capability or ""
        magnitude = float(delta["magnitude"])
        new_conf = dict(adaptive.skill_confidence)
        current = new_conf.get(cap, 1.0)
        new_conf[cap] = _clamp(current + magnitude, 0.0, 1.0)
        return dataclasses.replace(adaptive, skill_confidence=new_conf)

    if kind == "risk_appetite_calibration_tighten":
        magnitude = float(delta["magnitude"])
        new_value = _clamp(adaptive.risk_appetite_actual - magnitude, 0.0, risk_cap)
        return dataclasses.replace(adaptive, risk_appetite_actual=new_value)

    if kind == "risk_appetite_calibration_relax":
        magnitude = float(delta["magnitude"])
        new_value = _clamp(adaptive.risk_appetite_actual + magnitude, 0.0, risk_cap)
        return dataclasses.replace(adaptive, risk_appetite_actual=new_value)

    if kind in {"human_check_threshold_relax", "human_check_threshold_tighten"}:
        action_kind = str(delta["action_kind"])
        magnitude = float(delta["magnitude"])
        new_thresh = dict(adaptive.human_check_threshold)
        # No prior entry = inherit from PersonaCore at the resolver's
        # read time; for the fold step we treat that as 0.5 (neutral
        # midpoint) so a single event has visible effect.
        current = new_thresh.get(action_kind, 0.5)
        signed = -1.0 if kind == "human_check_threshold_relax" else 1.0
        new_thresh[action_kind] = _clamp(current + signed * magnitude, 0.0, 1.0)
        return dataclasses.replace(adaptive, human_check_threshold=new_thresh)

    if kind == "drift_event":
        # Drift is an informational tighten signal.
        # The fold nudges ``risk_appetite_actual`` down by a severity-mapped
        # amount and records the reason in ``tendencies`` so operators
        # have a single dict-shaped surface for adaptive context the
        # numeric fields don't capture.
        severity = str(delta["severity"])
        nudge = {"low": 0.05, "medium": 0.10, "high": 0.20}.get(severity, 0.05)
        new_value = _clamp(adaptive.risk_appetite_actual - nudge, 0.0, risk_cap)
        new_tendencies = dict(adaptive.tendencies)
        # Append rather than overwrite: drift events are evidentiary,
        # so the chain matters. Trim to the last 8 entries to bound
        # state size (matches the default chain depth).
        history = list(new_tendencies.get("drift_history", ()))
        history.append({"severity": severity, "reason": str(delta.get("reason", ""))})
        new_tendencies["drift_history"] = history[-8:]
        return dataclasses.replace(
            adaptive,
            risk_appetite_actual=new_value,
            tendencies=new_tendencies,
        )

    # Unreachable: the Pydantic model rejects unknown ``kind`` values at
    # construction time. Defensive return keeps the resolver pure if a
    # future kind is added without updating the fold.
    return adaptive


def _gate_event(
    event: PersonaAdaptiveEvent,
    verifier: CauseChainVerifier,
) -> None:
    """Raise ``ResolverRejection`` on HR-4 or HR-6 violations.

    HR-4: events whose kind is in the signature-required set
    must carry an ``operator_signature``. The signature itself is
    checked by the chain verifier; this gate enforces presence only.
    HR-6: every event must verify the cause_id chain. The verifier is
    pluggable so callers can wire real Ed25519; the default permissive
    verifier accepts everything for unit tests of pure-fold behaviour.
    """
    if is_signature_required(event.kind) and not event.operator_signature:
        raise ResolverRejection(f"event kind={event.kind!r} requires operator_signature (HR-4)")
    if not verifier(event):
        raise ResolverRejection(
            f"event kind={event.kind!r} cause_id chain verification failed (HR-6)"
        )


def effective_persona(
    core: PersonaCore,
    events: Sequence[PersonaAdaptiveEvent] = (),
    *,
    verifier: CauseChainVerifier | None = None,
    frozen: bool = False,
) -> PersonaProfile:
    """Fold ``events`` over ``core`` and return the runtime read-model.

    Semantics:
      1. ``frozen=True`` returns
         ``PersonaProfile.from_core(core)`` and skips event processing
         entirely — gate, fold, and verifier are bypassed. Events stay
         in episodic.db; an unfreeze re-runs the fold.
      2. Gate every event up front via ``_gate_event`` (HR-4 + HR-6).
         Rejection is fail-closed: ``ResolverRejection`` aborts the fold.
      3. Skip events with ``applied=False`` (floor / rate-limit clamp).
      4. Apply the remaining events in input order to a fresh
         ``PersonaAdaptive``.
      5. Build a ``PersonaProfile`` from ``(core, adaptive)``.

    The fold is pure: same inputs → same output, no I/O, no time
    coupling. The latency budget (resolver p99 < 25 ms) is met by
    the fold being O(len(events)) over a window the rate limit
    keeps small.
    """
    from aeros.runtime.persona import PersonaProfile
    from aeros.runtime.persona_metrics import (
        get_registry,
        record_adaptive_state,
        time_resolver_fold,
    )

    if frozen:
        return PersonaProfile.from_core(core)

    verify = verifier or _accept_all
    cap = _risk_cap(core)

    registry = get_registry()
    adaptive = PersonaAdaptive()
    with time_resolver_fold():
        for event in events:
            try:
                _gate_event(event, verify)
            except ResolverRejection as exc:
                # HR-4 / HR-6 reasons are encoded in the message tail:
                # we extract a stable tag for the metric label so a
                # dashboard can split signature rejections from chain
                # verification failures.
                reason = "signature_missing" if "HR-4" in str(exc) else "chain_invalid"
                registry.inc_signature_rejection(reason)
                raise
            if not event.applied:
                continue
            adaptive = _apply_event(adaptive, event, cap)

    record_adaptive_state(adaptive)
    return PersonaProfile.from_core(core, adaptive)


def effective_persona_signed(
    core: PersonaCore,
    signed_events: Sequence[SignedPersonaEvent] = (),
    *,
    trusted_pubkeys: Container[str],
    max_depth: int | None = None,
    frozen: bool = False,
) -> PersonaProfile:
    """Resolver entry point for callers that already hold signed envelopes.

    Builds the cause-chain verifier from ``signed_events`` (via
    ``aeros.audit.make_chain_verifier``) and folds the events through
    :func:`effective_persona`. ``max_depth`` defaults to
    ``DEFAULT_MAX_CHAIN_DEPTH``. ``frozen`` is forwarded so the route
    handlers can wire the runtime-state freeze flag without rebuilding
    the verifier when frozen=True.

    ``trusted_pubkeys`` is a container of accepted hex-encoded Ed25519
    public keys for this host (typically
    ``set(load_trusted_pubkeys(~/.aeros/trusted_keys).keys())``). The
    parameter is required so the chain verifier rejects rows whose
    signer is not in the trusted set — HR-6 source-identity
    verification. Without it, a freshly-generated keypair could sign
    arbitrary adaptive deltas and the resolver would fold them.

    The route handlers and operator CLIs call this
    helper rather than constructing the verifier themselves, so HR-6
    enforcement — both signature-correctness and signer-trust —
    stays in one place.
    """
    from aeros.audit.chain import DEFAULT_MAX_CHAIN_DEPTH, make_chain_verifier

    if frozen:
        return effective_persona(core, (), frozen=True)
    depth = DEFAULT_MAX_CHAIN_DEPTH if max_depth is None else max_depth
    verifier = make_chain_verifier(
        list(signed_events),
        trusted_pubkeys=trusted_pubkeys,
        max_depth=depth,
    )
    events = [se.event for se in signed_events]
    return effective_persona(core, events, verifier=verifier)

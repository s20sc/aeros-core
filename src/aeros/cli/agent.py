"""``aeros agent`` CLI — operator-facing PersonaAdaptiveEvent review + signing.

Implements the operator review CLIs from the AEROS design. Three subcommands:

* ``aeros agent persona-events`` — read-only listing of the persona_adaptation
  audit chain in episodic.db. Pure log surface; works regardless of the
  freeze flag since it never invokes the resolver.
* ``aeros agent sign-event`` — operator-driven creation + Ed25519 signing of
  a single PersonaAdaptiveEvent, written to episodic.db with the same
  ``persona_adaptation`` payload schema the auto-emit path uses.
* ``aeros agent review`` — interactive: scroll recent decisions, pick one,
  declare a typed event against it, sign + persist. Surfaces any
  ``applied=False`` rows (safety-floor clamps) at the top as
  "needs review" items so the operator can counter-sign them.

Episodic.db is partitioned by ``identity_hash``. The CLI auto-discovers
when exactly one identity is present; pass ``--identity-hash`` for
multi-tenant or test setups.

Signing reuses the resident Ed25519 keypair under
``~/.aeros/keys/export_signing.key`` (the AEROS design — same key signs Layer 3
export bundles and persona_adaptation rows). Pass ``--generate-key`` on
first use to bootstrap one in place.
"""

from __future__ import annotations

import argparse
import json
import sqlite3
import sys
import uuid
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast

from aeros.audit.signer import (
    AuditSigner,
    EventSignature,
    verify_event,
)
from aeros.audit.trusted_keys import (
    DEFAULT_RESIDENT_KEY_PATH,
    DEFAULT_TRUSTED_KEYS_DIR,
    ensure_resident_keypair,
)
from aeros.runtime.episodic_db import EpisodicStore
from aeros.runtime.persona_emit import (
    PERSONA_ADAPTATION_KIND,
    _event_to_payload,
)
from aeros.runtime.persona_event import (
    SIGNATURE_REQUIRED_KINDS,
    EventKind,
    PersonaAdaptiveEvent,
    is_signature_required,
)
from aeros.runtime.persona_governance import (
    DEFAULT_RUNTIME_STATE_PATH,
    RuntimeStateFile,
)

_DEFAULT_EPISODIC_DB = Path("~/.aeros/episodic.db").expanduser()

EVENT_KINDS: tuple[EventKind, ...] = (
    "skill_confidence_decrease",
    "drift_event",
    "risk_appetite_calibration_tighten",
    "skill_confidence_increase",
    "human_check_threshold_relax",
    "risk_appetite_calibration_relax",
    "human_check_threshold_tighten",
)


# ---------------------------- shared helpers ---------------------------- #


def _utc_now() -> datetime:
    return datetime.now(tz=UTC)


def _episodic_db_path(args: argparse.Namespace) -> Path:
    raw = getattr(args, "episodic_db", None)
    return Path(raw).expanduser() if raw else _DEFAULT_EPISODIC_DB


def _signing_key_path(args: argparse.Namespace) -> Path:
    raw = getattr(args, "signing_key", None)
    return Path(raw).expanduser() if raw else DEFAULT_RESIDENT_KEY_PATH


def _trusted_keys_dir(args: argparse.Namespace) -> Path:
    raw = getattr(args, "trusted_keys_dir", None)
    return Path(raw).expanduser() if raw else DEFAULT_TRUSTED_KEYS_DIR


def _resolve_identity_hash(db_path: Path, requested: str | None) -> tuple[str | None, list[str]]:
    """Return (resolved_identity, all_identities_in_db).

    ``resolved_identity`` is None when the DB holds zero rows OR when more
    than one identity is present and the caller did not pass an explicit
    ``--identity-hash``. Callers print a helpful error in that case.
    """
    if not db_path.exists():
        return (requested, [])
    try:
        conn = sqlite3.connect(str(db_path))
    except sqlite3.DatabaseError:
        return (requested, [])
    try:
        try:
            rows = conn.execute("SELECT DISTINCT identity_hash FROM episodic").fetchall()
        except sqlite3.DatabaseError:
            return (requested, [])
    finally:
        conn.close()
    identities = [r[0] for r in rows if isinstance(r[0], str)]
    if requested:
        return (requested, identities)
    if len(identities) == 1:
        return (identities[0], identities)
    return (None, identities)


def _load_signer(args: argparse.Namespace) -> AuditSigner:
    """Load the resident keypair as an :class:`AuditSigner`.

    Honours ``--generate-key`` so the operator can bootstrap a fresh
    keypair on a clean host without having to drop down to ``aeros migrate
    export --generate-key`` first. The matching pubkey lands in
    ``--trusted-keys-dir`` so this host trusts its own signed events.
    """
    signing_key = _signing_key_path(args)
    trusted_keys = _trusted_keys_dir(args)
    priv_bytes, pub_bytes = ensure_resident_keypair(
        signing_key,
        trusted_keys_dir=trusted_keys,
        auto_generate=bool(getattr(args, "generate_key", False)),
    )
    return AuditSigner(private_key_bytes=priv_bytes, public_key_bytes=pub_bytes)


def _persist_signed_event(
    *,
    db_path: Path,
    identity_hash: str,
    event: PersonaAdaptiveEvent,
    signature: EventSignature,
    trigger: str,
    summary: str,
) -> None:
    """Write a signed PersonaAdaptiveEvent into episodic.db.

    Mirrors :func:`aeros.runtime.persona_emit.PersonaAdaptationEmitter._emit`'s
    payload shape so resolver / Layer 3 export / log readers see one schema
    regardless of which path produced the row.
    """
    payload: dict[str, Any] = {
        "event": _event_to_payload(event),
        "signature": signature.signature_hex,
        "signer_pubkey": signature.signer_pubkey_hex,
        "fingerprint": signature.fingerprint,
        "trigger": trigger,
    }
    store = EpisodicStore(db_path)
    try:
        store.append(
            identity_hash,
            timestamp=event.timestamp.isoformat(),
            kind=PERSONA_ADAPTATION_KIND,
            intent_id=None,
            summary=summary,
            payload=payload,
        )
    finally:
        store.close()
    from aeros.runtime.persona_metrics import get_registry

    get_registry().inc_adaptation_event(kind=event.kind, source="signed")


def _summarise_event(event: PersonaAdaptiveEvent, trigger: str) -> str:
    cap = event.capability or "-"
    if event.kind in {"skill_confidence_decrease", "skill_confidence_increase"}:
        mag = event.delta.get("magnitude")
        return f"operator-sign {event.kind} {cap} magnitude={mag} ({trigger})"
    if event.kind == "drift_event":
        sev = event.delta.get("severity")
        reason = event.delta.get("reason")
        return f"operator-sign drift_event severity={sev} reason={reason} ({trigger})"
    if event.kind in {
        "human_check_threshold_relax",
        "human_check_threshold_tighten",
    }:
        ak = event.delta.get("action_kind")
        mag = event.delta.get("magnitude")
        return f"operator-sign {event.kind} action={ak} magnitude={mag} ({trigger})"
    if event.kind in {
        "risk_appetite_calibration_tighten",
        "risk_appetite_calibration_relax",
    }:
        mag = event.delta.get("magnitude")
        return f"operator-sign {event.kind} magnitude={mag} ({trigger})"
    return f"operator-sign {event.kind} ({trigger})"


def _build_delta_from_args(args: argparse.Namespace) -> dict[str, Any]:
    """Assemble the per-kind delta dict from CLI flags.

    The PersonaAdaptiveEvent model itself enforces the per-kind shape
    so this helper just packs the flags into a dict and lets
    the model raise on missing / wrong fields.
    """
    delta: dict[str, Any] = {}
    if args.magnitude is not None:
        delta["magnitude"] = float(args.magnitude)
    if args.action_kind is not None:
        delta["action_kind"] = args.action_kind
    if args.severity is not None:
        delta["severity"] = args.severity
    if args.reason is not None:
        delta["reason"] = args.reason
    return delta


def _build_event_from_args(
    args: argparse.Namespace, *, signer_pubkey_hex: str
) -> PersonaAdaptiveEvent:
    """Construct an unsigned :class:`PersonaAdaptiveEvent` from CLI flags.

    The ``operator_signature`` placeholder uses the signer's pubkey hex so
    relax-direction kinds clear the resolver's HR-4 presence check; the
    real cryptographic signature lives alongside in the row payload.
    Pubkey doubles as the operator's identity claim — the resolver's
    chain verifier matches it against ``trusted_keys``.
    """
    cause_ids = list(args.cause_id or ())
    if not cause_ids:
        cause_ids = [f"operator:{uuid.uuid4()}"]
    delta = _build_delta_from_args(args)
    operator_signature = signer_pubkey_hex if is_signature_required(args.kind) else None
    return PersonaAdaptiveEvent(
        kind=args.kind,
        capability=args.capability,
        delta=delta,
        triggering_cause_ids=tuple(cause_ids),
        operator_signature=operator_signature,
        timestamp=_utc_now(),
    )


# ---------------------------- persona-events ---------------------------- #


def _load_persona_events(db_path: Path, identity_hash: str) -> list[dict[str, Any]]:
    """Return the per-row dicts for every persona_adaptation row.

    Each dict carries: timestamp, summary, event (as dict), signature,
    signer_pubkey, fingerprint, trigger, applied (from the inner event
    dict; mirrors what the resolver fold sees).
    """
    store = EpisodicStore(db_path)
    try:
        rows = store.by_kind(identity_hash, PERSONA_ADAPTATION_KIND)
    finally:
        store.close()
    out: list[dict[str, Any]] = []
    for ts, _kind, _intent_id, summary, payload in rows:
        if not isinstance(payload, dict):
            continue
        event_dict = payload.get("event")
        if not isinstance(event_dict, dict):
            continue
        out.append(
            {
                "timestamp": ts,
                "summary": summary,
                "event": event_dict,
                "signature": payload.get("signature"),
                "signer_pubkey": payload.get("signer_pubkey"),
                "fingerprint": payload.get("fingerprint"),
                "trigger": payload.get("trigger"),
                "applied": bool(event_dict.get("applied", True)),
            }
        )
    return out


def _format_event_row(row: dict[str, Any]) -> str:
    event = row["event"]
    kind = event.get("kind", "?")
    cap = event.get("capability") or "-"
    fp = row.get("fingerprint") or "-"
    tag = "applied" if row["applied"] else "NEEDS-REVIEW"
    return f"  [{tag:>14}] {row['timestamp']} kind={kind:<38} capability={cap:<32} fingerprint={fp}"


def cmd_persona_events(args: argparse.Namespace) -> int:
    """Implement ``aeros agent persona-events``.

    Read-only audit-log dump. Always lists ``applied=False`` rows separately
    so an operator running a daily review can grep for "NEEDS-REVIEW" lines
    without scanning the whole history.
    """
    db_path = _episodic_db_path(args)
    if not db_path.exists():
        print(f"error: episodic.db not found: {db_path}", file=sys.stderr)
        return 1
    identity, identities = _resolve_identity_hash(db_path, args.identity_hash)
    if identity is None:
        if not identities:
            print(
                f"error: episodic.db has no rows: {db_path}",
                file=sys.stderr,
            )
            return 1
        print(
            "error: episodic.db holds multiple identities; pass "
            "--identity-hash <hex>. Found: " + ", ".join(identities),
            file=sys.stderr,
        )
        return 1

    rows = _load_persona_events(db_path, identity)
    if args.kind:
        rows = [r for r in rows if r["event"].get("kind") == args.kind]
    if args.limit > 0:
        rows = rows[-args.limit :]

    if args.output == "json":
        print(json.dumps(rows, indent=2, sort_keys=True, default=str))
        return 0

    pending = [r for r in rows if not r["applied"]]
    applied = [r for r in rows if r["applied"]]
    print(f"persona_adaptation history ({len(rows)} row(s)) for identity {identity}")
    if pending:
        print(f"\nneeds-review ({len(pending)} row(s) — applied=False):")
        for r in pending:
            print(_format_event_row(r))
    print(f"\napplied ({len(applied)} row(s)):")
    for r in applied:
        print(_format_event_row(r))
    return 0


# ---------------------------- sign-event ---------------------------- #


def cmd_sign_event(args: argparse.Namespace) -> int:
    """Implement ``aeros agent sign-event``.

    Constructs a PersonaAdaptiveEvent from the CLI flags, signs it with
    the resident Ed25519 keypair, and writes the row into episodic.db
    using the same payload shape as the auto-emit path. Operators use
    this for relax-direction events (per the AEROS design, the only path that gets
    past the resolver's HR-4 gate) and for explicit
    ``human_check_threshold_tighten`` after an incident.
    """
    db_path = _episodic_db_path(args)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    identity, identities = _resolve_identity_hash(db_path, args.identity_hash)
    if identity is None:
        if not identities:
            if not args.identity_hash:
                print(
                    "error: episodic.db has no rows yet; pass --identity-hash <hex> "
                    "to declare which agent this event belongs to.",
                    file=sys.stderr,
                )
                return 1
            identity = args.identity_hash
        else:
            print(
                "error: episodic.db holds multiple identities; pass "
                "--identity-hash <hex>. Found: " + ", ".join(identities),
                file=sys.stderr,
            )
            return 1

    try:
        signer = _load_signer(args)
    except FileNotFoundError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    try:
        event = _build_event_from_args(args, signer_pubkey_hex=signer.public_key_hex)
    except ValueError as exc:
        # PersonaAdaptiveEvent's per-kind validators raise ValueError on
        # missing / out-of-range delta fields; surface the typed message
        # rather than a stack trace.
        print(f"error: invalid event: {exc}", file=sys.stderr)
        return 2

    signature = signer.sign(event)
    summary = _summarise_event(event, trigger=args.trigger)
    _persist_signed_event(
        db_path=db_path,
        identity_hash=identity,
        event=event,
        signature=signature,
        trigger=args.trigger,
        summary=summary,
    )
    print(
        f"signed: kind={event.kind} capability={event.capability or '-'} "
        f"fingerprint={signature.fingerprint}",
        file=sys.stderr,
    )
    return 0


# ---------------------------- review (interactive) ---------------------------- #


def _prompt_text(prompt: str, prompt_fn: Callable[[str], str]) -> str:
    return prompt_fn(prompt).strip()


def _prompt_choice(
    prompt: str,
    choices: list[str],
    prompt_fn: Callable[[str], str],
) -> str | None:
    """Prompt for a 1-based choice; return the picked value or None on cancel."""
    while True:
        for idx, choice in enumerate(choices, start=1):
            print(f"  {idx}. {choice}")
        raw = _prompt_text(prompt, prompt_fn)
        if not raw or raw.lower() in {"q", "quit", "cancel"}:
            return None
        try:
            n = int(raw)
        except ValueError:
            print(f"  not a number: {raw!r}; try again or 'q' to quit")
            continue
        if 1 <= n <= len(choices):
            return choices[n - 1]
        print(f"  out of range (1..{len(choices)}); try again or 'q' to quit")


def _prompt_delta(kind: str, prompt_fn: Callable[[str], str]) -> dict[str, Any] | None:
    """Per-kind interactive delta-builder. Returns None on cancel."""
    if kind in {
        "skill_confidence_decrease",
        "skill_confidence_increase",
        "risk_appetite_calibration_tighten",
        "risk_appetite_calibration_relax",
    }:
        raw = _prompt_text("magnitude (0, 0.5]: ", prompt_fn)
        if not raw:
            return None
        try:
            return {"magnitude": float(raw)}
        except ValueError:
            print(f"  not a number: {raw!r}")
            return None
    if kind in {"human_check_threshold_relax", "human_check_threshold_tighten"}:
        action_kind = _prompt_text("action_kind (e.g. grasp, navigate): ", prompt_fn)
        if not action_kind:
            return None
        raw = _prompt_text("magnitude (0, 0.5]: ", prompt_fn)
        if not raw:
            return None
        try:
            return {"action_kind": action_kind, "magnitude": float(raw)}
        except ValueError:
            print(f"  not a number: {raw!r}")
            return None
    if kind == "drift_event":
        severity = _prompt_choice("severity (pick): ", ["low", "medium", "high"], prompt_fn)
        if severity is None:
            return None
        reason = _prompt_text("reason (free-text): ", prompt_fn)
        if not reason:
            return None
        return {"severity": severity, "reason": reason}
    return None


def _recent_for_review(db_path: Path, identity_hash: str, n: int) -> list[tuple[str, str, str]]:
    """Return up to N most-recent rows as ``(timestamp, kind, summary)`` tuples.

    Used as the operator's "scroll through recent decisions" surface.
    Excludes persona_adaptation rows themselves so the operator is picking
    from the things that *trigger* an adaptation, not the adaptations.
    """
    store = EpisodicStore(db_path)
    try:
        rows = store.recent(identity_hash, n)
    finally:
        store.close()
    out: list[tuple[str, str, str]] = []
    for ts, kind, _intent_id, summary, _payload in rows:
        if kind == PERSONA_ADAPTATION_KIND:
            continue
        out.append((str(ts), str(kind), str(summary)))
    return out


def cmd_review(args: argparse.Namespace) -> int:
    """Implement ``aeros agent review`` — interactive operator entry point.

    Surfaces ``applied=False`` rows (safety-floor clamps) at the
    top so the operator can counter-sign them, then offers a
    "sign new event from a recent decision" flow that picks an episodic
    row, asks for kind + delta, signs, and persists. ``--non-interactive``
    skips the prompts and runs through one canned sign-event flow built
    from the same flags ``aeros agent sign-event`` accepts (used by the
    CLI smoke test in tests/cli/test_persona_review_cli.py and by
    headless / scripted operator tooling).
    """
    db_path = _episodic_db_path(args)
    if not db_path.exists() and not args.non_interactive:
        print(f"error: episodic.db not found: {db_path}", file=sys.stderr)
        return 1
    db_path.parent.mkdir(parents=True, exist_ok=True)
    identity, identities = _resolve_identity_hash(db_path, args.identity_hash)
    if identity is None:
        if not identities:
            if not args.identity_hash:
                print(
                    "error: episodic.db has no rows yet; pass --identity-hash <hex> "
                    "to declare which agent the operator is reviewing.",
                    file=sys.stderr,
                )
                return 1
            identity = args.identity_hash
        else:
            print(
                "error: episodic.db holds multiple identities; pass "
                "--identity-hash <hex>. Found: " + ", ".join(identities),
                file=sys.stderr,
            )
            return 1

    persona_rows = _load_persona_events(db_path, identity)
    pending = [r for r in persona_rows if not r["applied"]]
    if pending:
        print(f"NEEDS-REVIEW: {len(pending)} applied=False row(s) await operator action:")
        for r in pending:
            print(_format_event_row(r))
        print()

    if args.non_interactive:
        return _review_non_interactive(args, db_path=db_path, identity_hash=identity)

    return _review_interactive(args, db_path=db_path, identity_hash=identity, prompt_fn=input)


def _review_non_interactive(args: argparse.Namespace, *, db_path: Path, identity_hash: str) -> int:
    """Headless review path — same fields as ``aeros agent sign-event``.

    Lets the smoke test (and ops tooling) drive the full sign + persist
    pipeline without an stdin pump. Validates that ``--kind`` is set so a
    bare ``aeros agent review --non-interactive`` doesn't silently no-op.
    """
    if not args.kind:
        print(
            "error: --non-interactive requires --kind (and the per-kind delta flags)",
            file=sys.stderr,
        )
        return 2
    try:
        signer = _load_signer(args)
    except FileNotFoundError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    try:
        event = _build_event_from_args(args, signer_pubkey_hex=signer.public_key_hex)
    except ValueError as exc:
        print(f"error: invalid event: {exc}", file=sys.stderr)
        return 2
    signature = signer.sign(event)
    summary = _summarise_event(event, trigger=args.trigger)
    _persist_signed_event(
        db_path=db_path,
        identity_hash=identity_hash,
        event=event,
        signature=signature,
        trigger=args.trigger,
        summary=summary,
    )
    print(
        f"signed: kind={event.kind} capability={event.capability or '-'} "
        f"fingerprint={signature.fingerprint}",
        file=sys.stderr,
    )
    return 0


def _review_interactive(
    args: argparse.Namespace,
    *,
    db_path: Path,
    identity_hash: str,
    prompt_fn: Callable[[str], str],
) -> int:
    """Operator-driven sign + persist flow.

    Pulled into its own function so tests can drive it with a mock
    ``prompt_fn`` (``builtins.input`` by default) without spawning a
    subprocess. Returns 0 on a successful sign + persist; 1 on cancel /
    invalid input.
    """
    recent = _recent_for_review(db_path, identity_hash, args.recent)
    cause_ids: list[str]
    if recent:
        print(f"recent episodic rows ({len(recent)}):")
        choices = [f"{ts}  kind={kind:<14} {summary[:60]}" for ts, kind, summary in recent]
        picked = _prompt_choice("pick a row to anchor the event (or 'q'): ", choices, prompt_fn)
        if picked is None:
            print("review cancelled", file=sys.stderr)
            return 1
        idx = choices.index(picked)
        ts, kind, _summary = recent[idx]
        # cause_id: synthesise a "ep:<timestamp>:<kind>" identifier the
        # chain verifier treats as terminal (non-persona_adaptation
        # ancestor). Real cause-id wiring lands with the Layer 3
        # round-trip work; for now this keeps triggering_cause_ids
        # non-empty (HR-6 needs at least one element to verify against).
        cause_ids = [f"ep:{ts}:{kind}"]
    else:
        print("(no recent episodic rows; cause_id will be auto-synthesised)")
        cause_ids = [f"operator:{uuid.uuid4()}"]

    print("\nevent kind options:")
    picked_kind = _prompt_choice("pick kind (or 'q'): ", list(EVENT_KINDS), prompt_fn)
    if picked_kind is None:
        print("review cancelled", file=sys.stderr)
        return 1
    kind = picked_kind

    capability: str | None = None
    if kind in {"skill_confidence_decrease", "skill_confidence_increase"}:
        capability = _prompt_text("capability (e.g. manipulation.grasp): ", prompt_fn) or None
        if not capability:
            print("error: capability is required for skill_confidence_* kinds", file=sys.stderr)
            return 1
    else:
        cap_raw = _prompt_text("capability (optional, blank to skip): ", prompt_fn)
        capability = cap_raw or None

    delta = _prompt_delta(kind, prompt_fn)
    if delta is None:
        print("review cancelled (delta not provided)", file=sys.stderr)
        return 1

    try:
        signer = _load_signer(args)
    except FileNotFoundError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    operator_signature = signer.public_key_hex if kind in SIGNATURE_REQUIRED_KINDS else None
    try:
        event = PersonaAdaptiveEvent(
            kind=cast(EventKind, kind),
            capability=capability,
            delta=delta,
            triggering_cause_ids=tuple(cause_ids),
            operator_signature=operator_signature,
            timestamp=_utc_now(),
        )
    except ValueError as exc:
        print(f"error: invalid event: {exc}", file=sys.stderr)
        return 2

    signature = signer.sign(event)
    if not verify_event(
        event,
        signature_hex=signature.signature_hex,
        signer_pubkey_hex=signature.signer_pubkey_hex,
    ):
        # Belt-and-braces: the signer just produced this, so verify must
        # round-trip. Anything else means ``aeros.audit.signer`` is wrong
        # and the row should not be persisted.
        print("error: signature failed self-verify; aborting persist", file=sys.stderr)
        return 1

    summary = _summarise_event(event, trigger=args.trigger)
    _persist_signed_event(
        db_path=db_path,
        identity_hash=identity_hash,
        event=event,
        signature=signature,
        trigger=args.trigger,
        summary=summary,
    )
    print(
        f"signed: kind={event.kind} capability={event.capability or '-'} "
        f"fingerprint={signature.fingerprint}",
        file=sys.stderr,
    )
    return 0


# ---------------------------- freeze / unfreeze ---------------------------- #


def _runtime_state(args: argparse.Namespace) -> RuntimeStateFile:
    raw = getattr(args, "runtime_state", None)
    path = Path(raw).expanduser() if raw else DEFAULT_RUNTIME_STATE_PATH
    return RuntimeStateFile(path)


def cmd_freeze_persona(args: argparse.Namespace) -> int:
    """Implement ``aeros agent freeze-persona``.

    Sets the freeze flag in ``bridge/configs/runtime_state.json`` so the
    resolver returns ``effective_persona(core, [])`` regardless of what is
    in episodic.db. Events continue to be written by the auto-emit path
    (HR-2 audit chain unbroken); a subsequent ``aeros agent
    unfreeze-persona`` reapplies them through the normal fold.
    """
    from aeros.runtime.persona_metrics import get_registry

    state = _runtime_state(args)
    state.set_persona_freeze(True, identity_hash=args.identity_hash)
    scope = args.identity_hash or "default"
    get_registry().set_freeze_active(True, identity_hash=scope)
    print(
        f"persona freeze ENABLED for identity={scope} (state: {state.path})",
        file=sys.stderr,
    )
    return 0


def cmd_unfreeze_persona(args: argparse.Namespace) -> int:
    """Implement ``aeros agent unfreeze-persona``.

    Clears the freeze flag. The resolver immediately resumes folding the
    full episodic.db event log on the next ``effective_persona`` call, so
    any rows that were emitted while frozen reapply at once.
    """
    from aeros.runtime.persona_metrics import get_registry

    state = _runtime_state(args)
    state.set_persona_freeze(False, identity_hash=args.identity_hash)
    scope = args.identity_hash or "default"
    get_registry().set_freeze_active(False, identity_hash=scope)
    print(
        f"persona freeze DISABLED for identity={scope} (state: {state.path})",
        file=sys.stderr,
    )
    return 0


# ---------------------------- argparse wiring ---------------------------- #


def _add_db_args(p: argparse.ArgumentParser) -> None:
    p.add_argument(
        "--episodic-db",
        default=None,
        help="Override episodic.db path (default: ~/.aeros/episodic.db)",
    )
    p.add_argument(
        "--identity-hash",
        default=None,
        help="Filter to a single identity_hash (auto-detected when the DB holds exactly one)",
    )


def _add_key_args(p: argparse.ArgumentParser) -> None:
    p.add_argument(
        "--signing-key",
        default=None,
        help="Override Ed25519 signing key path (default: ~/.aeros/keys/export_signing.key)",
    )
    p.add_argument(
        "--trusted-keys-dir",
        default=None,
        help="Override trusted-keys dir for self-trust bootstrap (default: ~/.aeros/trusted_keys/)",
    )
    p.add_argument(
        "--generate-key",
        action="store_true",
        help="Generate a fresh Ed25519 signing key if one does not exist "
        "(also installs the matching pubkey into --trusted-keys-dir)",
    )


def _add_event_args(p: argparse.ArgumentParser) -> None:
    p.add_argument(
        "--kind",
        choices=EVENT_KINDS,
        default=None,
        help="Event kind (one of the 7 typed-event enum values)",
    )
    p.add_argument(
        "--capability",
        default=None,
        help="Capability namespace (required for skill_confidence_* kinds)",
    )
    p.add_argument(
        "--magnitude",
        type=float,
        default=None,
        help="Per-kind delta magnitude (skill / risk / human_check kinds)",
    )
    p.add_argument(
        "--action-kind",
        default=None,
        help="action_kind for human_check_threshold_* kinds (e.g. grasp)",
    )
    p.add_argument(
        "--severity",
        choices=("low", "medium", "high"),
        default=None,
        help="severity for drift_event",
    )
    p.add_argument(
        "--reason",
        default=None,
        help="free-text reason for drift_event",
    )
    p.add_argument(
        "--cause-id",
        action="append",
        default=None,
        help="triggering cause_id (repeatable); synthesised when omitted",
    )
    p.add_argument(
        "--trigger",
        default="operator_review",
        help="payload trigger label (default: operator_review)",
    )


def register_agent_commands(
    subparsers: argparse._SubParsersAction[Any],
) -> None:
    """Wire the ``aeros agent <subcommand>`` tree onto the top-level parser.

    Mirrors the pattern used by :func:`aeros.cli.migrate.register_migrate_commands`
    and :func:`aeros.cli.ecm.register_ecm_commands`: one parent parser, a
    ``required=True`` sub-subparser group, and ``set_defaults(func=...)``
    on each leaf.
    """
    agent_parser = subparsers.add_parser(
        "agent",
        help="Operator review CLIs for PersonaAdaptiveEvent rows "
        "(persona-events / sign-event / review)",
    )
    agent_sub = agent_parser.add_subparsers(dest="agent_command", required=True)

    pe = agent_sub.add_parser(
        "persona-events",
        help="List PersonaAdaptiveEvent rows from episodic.db",
    )
    _add_db_args(pe)
    pe.add_argument(
        "--kind",
        choices=EVENT_KINDS,
        default=None,
        help="Filter to a single event kind",
    )
    pe.add_argument(
        "--limit",
        type=int,
        default=50,
        help="Most-recent N rows (default: 50; pass 0 for unlimited)",
    )
    pe.add_argument(
        "--output",
        choices=("text", "json"),
        default="text",
        help="Output format (default: text)",
    )
    pe.set_defaults(func=cmd_persona_events)

    se = agent_sub.add_parser(
        "sign-event",
        help="Construct + Ed25519-sign a PersonaAdaptiveEvent and persist it into episodic.db",
    )
    _add_db_args(se)
    _add_key_args(se)
    _add_event_args(se)
    se.set_defaults(func=cmd_sign_event)

    rv = agent_sub.add_parser(
        "review",
        help="Interactive operator review: surfaces needs-review rows + "
        "lets you sign new events against recent decisions",
    )
    _add_db_args(rv)
    _add_key_args(rv)
    _add_event_args(rv)
    rv.add_argument(
        "--recent",
        type=int,
        default=20,
        help="How many recent episodic rows to scroll (default: 20)",
    )
    rv.add_argument(
        "--non-interactive",
        action="store_true",
        help="Skip prompts; sign one event from --kind + delta flags "
        "(headless / scripted operator tooling)",
    )
    rv.set_defaults(func=cmd_review)

    fp = agent_sub.add_parser(
        "freeze-persona",
        help="Disable the adaptive surface — resolver returns "
        "effective_persona(core, []) until unfreeze-persona is called",
    )
    fp.add_argument(
        "--runtime-state",
        default=None,
        help="Override runtime_state.json path (default: bridge/configs/runtime_state.json)",
    )
    fp.add_argument(
        "--identity-hash",
        default=None,
        help="Scope freeze to a specific identity_hash "
        "(default: 'default' key — applies host-wide)",
    )
    fp.set_defaults(func=cmd_freeze_persona)

    up = agent_sub.add_parser(
        "unfreeze-persona",
        help="Re-enable the adaptive surface; episodic events that landed "
        "during freeze immediately reapply on the next resolver call",
    )
    up.add_argument(
        "--runtime-state",
        default=None,
        help="Override runtime_state.json path (default: bridge/configs/runtime_state.json)",
    )
    up.add_argument(
        "--identity-hash",
        default=None,
        help="Scope unfreeze to a specific identity_hash (default: 'default' key)",
    )
    up.set_defaults(func=cmd_unfreeze_persona)

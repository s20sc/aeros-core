"""HR-1..HR-7 enforcement tests for the adaptive persona surface.

The seven hard rules from the AEROS design are the
load-bearing safety claims of the persona-adaptation work: any one of them slipping silently
turns adaptive persona from a calibration overlay into an identity
mutation channel. This file pins each rule with at least one
``test_HR_<n>_*`` test so a regression on any rule fails the suite by
name.

The tests reach across modules (resolver + emitter + governance + signer
+ chain verifier + Layer 3 bundle slot) on purpose — HR enforcement is
emergent behaviour of the components composed together, not of any one
in isolation.
"""

from __future__ import annotations

import argparse
import json
import sqlite3
import tarfile
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from aeros.audit.chain import (
    DEFAULT_MAX_CHAIN_DEPTH,
    SignedPersonaEvent,
    make_chain_verifier,
)
from aeros.audit.signer import AuditSigner, verify_event
from aeros.cli import migrate
from aeros.marketplace.signing import Keypair
from aeros.runtime.episodic_db import EpisodicStore
from aeros.runtime.persistent_agent import (
    IdentityManifest,
    PersistentAgent,
    hash_persona,
)
from aeros.runtime.persona import load_persona_core
from aeros.runtime.persona_adaptive import PersonaAdaptive
from aeros.runtime.persona_core import PersonaCore
from aeros.runtime.persona_emit import (
    PERSONA_ADAPTATION_KIND,
    PersonaAdaptationEmitter,
    _event_to_payload,
)
from aeros.runtime.persona_event import (
    AUTOMATIC_TIGHTEN_KINDS,
    RELAX_KINDS,
    SIGNATURE_REQUIRED_KINDS,
    PersonaAdaptiveEvent,
)
from aeros.runtime.persona_governance import (
    AGGREGATE_DAILY_LIMIT,
    AUTOMATIC_TIGHTEN_DAILY_LIMIT,
    OPERATOR_RELAX_DAILY_LIMIT,
    RuntimeStateFile,
    aggregate_count,
    circuit_breaker_active,
    evaluate_governance,
    kind_class_at_limit,
)
from aeros.runtime.persona_resolver import (
    ResolverRejection,
    effective_persona,
    effective_persona_signed,
)

_NOW = datetime(2026, 5, 4, 12, 0, 0, tzinfo=UTC)


# ---------------------------- helpers ---------------------------- #


def _agent(db_path: Path | None = None) -> PersistentAgent:
    manifest = IdentityManifest(
        system_prompt="t",
        env_policies_hash="e",
        policy_rules_hash="p",
        ecm_registry_hash="c",
        persona_hash="h",
    )
    return PersistentAgent(manifest, episodic_capacity=512, episodic_db=db_path)


def _signer() -> AuditSigner:
    kp = Keypair.generate()
    return AuditSigner(
        private_key_bytes=kp.private_key_bytes,
        public_key_bytes=kp.public_key_bytes,
    )


def _signed_envelope(
    signer: AuditSigner,
    *,
    kind: str = "skill_confidence_decrease",
    capability: str | None = "manipulation.grasp",
    delta: dict[str, object] | None = None,
    cause_ids: list[str] | None = None,
    operator_signature: str | None = None,
    timestamp: datetime = _NOW,
    cause_id: str | None = None,
    applied: bool = True,
) -> SignedPersonaEvent:
    """Produce a freshly-signed ``SignedPersonaEvent`` for chain-verifier tests."""
    if delta is None:
        if kind in {"skill_confidence_decrease", "skill_confidence_increase"}:
            delta = {"magnitude": 0.1}
        elif kind in {"risk_appetite_calibration_tighten", "risk_appetite_calibration_relax"}:
            delta = {"magnitude": 0.1}
            capability = None
        elif kind in {"human_check_threshold_relax", "human_check_threshold_tighten"}:
            delta = {"action_kind": "grasp", "magnitude": 0.1}
            capability = None
        elif kind == "drift_event":
            delta = {"severity": "low", "reason": "test"}
            capability = None
    event = PersonaAdaptiveEvent(
        kind=kind,
        capability=capability,
        delta=delta or {},
        triggering_cause_ids=cause_ids or ["c1"],
        operator_signature=operator_signature,
        timestamp=timestamp,
        applied=applied,
    )
    sig = signer.sign(event)
    return SignedPersonaEvent(
        cause_id=cause_id or f"row:{timestamp.isoformat()}:{kind}",
        event=event,
        signature_hex=sig.signature_hex,
        signer_pubkey_hex=sig.signer_pubkey_hex,
    )


def _row_to_event(payload: dict[str, object]) -> PersonaAdaptiveEvent:
    e = payload["event"]
    assert isinstance(e, dict)
    return PersonaAdaptiveEvent(**e)


# ============================================================= #
#  HR-1: PersonaAdaptive NOT in identity_hash                    #
# ============================================================= #


def test_HR_1_persona_adaptive_does_not_enter_identity_hash() -> None:
    """Identity hash is invariant under any adaptive overlay state.

    The hash input is ``PersonaCore.to_manifest_payload()`` only —
    folding events that move ``PersonaAdaptive`` arbitrarily must not
    bend the resulting persona_hash, and therefore not the identity_hash.
    """
    core = PersonaCore(name="x", risk_appetite="balanced")
    base_payload = core.to_manifest_payload()
    base_hash = hash_persona(base_payload)

    # Apply a sequence that drives the adaptive overlay through skill,
    # risk, and human-check axes.
    signer = _signer()
    signed = [
        _signed_envelope(signer, kind="skill_confidence_decrease"),
        _signed_envelope(signer, kind="drift_event"),
        _signed_envelope(
            signer,
            kind="human_check_threshold_tighten",
            operator_signature=signer.public_key_hex,
        ),
        _signed_envelope(
            signer,
            kind="risk_appetite_calibration_relax",
            operator_signature=signer.public_key_hex,
        ),
    ]
    profile = effective_persona_signed(core, signed, trusted_pubkeys={signer.public_key_hex})
    # The fold moved adaptive state somewhere — make sure that's true so
    # the invariance claim has substance.
    assert profile.adaptive != PersonaAdaptive()

    # Hash input is still the core payload; the resolver's read-model
    # delegates ``to_manifest_payload`` to PersonaCore. HR-1 holds.
    assert profile.to_manifest_payload() == base_payload
    assert hash_persona(profile.to_manifest_payload()) == base_hash


def test_HR_1_persona_profile_payload_excludes_overlay_fields() -> None:
    """Defensive: serialised payload contains zero adaptive surface fields."""
    core = PersonaCore(name="x", risk_appetite="aggressive")
    payload = core.to_manifest_payload()
    for forbidden in (
        "risk_appetite_actual",
        "skill_confidence",
        "human_check_threshold",
        "tendencies",
    ):
        assert forbidden not in payload, (
            f"identity-hash payload leaked adaptive field {forbidden!r}"
        )


# ============================================================= #
#  HR-2: every adaptation is a typed audit event                 #
# ============================================================= #


def test_HR_2_auto_emitted_event_is_typed_audit_row() -> None:
    """Auto-emit writes a ``persona_adaptation`` row with a typed event payload.

    Demonstrates the auto-emit path. The row's payload deserialises into
    a :class:`PersonaAdaptiveEvent`, so the adaptation is never a free-form
    note; the schema is enforced at write time.
    """
    em = PersonaAdaptationEmitter(_agent(), _signer(), failure_threshold=1)
    em.record_skill_failure("manipulation.grasp")
    rows = em._agent.episodic.by_kind(PERSONA_ADAPTATION_KIND)  # noqa: SLF001
    assert len(rows) == 1
    event = _row_to_event(rows[0].payload)
    assert event.kind == "skill_confidence_decrease"
    assert event.capability == "manipulation.grasp"


def test_HR_2_floor_clamped_event_is_still_a_typed_audit_row() -> None:
    """The floor-clamp rule (the AEROS design): ``applied=False`` rows still hit episodic.db.

    The audit chain must not have a hole when the safety floor clamps an
    auto-emit; the operator review queue surfaces these via
    ``aeros agent review``.
    """
    core = PersonaCore(name="x", risk_appetite="balanced")
    em = PersonaAdaptationEmitter(_agent(), _signer(), failure_threshold=1, persona_core=core)
    cap = "manipulation.grasp"
    # Drop confidence to the floor. The 10th emit hits the floor →
    # applied=False row written.
    for _ in range(10):
        em.record_skill_failure(cap)
    rows = em._agent.episodic.by_kind(PERSONA_ADAPTATION_KIND)  # noqa: SLF001
    last_event = _row_to_event(rows[-1].payload)
    assert last_event.applied is False
    assert rows[-1].payload["governance_reason"] == "floor"
    assert _row_to_event(rows[-1].payload).kind == "skill_confidence_decrease"


def test_HR_2_circuit_breaker_notification_is_typed_audit_row() -> None:
    """Aggregate breaker emits a synthetic ``drift_event`` operator notification.

    Even a meta-event (the breaker's own warning to the operator) is a
    typed adaptation row, so audit-log readers see the breaker fire
    without special-casing the row's shape.
    """
    core = PersonaCore(name="x", risk_appetite="balanced")
    em = PersonaAdaptationEmitter(_agent(), _signer(), failure_threshold=1, persona_core=core)
    for i in range(50):
        em.record_skill_failure(f"cap_{i:03d}")
    for i in range(50):
        em.record_drift_event(reason=f"d{i}", severity="medium")
    rows = em._agent.episodic.by_kind(PERSONA_ADAPTATION_KIND)  # noqa: SLF001
    notes = [
        r
        for r in rows
        if isinstance(r.payload, dict) and r.payload.get("trigger") == "rate_limit_circuit_breaker"
    ]
    assert notes, "circuit-breaker notification was not written"
    note_event = _row_to_event(notes[0].payload)
    assert note_event.kind == "drift_event"


# ============================================================= #
#  HR-3: PersonaAdaptive in Layer 3 bundle                       #
# ============================================================= #


_PERSONA_YAML = (
    "persona:\n"
    "  name: hr3\n"
    "  risk_appetite: balanced\n"
    "  human_check: on_high_risk\n"
    "  value_ordering: human_first\n"
    "  verbosity: balanced\n"
    "  accept_unsoaked_ecm: false\n"
    "  min_ecm_soak_days: 7\n"
)


def _write_bridge_configs(bridge_dir: Path) -> None:
    cfg = bridge_dir / "configs"
    cfg.mkdir(parents=True, exist_ok=True)
    (cfg / "persona.yaml").write_text(_PERSONA_YAML, encoding="utf-8")
    (cfg / "env_policies.yaml").write_text(
        "default_environment: sim_relaxed\n"
        "environments:\n"
        "  sim_relaxed:\n"
        "    description: hr\n"
        "    max_speed_mult: 1.0\n"
        "    max_force_mult: 1.0\n"
        "    approval_required: false\n"
        "    max_retries: 3\n"
        "    watcher_sensitivity: 0.5\n"
        "    forbidden_zones: []\n",
        encoding="utf-8",
    )
    (cfg / "policy.yaml").write_text(
        "policies:\n  - name: deny_restricted\n    when: { zone: restricted }\n    action: deny\n",
        encoding="utf-8",
    )
    contracts = cfg / "contracts"
    contracts.mkdir(exist_ok=True)
    (contracts / "grasp.json").write_text(
        json.dumps(
            {
                "capability": "manipulation.grasp",
                "ecm_name": "TestECM",
                "contract_version": "1.0.0",
            }
        ),
        encoding="utf-8",
    )


def _seed_db(db_path: Path) -> None:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path))
    try:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS episodic (
                id            INTEGER PRIMARY KEY AUTOINCREMENT,
                identity_hash TEXT    NOT NULL,
                timestamp     TEXT    NOT NULL,
                kind          TEXT    NOT NULL,
                intent_id     TEXT,
                summary       TEXT    NOT NULL,
                payload_json  TEXT    NOT NULL DEFAULT '{}'
            );
            CREATE INDEX IF NOT EXISTS idx_episodic_lookup
                ON episodic (identity_hash, timestamp DESC);
            CREATE INDEX IF NOT EXISTS idx_episodic_kind
                ON episodic (identity_hash, kind, timestamp DESC);
            """
        )
        conn.execute("PRAGMA journal_mode=WAL")
        conn.commit()
    finally:
        conn.close()


def _export_ns(**kwargs: object) -> argparse.Namespace:
    defaults = {
        "output": None,
        "bridge_dir": None,
        "episodic_db": None,
        "signing_key": None,
        "trusted_keys_dir": None,
        "generate_key": True,
        "signer_name": None,
        "runtime_version": None,
        "expected_identity_hash": None,
    }
    defaults.update(kwargs)
    return argparse.Namespace(**defaults)


def _import_ns(**kwargs: object) -> argparse.Namespace:
    defaults = {
        "bundle": None,
        "target": None,
        "trusted_keys_dir": None,
        "migrate": False,
    }
    defaults.update(kwargs)
    return argparse.Namespace(**defaults)


def test_HR_3_layer3_bundle_carries_persona_adaptive_slot(tmp_path: Path) -> None:
    """Layer 3 export bundle contains a ``persona_adaptive.json`` slot.

    The persona-split refactor wrote a null-safe payload; the persona-adaptation
    work carries the four fields from the AEROS design. The slot is in :data:`migrate.SIGNATURE_FILES` so
    tampering with it after sign-time invalidates the bundle (HR-3 +
    HR-6 belt-and-braces).
    """
    bridge_a = tmp_path / "bridge-a"
    bridge_a.mkdir()
    _write_bridge_configs(bridge_a)
    _seed_db(tmp_path / "data" / "episodic.db")

    bundle = tmp_path / "out.aer"
    rc = migrate.cmd_export(
        _export_ns(
            output=str(bundle),
            bridge_dir=str(bridge_a),
            episodic_db=str(tmp_path / "data" / "episodic.db"),
            signing_key=str(tmp_path / "keys" / "k"),
            trusted_keys_dir=str(tmp_path / "trusted_keys"),
        )
    )
    assert rc == 0

    with tarfile.open(bundle, "r:gz") as tf:
        names = sorted(m.name for m in tf.getmembers())
        member = tf.extractfile("persona_adaptive.json")
        assert member is not None
        payload = json.loads(member.read().decode("utf-8"))

    assert "persona_adaptive.json" in names
    assert "persona_adaptive.json" in migrate.SIGNATURE_FILES
    # Payload shape pins the four fields from the AEROS design.
    for required in (
        "schema_version",
        "risk_appetite_actual",
        "skill_confidence",
        "human_check_threshold",
        "tendencies",
    ):
        assert required in payload, f"persona_adaptive.json missing {required}"


# ============================================================= #
#  HR-4: every update gates through governance                   #
# ============================================================= #


@pytest.mark.parametrize("relax_kind", sorted(RELAX_KINDS))
def test_HR_4_resolver_rejects_unsigned_relax_event(relax_kind: str) -> None:
    """Resolver rejects relax-direction events without an operator signature."""
    core = PersonaCore()
    bad = PersonaAdaptiveEvent(
        kind=relax_kind,
        capability=("manipulation.grasp" if relax_kind == "skill_confidence_increase" else None),
        delta=(
            {"magnitude": 0.1}
            if relax_kind != "human_check_threshold_relax"
            else {"action_kind": "grasp", "magnitude": 0.1}
        ),
        triggering_cause_ids=["c1"],
        operator_signature=None,
        timestamp=_NOW,
    )
    with pytest.raises(ResolverRejection):
        effective_persona(core, [bad])


def test_HR_4_human_check_threshold_tighten_requires_signature() -> None:
    """Tighten on human_check is in :data:`SIGNATURE_REQUIRED_KINDS`.

    The only "tighten direction" kind that requires a signature: it is
    conventionally a deliberate operator action after an incident, not
    a runtime auto-emit.
    """
    assert "human_check_threshold_tighten" in SIGNATURE_REQUIRED_KINDS
    core = PersonaCore()
    bad = PersonaAdaptiveEvent(
        kind="human_check_threshold_tighten",
        capability=None,
        delta={"action_kind": "grasp", "magnitude": 0.1},
        triggering_cause_ids=["c1"],
        operator_signature=None,
        timestamp=_NOW,
    )
    with pytest.raises(ResolverRejection):
        effective_persona(core, [bad])


def test_HR_4_auto_emit_only_produces_tighten_kinds() -> None:
    """The emitter cannot auto-emit a relax-direction event.

    The internal ``_emit`` raises if asked, and there is no public path
    that calls it with a relax kind. Pin both the constants and the
    runtime guard so a future emitter helper can't slip a relax kind
    through.
    """
    em = PersonaAdaptationEmitter(_agent(), _signer(), failure_threshold=1)
    bad = PersonaAdaptiveEvent(
        kind="skill_confidence_increase",
        capability="manipulation.grasp",
        delta={"magnitude": 0.1},
        triggering_cause_ids=["c1"],
        operator_signature="sig:x",
        timestamp=_NOW,
    )
    with pytest.raises(ValueError):
        em._emit(bad, trigger="bogus")  # noqa: SLF001
    # Constants pin the policy: AUTOMATIC ⊆ tighten kinds, all RELAX
    # require signature.
    for kind in AUTOMATIC_TIGHTEN_KINDS:
        assert kind not in RELAX_KINDS
    for kind in RELAX_KINDS:
        assert kind in SIGNATURE_REQUIRED_KINDS


def test_HR_4_signed_relax_event_is_accepted() -> None:
    """Counterpart to the rejection test: a signed relax event folds normally."""
    core = PersonaCore(name="x", risk_appetite="balanced")
    signer = _signer()
    signed = [
        _signed_envelope(
            signer,
            kind="skill_confidence_increase",
            operator_signature=signer.public_key_hex,
        )
    ]
    profile = effective_persona_signed(core, signed, trusted_pubkeys={signer.public_key_hex})
    assert profile.adaptive.skill_confidence == {"manipulation.grasp": pytest.approx(1.0)}


# ============================================================= #
#  HR-5: freeze can disable adaptive surface                     #
# ============================================================= #


def test_HR_5_resolver_returns_core_only_when_frozen() -> None:
    """``effective_persona(core, events, frozen=True) == effective_persona(core, [])``."""
    core = PersonaCore(name="x", risk_appetite="balanced")
    signer = _signer()
    signed = [
        _signed_envelope(signer, kind="skill_confidence_decrease"),
        _signed_envelope(signer, kind="drift_event"),
    ]
    events = [s.event for s in signed]
    frozen = effective_persona(core, events, frozen=True)
    drifted = effective_persona_signed(core, signed, trusted_pubkeys={signer.public_key_hex})
    assert frozen.adaptive == PersonaAdaptive()
    assert drifted.adaptive != PersonaAdaptive()
    assert frozen == effective_persona(core, ())


def test_HR_5_runtime_state_round_trip_preserves_freeze_flag(tmp_path: Path) -> None:
    """Setting + reading the freeze flag survives a fresh ``RuntimeStateFile``."""
    p = tmp_path / "runtime_state.json"
    rs = RuntimeStateFile(p)
    assert rs.is_persona_frozen() is False
    rs.set_persona_freeze(True)
    rs2 = RuntimeStateFile(p)  # fresh instance, same path
    assert rs2.is_persona_frozen() is True


def test_HR_5_unfreeze_replays_events_through_resolver() -> None:
    """Events written under freeze re-fold once the flag clears.

    HR-5's round-trip claim: episodic.db is the source of truth; the
    freeze flag only changes whether the resolver consumes it.
    """
    core = PersonaCore(name="x", risk_appetite="balanced")
    signer = _signer()
    signed = [
        _signed_envelope(signer, kind="skill_confidence_decrease"),
        _signed_envelope(
            signer,
            kind="skill_confidence_decrease",
            cause_id="row:b",
            timestamp=_NOW + timedelta(seconds=1),
        ),
    ]
    while_frozen = effective_persona(core, [s.event for s in signed], frozen=True)
    after_thaw = effective_persona_signed(core, signed, trusted_pubkeys={signer.public_key_hex})
    assert while_frozen.adaptive == PersonaAdaptive()
    # Two same-kind events on grasp drop confidence by 0.1 twice → 0.8.
    assert after_thaw.adaptive.skill_confidence == {"manipulation.grasp": pytest.approx(0.8)}


# ============================================================= #
#  HR-6: source identity verified on each event                  #
# ============================================================= #


def test_HR_6_resolver_rejects_when_chain_verifier_returns_false() -> None:
    """Resolver rejects events whose ``CauseChainVerifier`` returns False."""
    core = PersonaCore()
    signer = _signer()
    sig_required = _signed_envelope(
        signer,
        kind="skill_confidence_increase",
        operator_signature=signer.public_key_hex,
    )
    with pytest.raises(ResolverRejection):
        effective_persona(core, [sig_required.event], verifier=lambda _e: False)


def test_HR_6_chain_verifier_rejects_tampered_signature() -> None:
    """A row whose signature does not match the on-disk event is rejected.

    Mutating any field that ``canonical_event_payload`` covers — kind,
    capability, delta, triggering_cause_ids, timestamp, schema_version,
    or applied — invalidates the signature, so the verifier returns
    False and the resolver fold rejects.
    """
    signer = _signer()
    pristine = _signed_envelope(signer)
    forged_event = pristine.event.model_copy(update={"delta": {"magnitude": 0.49}})
    forged = SignedPersonaEvent(
        cause_id=pristine.cause_id,
        event=forged_event,
        signature_hex=pristine.signature_hex,
        signer_pubkey_hex=pristine.signer_pubkey_hex,
    )
    verifier = make_chain_verifier([forged], trusted_pubkeys={signer.public_key_hex})
    assert verifier(forged_event) is False


def test_HR_6_chain_verifier_rejects_unknown_envelope() -> None:
    """An event not present in ``signed_events`` is rejected (fail-closed)."""
    signer = _signer()
    in_chain = _signed_envelope(signer)
    out_of_chain = PersonaAdaptiveEvent(
        kind="skill_confidence_decrease",
        capability="manipulation.grasp",
        delta={"magnitude": 0.1},
        triggering_cause_ids=["c1"],
        operator_signature=None,
        timestamp=_NOW + timedelta(minutes=10),
    )
    verifier = make_chain_verifier([in_chain], trusted_pubkeys={signer.public_key_hex})
    assert verifier(out_of_chain) is False


def test_HR_6_chain_verifier_walks_cause_id_chain() -> None:
    """Parent envelope must verify too; one bad ancestor invalidates the head.

    Cause-id chain depth ≤ ``DEFAULT_MAX_CHAIN_DEPTH`` (the AEROS design). The
    head verifies its own signature plus every persona-adaptation
    ancestor reachable through ``triggering_cause_ids``.
    """
    signer = _signer()
    # Build a valid parent.
    parent = _signed_envelope(signer, cause_id="parent")
    # Child references the parent in cause_ids.
    child_event = PersonaAdaptiveEvent(
        kind="skill_confidence_decrease",
        capability="manipulation.grasp",
        delta={"magnitude": 0.1},
        triggering_cause_ids=["parent"],
        timestamp=_NOW + timedelta(seconds=1),
    )
    sig = signer.sign(child_event)
    child = SignedPersonaEvent(
        cause_id="child",
        event=child_event,
        signature_hex=sig.signature_hex,
        signer_pubkey_hex=sig.signer_pubkey_hex,
    )
    # Verifier walks both — passes for valid chain.
    trusted = {signer.public_key_hex}
    verifier_ok = make_chain_verifier([parent, child], trusted_pubkeys=trusted)
    assert verifier_ok(child_event) is True

    # Replace the parent with a tampered envelope whose signature no
    # longer matches its event payload. The head's own signature is
    # still good, but the verifier descends into the parent and rejects.
    bad_parent_event = parent.event.model_copy(update={"delta": {"magnitude": 0.49}})
    bad_parent = SignedPersonaEvent(
        cause_id="parent",
        event=bad_parent_event,
        signature_hex=parent.signature_hex,
        signer_pubkey_hex=parent.signer_pubkey_hex,
    )
    verifier_bad = make_chain_verifier([bad_parent, child], trusted_pubkeys=trusted)
    assert verifier_bad(child_event) is False


def test_HR_6_chain_verifier_rejects_untrusted_signer() -> None:
    """A row signed by a key outside ``trusted_pubkeys`` is rejected.

    Without the trusted-keys gate, anyone with episodic.db write access
    could fabricate a fresh keypair, sign whatever adaptive delta they
    want, embed the pubkey in the row, and the resolver would fold it
    as legitimate. HR-6 source-identity verification closes that hole
    by gating the chain verifier on a host-supplied trusted-keys set.
    """
    # Keypair-A signs the row. Keypair-B is the host's trusted resident
    # key; A is NOT in B's trusted_keys/ directory.
    untrusted_signer = _signer()
    trusted_signer = _signer()
    forbidden = _signed_envelope(untrusted_signer)
    verifier = make_chain_verifier([forbidden], trusted_pubkeys={trusted_signer.public_key_hex})
    assert verifier(forbidden.event) is False, "row signed by an untrusted key must not fold (HR-6)"

    # Counterpart: same envelope folds normally when the signer is added
    # to the trusted set.
    verifier_trusted = make_chain_verifier(
        [forbidden], trusted_pubkeys={untrusted_signer.public_key_hex}
    )
    assert verifier_trusted(forbidden.event) is True


def test_HR_6_resolver_rejects_chain_signed_by_untrusted_key() -> None:
    """End-to-end via :func:`effective_persona_signed`: HR-6 trust gate fires."""
    core = PersonaCore(name="x", risk_appetite="balanced")
    untrusted_signer = _signer()
    trusted_signer = _signer()
    signed = [_signed_envelope(untrusted_signer)]
    with pytest.raises(ResolverRejection):
        effective_persona_signed(core, signed, trusted_pubkeys={trusted_signer.public_key_hex})


def test_HR_6_chain_depth_bounded_by_default() -> None:
    """Chain deeper than the default cap of ``8`` is rejected (the AEROS design)."""
    assert DEFAULT_MAX_CHAIN_DEPTH == 8
    signer = _signer()
    chain: list[SignedPersonaEvent] = []
    last_cause_id: list[str] = []
    for i in range(DEFAULT_MAX_CHAIN_DEPTH + 5):
        event = PersonaAdaptiveEvent(
            kind="skill_confidence_decrease",
            capability="manipulation.grasp",
            delta={"magnitude": 0.05},
            triggering_cause_ids=last_cause_id or ["root"],
            timestamp=_NOW + timedelta(seconds=i),
        )
        sig = signer.sign(event)
        env = SignedPersonaEvent(
            cause_id=f"row:{i}",
            event=event,
            signature_hex=sig.signature_hex,
            signer_pubkey_hex=sig.signer_pubkey_hex,
        )
        chain.append(env)
        last_cause_id = [env.cause_id]
    head = chain[-1]
    verifier = make_chain_verifier(
        chain,
        trusted_pubkeys={signer.public_key_hex},
        max_depth=DEFAULT_MAX_CHAIN_DEPTH,
    )
    assert verifier(head.event) is False


# ============================================================= #
#  HR-7: rate limiting                                           #
# ============================================================= #


def test_HR_7_per_kind_ceiling_clamps_at_50_auto_tighten() -> None:
    """50/day cap on automatic-tighten emits; the 51st lands ``applied=False``."""
    core = PersonaCore(name="x", risk_appetite="balanced")
    em = PersonaAdaptationEmitter(_agent(), _signer(), failure_threshold=1, persona_core=core)
    for i in range(AUTOMATIC_TIGHTEN_DAILY_LIMIT):
        em.record_skill_failure(f"cap_{i:03d}")
    em.record_skill_failure("cap_overflow")
    rows = em._agent.episodic.by_kind(PERSONA_ADAPTATION_KIND)  # noqa: SLF001
    last = _row_to_event(rows[-1].payload)
    assert last.applied is False
    assert rows[-1].payload["governance_reason"] == "rate_limit"


def test_HR_7_aggregate_breaker_clamps_after_100_events() -> None:
    """100/day aggregate breaker — every event past the threshold lands clamped."""
    core = PersonaCore(name="x", risk_appetite="balanced")
    em = PersonaAdaptationEmitter(_agent(), _signer(), failure_threshold=1, persona_core=core)
    for i in range(50):
        em.record_skill_failure(f"cap_{i:03d}")
    for i in range(50):
        em.record_drift_event(reason=f"d{i}", severity="medium")

    pre_count = len(em._agent.episodic.by_kind(PERSONA_ADAPTATION_KIND))  # noqa: SLF001
    em.record_skill_failure("post_breaker")
    rows = em._agent.episodic.by_kind(PERSONA_ADAPTATION_KIND)  # noqa: SLF001
    new_rows = rows[pre_count:]
    assert new_rows
    for r in new_rows:
        assert _row_to_event(r.payload).applied is False
        assert r.payload["governance_reason"] == "circuit_breaker"


def test_HR_7_pure_decision_helpers_match_constants() -> None:
    """``evaluate_governance`` honours the per-kind ceiling and aggregate cap."""
    base = _NOW
    # Per-kind class limit, automatic_tighten = 50.
    auto_prior = [
        PersonaAdaptiveEvent(
            kind="skill_confidence_decrease",
            capability=f"c{i}",
            delta={"magnitude": 0.05},
            triggering_cause_ids=["x"],
            timestamp=base - timedelta(minutes=i),
        )
        for i in range(AUTOMATIC_TIGHTEN_DAILY_LIMIT)
    ]
    new_event = PersonaAdaptiveEvent(
        kind="skill_confidence_decrease",
        capability="c-new",
        delta={"magnitude": 0.05},
        triggering_cause_ids=["x"],
        timestamp=base,
    )
    evaluated, reason = evaluate_governance(
        new_event,
        prior_events=auto_prior,
        current_adaptive=PersonaAdaptive(),
        risk_appetite_cap=0.7,
        now=base,
    )
    assert reason == "rate_limit"
    assert evaluated.applied is False
    assert kind_class_at_limit("skill_confidence_decrease", auto_prior, base) is True

    # Aggregate threshold, all kinds = 100.
    agg_prior = auto_prior + [
        PersonaAdaptiveEvent(
            kind="drift_event",
            capability=None,
            delta={"severity": "low", "reason": "x"},
            triggering_cause_ids=["c"],
            timestamp=base - timedelta(seconds=i),
        )
        for i in range(AGGREGATE_DAILY_LIMIT - len(auto_prior))
    ]
    assert aggregate_count(agg_prior, base) == AGGREGATE_DAILY_LIMIT
    assert circuit_breaker_active(agg_prior, base) is True
    evaluated, reason = evaluate_governance(
        new_event,
        prior_events=agg_prior,
        current_adaptive=PersonaAdaptive(),
        risk_appetite_cap=0.7,
        now=base,
    )
    assert reason == "circuit_breaker"
    assert evaluated.applied is False


def test_HR_7_relax_class_limit_is_independent_from_tighten() -> None:
    """``operator_relax`` daily ceiling is 10 — checked independently of tighten."""
    base = _NOW
    relax_prior = [
        PersonaAdaptiveEvent(
            kind="skill_confidence_increase",
            capability="manipulation.grasp",
            delta={"magnitude": 0.05},
            triggering_cause_ids=["x"],
            operator_signature="sig:x",
            timestamp=base - timedelta(minutes=i),
        )
        for i in range(OPERATOR_RELAX_DAILY_LIMIT)
    ]
    new_relax = PersonaAdaptiveEvent(
        kind="skill_confidence_increase",
        capability="manipulation.grasp",
        delta={"magnitude": 0.05},
        triggering_cause_ids=["x"],
        operator_signature="sig:x",
        timestamp=base,
    )
    evaluated, reason = evaluate_governance(
        new_relax,
        prior_events=relax_prior,
        current_adaptive=PersonaAdaptive(),
        risk_appetite_cap=0.7,
        now=base,
    )
    assert reason == "rate_limit"
    assert evaluated.applied is False

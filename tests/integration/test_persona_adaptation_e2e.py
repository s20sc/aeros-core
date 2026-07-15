"""Layer 3 round-trip e2e: bridge A → 100 signed events → bundle → bridge B
import → signature verify → resolver byte-equal ``effective_persona``.

Capstone of the persona-adaptation work (the AEROS design). Promotes the empty-bundle parity test in
``tests/runtime/test_persona_split_layer3_roundtrip.py`` to the full
typed-event surface: source bridge persists N signed adaptation events,
exports the bundle, the destination bridge imports it, and the resolver
fold reproduces the source's adaptive state from the imported episodic.db
rows alone.

The chain verifier is exercised on every imported row, so a
broken signature, a missing pubkey trust, or a tampered payload all fail
the e2e here rather than at the resolver's first downstream caller.

Governance machinery (rate limit / safety floor) is tested separately in
``tests/runtime/test_persona_governance.py``; this test bypasses it by
signing rows directly so 100 events all land applied=True and the
byte-equal claim has substance to compare.
"""

from __future__ import annotations

import argparse
import json
import sqlite3
import tarfile
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from aeros.audit.chain import SignedPersonaEvent, make_chain_verifier
from aeros.audit.signer import AuditSigner, verify_event
from aeros.cli import migrate
from aeros.marketplace.signing import Keypair
from aeros.runtime.episodic_db import EpisodicStore
from aeros.runtime.persistent_agent import IdentityManifest, hash_persona
from aeros.runtime.persona import load_persona_core
from aeros.runtime.persona_emit import (
    PERSONA_ADAPTATION_KIND,
    _event_to_payload,
)
from aeros.runtime.persona_event import PersonaAdaptiveEvent
from aeros.runtime.persona_resolver import effective_persona

# ---------------------------- bridge fixture ---------------------------- #


_DEFAULT_PERSONA_YAML = (
    "persona:\n"
    "  name: e2e\n"
    "  risk_appetite: balanced\n"
    "  human_check: on_high_risk\n"
    "  value_ordering: human_first\n"
    "  verbosity: balanced\n"
    "  accept_unsoaked_ecm: false\n"
    "  min_ecm_soak_days: 7\n"
    "  tags: [e2e]\n"
)


def _write_bridge_configs(bridge_dir: Path) -> None:
    cfg = bridge_dir / "configs"
    cfg.mkdir(parents=True, exist_ok=True)
    (cfg / "persona.yaml").write_text(_DEFAULT_PERSONA_YAML, encoding="utf-8")
    (cfg / "env_policies.yaml").write_text(
        "default_environment: sim_relaxed\n"
        "environments:\n"
        "  sim_relaxed:\n"
        "    description: e2e\n"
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


def _seed_minimal_db(db_path: Path, identity_hash: str) -> None:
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
        conn.execute(
            "INSERT INTO episodic (identity_hash, timestamp, kind, summary) VALUES (?, ?, ?, ?)",
            (identity_hash, "2026-05-03T00:00:00Z", "intent", "seed"),
        )
        conn.commit()
    finally:
        conn.close()


def _persona_hash_from_yaml(persona_yaml: Path) -> str:
    return hash_persona(load_persona_core(persona_yaml).to_manifest_payload())


def _identity_hash_for(persona_yaml: Path) -> str:
    """Same shape ``cmd_export`` reconstructs in ``_recompute_manifest_from_bundle``.

    The non-persona fields are placeholders; only ``persona_hash`` matters
    for the round-trip parity check.
    """
    manifest = IdentityManifest(
        system_prompt="aeros-bridge governance v0.5",
        env_policies_hash="env_h",
        policy_rules_hash="pol_h",
        ecm_registry_hash="ecm_h",
        persona_hash=_persona_hash_from_yaml(persona_yaml),
    )
    return manifest.identity_hash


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


@pytest.fixture
def e2e_paths(tmp_path: Path) -> dict[str, Path]:
    bridge_a = tmp_path / "bridge-a"
    bridge_b = tmp_path / "bridge-b"
    bridge_a.mkdir()
    bridge_b.mkdir()
    _write_bridge_configs(bridge_a)

    episodic_db = tmp_path / "data" / "episodic.db"
    identity_hash = _identity_hash_for(bridge_a / "configs" / "persona.yaml")
    _seed_minimal_db(episodic_db, identity_hash)

    return {
        "bridge_a": bridge_a,
        "bridge_b": bridge_b,
        "episodic_db": episodic_db,
        "identity_hash": Path(identity_hash),
        "signing_key": tmp_path / "keys" / "export_signing.key",
        "trusted_keys_dir": tmp_path / "trusted_keys",
        "bundle": tmp_path / "out" / "bundle.aer",
        "imported_db": bridge_b / "episodic.db",
    }


# ---------------------------- signed-row helper ---------------------------- #


def _new_signer() -> AuditSigner:
    kp = Keypair.generate()
    return AuditSigner(
        private_key_bytes=kp.private_key_bytes,
        public_key_bytes=kp.public_key_bytes,
    )


# Three kind families this helper rotates through. All operator-signed so
# the resolver's HR-4 gate accepts every row; the helper picks deltas
# that stay inside the per-kind validators ([0, 0.5] magnitude, valid
# severity, non-empty reason).
_E2E_EVENT_RECIPE: tuple[tuple[str, str | None, dict[str, object]], ...] = (
    (
        "skill_confidence_increase",
        "manipulation.grasp",
        {"magnitude": 0.01},
    ),
    (
        "human_check_threshold_tighten",
        None,
        {"action_kind": "grasp", "magnitude": 0.01},
    ),
    (
        "risk_appetite_calibration_relax",
        None,
        {"magnitude": 0.01},
    ),
)


def _write_n_signed_rows(
    *,
    db_path: Path,
    identity_hash: str,
    signer: AuditSigner,
    n: int,
    base_time: datetime,
) -> list[PersonaAdaptiveEvent]:
    """Hand-craft + Ed25519-sign N rows; persist each into episodic.db.

    Bypasses the auto-emit governance machinery on purpose — it is tested
    in ``test_persona_governance.py``. Here we just need N valid signed
    rows whose round-trip from bridge A's episodic.db to bridge B's
    episodic.db (via the export/import bundle) is byte-equal under the
    resolver fold.
    """
    store = EpisodicStore(db_path)
    events: list[PersonaAdaptiveEvent] = []
    try:
        for i in range(n):
            kind, capability, delta = _E2E_EVENT_RECIPE[i % len(_E2E_EVENT_RECIPE)]
            # Spread timestamps so the resolver's deterministic input order
            # mirrors insertion order on both bridges.
            ts = base_time + timedelta(seconds=i)
            event = PersonaAdaptiveEvent(
                kind=kind,
                capability=capability,
                delta=dict(delta),
                triggering_cause_ids=[f"e2e:{i:03d}"],
                operator_signature=signer.public_key_hex,
                timestamp=ts,
            )
            sig = signer.sign(event)
            payload = {
                "event": _event_to_payload(event),
                "signature": sig.signature_hex,
                "signer_pubkey": sig.signer_pubkey_hex,
                "fingerprint": sig.fingerprint,
                "trigger": "e2e_test",
            }
            store.append(
                identity_hash,
                timestamp=ts.isoformat(),
                kind=PERSONA_ADAPTATION_KIND,
                intent_id=None,
                summary=f"e2e signed {kind} #{i:03d}",
                payload=payload,
            )
            events.append(event)
    finally:
        store.close()
    return events


def _load_signed_events_from_db(db_path: Path, identity_hash: str) -> list[SignedPersonaEvent]:
    """Reconstruct ``SignedPersonaEvent`` envelopes from a target episodic.db."""
    store = EpisodicStore(db_path)
    try:
        rows = store.by_kind(identity_hash, PERSONA_ADAPTATION_KIND)
    finally:
        store.close()
    out: list[SignedPersonaEvent] = []
    for ts, _kind, _intent_id, _summary, payload in rows:
        if not isinstance(payload, dict):
            continue
        event_dict = payload.get("event")
        if not isinstance(event_dict, dict):
            continue
        event = PersonaAdaptiveEvent(**event_dict)
        out.append(
            SignedPersonaEvent(
                cause_id=f"row:{ts}",
                event=event,
                signature_hex=str(payload.get("signature", "")),
                signer_pubkey_hex=str(payload.get("signer_pubkey", "")),
            )
        )
    return out


def _do_export_import(e2e_paths: dict[str, Path]) -> None:
    rc = migrate.cmd_export(
        _export_ns(
            output=str(e2e_paths["bundle"]),
            bridge_dir=str(e2e_paths["bridge_a"]),
            episodic_db=str(e2e_paths["episodic_db"]),
            signing_key=str(e2e_paths["signing_key"]),
            trusted_keys_dir=str(e2e_paths["trusted_keys_dir"]),
        )
    )
    assert rc == 0, "cmd_export must succeed"
    assert e2e_paths["bundle"].is_file()

    rc = migrate.cmd_import(
        _import_ns(
            bundle=str(e2e_paths["bundle"]),
            target=str(e2e_paths["bridge_b"]),
            trusted_keys_dir=str(e2e_paths["trusted_keys_dir"]),
        )
    )
    assert rc == 0, "cmd_import must succeed"


# ---------------------------- the e2e tests ---------------------------- #


def test_layer3_e2e_one_hundred_signed_events_resolver_byte_equal(
    e2e_paths: dict[str, Path],
) -> None:
    """Bridge A → 100 signed events → bundle → bridge B → resolver byte-equal.

    Every imported row's signature verifies under its embedded pubkey;
    the resolver's fold over the imported events produces a
    ``PersonaProfile`` byte-equal to the source-side fold.
    """
    identity_hash = str(e2e_paths["identity_hash"])
    persona_yaml_a = e2e_paths["bridge_a"] / "configs" / "persona.yaml"
    signer = _new_signer()
    base_time = datetime(2026, 5, 4, 12, 0, 0, tzinfo=UTC)

    source_events = _write_n_signed_rows(
        db_path=e2e_paths["episodic_db"],
        identity_hash=identity_hash,
        signer=signer,
        n=100,
        base_time=base_time,
    )
    assert len(source_events) == 100

    # The bundle signature is verified end-to-end by cmd_import; a False
    # here would fail the import too, but pin the lower-level invariant
    # for clarity in the e2e narrative.
    _do_export_import(e2e_paths)
    assert migrate.verify_bundle_signature(e2e_paths["bundle"]) is True

    # ---- per-row signature verify on imported rows ----
    target_envelopes = _load_signed_events_from_db(e2e_paths["imported_db"], identity_hash)
    assert len(target_envelopes) == 100
    for env in target_envelopes:
        assert verify_event(
            env.event,
            signature_hex=env.signature_hex,
            signer_pubkey_hex=env.signer_pubkey_hex,
        ), f"row signature failed verify: ts={env.cause_id} kind={env.event.kind}"

    # ---- chain verifier accepts every imported envelope ----
    # All 100 rows were signed by ``signer``; trust set contains only
    # that pubkey (HR-6 source-identity gate).
    trusted_pubkeys = {signer.public_key_hex}
    chain_verifier = make_chain_verifier(target_envelopes, trusted_pubkeys=trusted_pubkeys)
    for env in target_envelopes:
        assert chain_verifier(env.event), (
            f"chain verifier rejected row ts={env.cause_id} kind={env.event.kind}"
        )

    # ---- resolver byte-equal ----
    target_persona_yaml = e2e_paths["bridge_b"] / "persona.yaml"
    assert target_persona_yaml.is_file()
    source_core = load_persona_core(persona_yaml_a)
    target_core = load_persona_core(target_persona_yaml)
    assert source_core == target_core

    target_events = [env.event for env in target_envelopes]

    source_profile = effective_persona(source_core, source_events)
    target_profile = effective_persona(target_core, target_events)

    assert source_profile == target_profile
    assert source_profile.to_manifest_payload() == target_profile.to_manifest_payload()
    assert source_profile.adaptive == target_profile.adaptive
    assert (
        source_profile.adaptive.to_bundle_payload() == target_profile.adaptive.to_bundle_payload()
    )


def test_layer3_e2e_persona_adaptive_bundle_slot_carries_resolver_state(
    e2e_paths: dict[str, Path],
) -> None:
    """This suite promotes ``persona_adaptive.json`` from null-safe to state-bearing.

    The slot's schema_version pins the persona-adaptation shape so a future schema
    bump must be deliberate; the four numeric fields are present whether
    or not events were folded into them.
    """
    identity_hash = str(e2e_paths["identity_hash"])
    _write_n_signed_rows(
        db_path=e2e_paths["episodic_db"],
        identity_hash=identity_hash,
        signer=_new_signer(),
        n=10,
        base_time=datetime(2026, 5, 4, 12, 0, 0, tzinfo=UTC),
    )

    rc = migrate.cmd_export(
        _export_ns(
            output=str(e2e_paths["bundle"]),
            bridge_dir=str(e2e_paths["bridge_a"]),
            episodic_db=str(e2e_paths["episodic_db"]),
            signing_key=str(e2e_paths["signing_key"]),
            trusted_keys_dir=str(e2e_paths["trusted_keys_dir"]),
        )
    )
    assert rc == 0

    with tarfile.open(e2e_paths["bundle"], "r:gz") as tf:
        names = sorted(m.name for m in tf.getmembers())
        member = tf.extractfile("persona_adaptive.json")
        assert member is not None
        payload = json.loads(member.read().decode("utf-8"))

    assert "persona_adaptive.json" in names
    assert payload["schema_version"] == "v1-adaptive"
    for required in (
        "risk_appetite_actual",
        "skill_confidence",
        "human_check_threshold",
        "tendencies",
    ):
        assert required in payload


def test_layer3_e2e_episodic_rows_carry_signature_envelope(
    e2e_paths: dict[str, Path],
) -> None:
    """Every imported row carries (signature, signer_pubkey, fingerprint).

    HR-6 requires source identity verification on each event, which the
    resolver can only do when the on-disk envelope is intact. Pin the
    schema here so a future refactor that drops a field breaks this test
    before it breaks the e2e fold.
    """
    identity_hash = str(e2e_paths["identity_hash"])
    _write_n_signed_rows(
        db_path=e2e_paths["episodic_db"],
        identity_hash=identity_hash,
        signer=_new_signer(),
        n=20,
        base_time=datetime(2026, 5, 4, 12, 0, 0, tzinfo=UTC),
    )
    _do_export_import(e2e_paths)

    store = EpisodicStore(e2e_paths["imported_db"])
    try:
        rows = store.by_kind(identity_hash, PERSONA_ADAPTATION_KIND)
    finally:
        store.close()

    assert len(rows) == 20
    for _ts, _kind, _intent, _summary, payload in rows:
        assert isinstance(payload, dict)
        for required in ("event", "signature", "signer_pubkey", "fingerprint"):
            assert required in payload, f"row missing {required}"
        assert len(payload["signer_pubkey"]) == 64  # 32 bytes raw → hex
        assert len(payload["signature"]) == 128  # 64 bytes Ed25519 sig → hex


def test_layer3_e2e_tampered_event_payload_breaks_signature(
    e2e_paths: dict[str, Path],
) -> None:
    """Editing any signed field after the row lands invalidates the signature.

    Demonstrates the resolver's HR-6 hook (chain verifier on every fold):
    a corrupt episodic.db row never propagates into ``PersonaAdaptive``.
    """
    identity_hash = str(e2e_paths["identity_hash"])
    _write_n_signed_rows(
        db_path=e2e_paths["episodic_db"],
        identity_hash=identity_hash,
        signer=_new_signer(),
        n=5,
        base_time=datetime(2026, 5, 4, 12, 0, 0, tzinfo=UTC),
    )
    _do_export_import(e2e_paths)

    envelopes = _load_signed_events_from_db(e2e_paths["imported_db"], identity_hash)
    pristine = envelopes[0]
    assert verify_event(
        pristine.event,
        signature_hex=pristine.signature_hex,
        signer_pubkey_hex=pristine.signer_pubkey_hex,
    )

    # Same kind / capability, different magnitude → different signed bytes.
    forged = pristine.event.model_copy(update={"delta": {"magnitude": 0.49}})
    assert (
        verify_event(
            forged,
            signature_hex=pristine.signature_hex,
            signer_pubkey_hex=pristine.signer_pubkey_hex,
        )
        is False
    )


def test_layer3_e2e_identity_hash_unaffected_by_adaptive_overlay(
    e2e_paths: dict[str, Path],
) -> None:
    """HR-1 across the boundary: source and target identity_hash byte-equal.

    The adaptive overlay flowing through the bundle must not alter
    ``persona_hash`` and therefore must not alter ``identity_hash``.
    Without this, "100 signed events" would silently re-root the
    destination's identity certificate.
    """
    identity_hash = str(e2e_paths["identity_hash"])
    _write_n_signed_rows(
        db_path=e2e_paths["episodic_db"],
        identity_hash=identity_hash,
        signer=_new_signer(),
        n=30,
        base_time=datetime(2026, 5, 4, 12, 0, 0, tzinfo=UTC),
    )
    _do_export_import(e2e_paths)

    src_yaml = e2e_paths["bridge_a"] / "configs" / "persona.yaml"
    dst_yaml = e2e_paths["bridge_b"] / "persona.yaml"
    src_core = load_persona_core(src_yaml)
    dst_core = load_persona_core(dst_yaml)
    assert hash_persona(src_core.to_manifest_payload()) == hash_persona(
        dst_core.to_manifest_payload()
    )

    dst_envelopes = _load_signed_events_from_db(e2e_paths["imported_db"], identity_hash)
    dst_events = [env.event for env in dst_envelopes]
    src_profile = effective_persona(src_core, [])
    dst_profile = effective_persona(dst_core, dst_events)
    # ``to_manifest_payload`` reads only PersonaCore — overlay must not
    # bend the hash even when the destination has folded 30 events.
    assert hash_persona(src_profile.to_manifest_payload()) == hash_persona(
        dst_profile.to_manifest_payload()
    )

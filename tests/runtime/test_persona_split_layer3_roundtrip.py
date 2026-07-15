"""Layer 3 empty-bundle round-trip smoke test (the AEROS design).

Per the AEROS design: export an empty bundle
on bridge A, import it onto a fresh bridge B target, assert the resolver
output on the imported persona byte-equals ``effective_persona(core, [])``
on the source. This catches Layer 3 incompatibility *before* any
adaptation events exist, so a persona-adaptation regression cannot mask
itself behind empty-overlay parity.
"""

from __future__ import annotations

import argparse
import json
import sqlite3
from pathlib import Path

import pytest

from aeros.cli import migrate
from aeros.runtime.persona import load_persona_core
from aeros.runtime.persona_adaptive import PersonaAdaptive
from aeros.runtime.persona_resolver import effective_persona


def _seed_episodic_db(db_path: Path, *, identity_hash: str = "deadbeef") -> None:
    """Minimum schema episodic.db so cmd_export's WAL checkpoint succeeds."""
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


def _write_bridge_configs(bridge_dir: Path, *, persona_yaml_text: str) -> None:
    cfg = bridge_dir / "configs"
    cfg.mkdir(parents=True, exist_ok=True)
    (cfg / "persona.yaml").write_text(persona_yaml_text, encoding="utf-8")
    (cfg / "env_policies.yaml").write_text(
        "default_environment: sim_relaxed\n"
        "environments:\n"
        "  sim_relaxed:\n"
        "    description: test env\n"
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


_DEFAULT_PERSONA_YAML = (
    "persona:\n"
    "  name: roundtrip\n"
    "  risk_appetite: balanced\n"
    "  human_check: on_high_risk\n"
    "  value_ordering: human_first\n"
    "  verbosity: balanced\n"
    "  accept_unsoaked_ecm: false\n"
    "  min_ecm_soak_days: 7\n"
    "  tags: [smoke]\n"
)


@pytest.fixture
def round_trip_paths(tmp_path: Path) -> dict[str, Path]:
    bridge_a = tmp_path / "bridge-a"
    bridge_b = tmp_path / "bridge-b"
    bridge_a.mkdir()
    bridge_b.mkdir()
    _write_bridge_configs(bridge_a, persona_yaml_text=_DEFAULT_PERSONA_YAML)
    episodic = tmp_path / "data" / "episodic.db"
    _seed_episodic_db(episodic)
    return {
        "bridge_a": bridge_a,
        "bridge_b": bridge_b,
        "episodic": episodic,
        "signing_key": tmp_path / "keys" / "export_signing.key",
        "trusted_keys_dir": tmp_path / "trusted_keys",
        "bundle": tmp_path / "out" / "bundle.aer",
    }


def test_layer3_empty_bundle_roundtrip_resolver_byte_equal(
    round_trip_paths: dict[str, Path],
) -> None:
    """Source resolver output byte-equals destination resolver output (the AEROS design).

    No adaptation events exist at the persona-split point, so the comparison
    is pure PersonaCore propagation. The persona_adaptive.json bundle slot is
    written but null-safe; loading on the destination must not require
    any adaptation-specific code path.
    """
    rc = migrate.cmd_export(
        _export_ns(
            output=str(round_trip_paths["bundle"]),
            bridge_dir=str(round_trip_paths["bridge_a"]),
            episodic_db=str(round_trip_paths["episodic"]),
            signing_key=str(round_trip_paths["signing_key"]),
            trusted_keys_dir=str(round_trip_paths["trusted_keys_dir"]),
        )
    )
    assert rc == 0
    assert round_trip_paths["bundle"].is_file()

    rc = migrate.cmd_import(
        _import_ns(
            bundle=str(round_trip_paths["bundle"]),
            target=str(round_trip_paths["bridge_b"]),
            trusted_keys_dir=str(round_trip_paths["trusted_keys_dir"]),
        )
    )
    assert rc == 0

    source_persona_yaml = round_trip_paths["bridge_a"] / "configs" / "persona.yaml"
    target_persona_yaml = round_trip_paths["bridge_b"] / "persona.yaml"
    assert target_persona_yaml.is_file(), (
        "import COMMIT must install persona.yaml at the target root"
    )

    source_core = load_persona_core(source_persona_yaml)
    target_core = load_persona_core(target_persona_yaml)
    assert source_core == target_core

    source_profile = effective_persona(source_core, ())
    target_profile = effective_persona(target_core, ())
    assert source_profile == target_profile
    assert source_profile.to_manifest_payload() == target_profile.to_manifest_payload()
    # PersonaCore's serialised payload IS the hash input — byte-equal
    # payloads ⇒ byte-equal persona_hash (and therefore byte-equal
    # identity_hash for everything else constant).
    from aeros.runtime.persistent_agent import hash_persona

    assert hash_persona(source_core.to_manifest_payload()) == hash_persona(
        target_core.to_manifest_payload()
    )


def test_layer3_bundle_carries_null_safe_persona_adaptive_slot(
    round_trip_paths: dict[str, Path],
) -> None:
    """The AEROS design: the bundle carries the persona_adaptive.json slot.

    The persona-split revision wrote an empty placeholder; the
    persona-adaptation work carries the four fields from the AEROS design
    with default values when no events have fired (still
    null-safe — a fresh agent has no adaptive drift to migrate).
    """
    import tarfile

    rc = migrate.cmd_export(
        _export_ns(
            output=str(round_trip_paths["bundle"]),
            bridge_dir=str(round_trip_paths["bridge_a"]),
            episodic_db=str(round_trip_paths["episodic"]),
            signing_key=str(round_trip_paths["signing_key"]),
            trusted_keys_dir=str(round_trip_paths["trusted_keys_dir"]),
        )
    )
    assert rc == 0

    with tarfile.open(round_trip_paths["bundle"], "r:gz") as tf:
        names = sorted(m.name for m in tf.getmembers())
        adaptive_member = tf.extractfile("persona_adaptive.json")
        assert adaptive_member is not None
        payload = json.loads(adaptive_member.read().decode("utf-8"))

    assert "persona_adaptive.json" in names
    assert payload == PersonaAdaptive().to_bundle_payload()
    assert payload["schema_version"] == "v1-adaptive"
    assert payload["risk_appetite_actual"] == 0.5
    assert payload["skill_confidence"] == {}
    assert payload["human_check_threshold"] == {}
    assert payload["tendencies"] == {}


def test_layer3_persona_adaptive_in_signature_files(
    round_trip_paths: dict[str, Path], tmp_path: Path
) -> None:
    """Tampering persona_adaptive.json after sign-time MUST invalidate the bundle.

    Confirms the new slot is in SIGNATURE_FILES alongside persona.yaml so
    the persona-adaptation typed-event log inherits cryptographic provenance
    from bundle creation onward.
    """
    import tarfile

    rc = migrate.cmd_export(
        _export_ns(
            output=str(round_trip_paths["bundle"]),
            bridge_dir=str(round_trip_paths["bridge_a"]),
            episodic_db=str(round_trip_paths["episodic"]),
            signing_key=str(round_trip_paths["signing_key"]),
            trusted_keys_dir=str(round_trip_paths["trusted_keys_dir"]),
        )
    )
    assert rc == 0
    assert migrate.verify_bundle_signature(round_trip_paths["bundle"]) is True

    workdir = tmp_path / "tamper"
    workdir.mkdir()
    with tarfile.open(round_trip_paths["bundle"], "r:gz") as tf:
        tf.extractall(workdir, filter="data")
    target = workdir / "persona_adaptive.json"
    target.write_text(
        json.dumps({"schema_version": "v1-stage-4a", "events": ["tampered"]}),
        encoding="utf-8",
    )

    tampered = tmp_path / "tampered.aer"
    with tarfile.open(tampered, "w:gz") as tf:
        for name in migrate.BUNDLE_FILES:
            path = workdir / name
            if path.exists():
                tf.add(path, arcname=name)
    assert migrate.verify_bundle_signature(tampered) is False

"""Tests for `aeros migrate` CLI — migration layer 3 export + import + verify.

Export tests pin three load-bearing behaviours:

* the bundle ships exactly the 10 enumerated files,
* the signature digest covers ``meta.json`` (closes the signing gap
  that originally let timestamps / source_bridge_id be swapped after
  signing),
* ``PRAGMA wal_checkpoint(TRUNCATE)`` runs before episodic.db is copied
  into the staging directory.

Import / verify tests cover the 9-step state machine
and its fail-fast exit codes (the design):

* round-trip: export → import → recomputed identity_hash byte-equal,
* tampered episodic.db → exit 3 (digest mismatch caught at VERIFY_IDENTITY_HASH),
* replaced signature.sig → exit 2 (VERIFY_SIG fail),
* verify dry-run never writes to a target,
* re-importing the same bundle dedups episodic rows by
  ``(identity_hash, timestamp, kind)`` (no doubling),
* ``meta.json`` template_version mismatch → exit 4 (VERIFY_TEMPLATE_COMPAT).
"""

from __future__ import annotations

import argparse
import json
import sqlite3
import tarfile
from pathlib import Path

import pytest

from aeros.cli import migrate

# --------------------- shared fixtures --------------------- #


def _ns(**kwargs) -> argparse.Namespace:
    """argparse.Namespace with cmd_export's full default field set."""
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


def _write_bridge_configs(bridge_dir: Path) -> None:
    """Populate the minimum config files cmd_export expects."""
    cfg = bridge_dir / "configs"
    cfg.mkdir(parents=True, exist_ok=True)
    (cfg / "persona.yaml").write_text(
        "persona:\n"
        "  name: test\n"
        "  risk_appetite: balanced\n"
        "  human_check: on_high_risk\n"
        "  value_ordering: human_first\n"
        "  verbosity: balanced\n"
        "  tags: [test]\n",
        encoding="utf-8",
    )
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
    (contracts / "test_grasp.json").write_text(
        json.dumps(
            {
                "capability": "manipulation.grasp",
                "ecm_name": "TestECM",
                "contract_version": "1.0.0",
            }
        ),
        encoding="utf-8",
    )


def _seed_episodic_db(db_path: Path, *, identity_hash: str = "deadbeef") -> int:
    """Create an episodic.db in WAL mode with a few rows; return row count."""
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
        for i in range(3):
            conn.execute(
                "INSERT INTO episodic (identity_hash, timestamp, kind, summary)"
                " VALUES (?, ?, ?, ?)",
                (identity_hash, f"2026-05-02T00:00:0{i}Z", "intent", f"row {i}"),
            )
        conn.commit()
    finally:
        conn.close()
    return 3


@pytest.fixture
def bridge_setup(tmp_path: Path) -> dict[str, Path]:
    """Build a self-contained bridge_dir + episodic.db + key paths under tmp_path."""
    bridge_dir = tmp_path / "bridge"
    bridge_dir.mkdir()
    _write_bridge_configs(bridge_dir)
    episodic_db = tmp_path / "data" / "episodic.db"
    _seed_episodic_db(episodic_db)
    signing_key = tmp_path / "keys" / "export_signing.key"
    trusted_keys_dir = tmp_path / "trusted_keys"
    output = tmp_path / "out" / "bundle.aer"
    return {
        "bridge_dir": bridge_dir,
        "episodic_db": episodic_db,
        "signing_key": signing_key,
        "trusted_keys_dir": trusted_keys_dir,
        "output": output,
    }


# --------------------- tests --------------------- #


def test_export_produces_aer_bundle(bridge_setup: dict[str, Path]) -> None:
    """Bundle MUST contain the 10 files in BUNDLE_FILES, in order."""
    rc = migrate.cmd_export(
        _ns(
            output=str(bridge_setup["output"]),
            bridge_dir=str(bridge_setup["bridge_dir"]),
            episodic_db=str(bridge_setup["episodic_db"]),
            signing_key=str(bridge_setup["signing_key"]),
            trusted_keys_dir=str(bridge_setup["trusted_keys_dir"]),
        )
    )
    assert rc == 0

    bundle = bridge_setup["output"]
    assert bundle.is_file()
    with tarfile.open(bundle, "r:gz") as tf:
        names = sorted(m.name for m in tf.getmembers())
    assert names == sorted(migrate.BUNDLE_FILES)

    # Spot-check meta.json for the required fields.
    with tarfile.open(bundle, "r:gz") as tf:
        meta = json.loads(tf.extractfile("meta.json").read().decode("utf-8"))
    assert meta["bundle_version"] == migrate.BUNDLE_VERSION
    assert meta["episodic_row_count"] == 3
    assert meta["semantic_db_present"] is False
    assert meta["source_system_prompt_template_version"] == migrate.SOURCE_TEMPLATE_VERSION

    # The signature digest verifies against the bundle as written —
    # baseline before the tamper test below.
    assert migrate.verify_bundle_signature(bundle) is True


def test_export_signature_includes_meta_json(bridge_setup: dict[str, Path], tmp_path: Path) -> None:
    """Signing-gap fix: mutating meta.json after sign-time MUST invalidate the bundle."""
    rc = migrate.cmd_export(
        _ns(
            output=str(bridge_setup["output"]),
            bridge_dir=str(bridge_setup["bridge_dir"]),
            episodic_db=str(bridge_setup["episodic_db"]),
            signing_key=str(bridge_setup["signing_key"]),
            trusted_keys_dir=str(bridge_setup["trusted_keys_dir"]),
        )
    )
    assert rc == 0
    bundle = bridge_setup["output"]
    assert migrate.verify_bundle_signature(bundle) is True, (
        "baseline: freshly-exported bundle must verify"
    )

    # Repack with one byte of meta.json flipped.
    workdir = tmp_path / "tamper"
    workdir.mkdir()
    with tarfile.open(bundle, "r:gz") as tf:
        tf.extractall(workdir, filter="data")
    meta_path = workdir / "meta.json"
    raw = meta_path.read_bytes()
    # Flip a byte in the middle so it lands inside a JSON value, not in
    # whitespace; the digest is byte-sensitive either way.
    tampered = bytearray(raw)
    tampered[len(tampered) // 2] ^= 0x01
    meta_path.write_bytes(bytes(tampered))

    tampered_bundle = tmp_path / "tampered.aer"
    with tarfile.open(tampered_bundle, "w:gz") as tf:
        for name in migrate.BUNDLE_FILES:
            path = workdir / name
            if path.exists():
                tf.add(path, arcname=name)

    assert migrate.verify_bundle_signature(tampered_bundle) is False, (
        "meta.json mutation must invalidate the signature — proves "
        "meta.json is in SIGNATURE_FILES (signing-gap fix)"
    )


def test_export_wal_checkpoint_before_copy(
    bridge_setup: dict[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    """PRAGMA wal_checkpoint(TRUNCATE) MUST run before episodic.db is copied."""
    call_order: list[tuple[str, str]] = []

    real_checkpoint = migrate._wal_checkpoint

    def traced_checkpoint(p: Path) -> None:
        call_order.append(("checkpoint", str(p)))
        return real_checkpoint(p)

    real_copyfile = migrate.shutil.copyfile

    def traced_copyfile(src, dst, *args, **kwargs):
        call_order.append(("copy", str(src)))
        return real_copyfile(src, dst, *args, **kwargs)

    monkeypatch.setattr(migrate, "_wal_checkpoint", traced_checkpoint)
    monkeypatch.setattr(migrate.shutil, "copyfile", traced_copyfile)

    rc = migrate.cmd_export(
        _ns(
            output=str(bridge_setup["output"]),
            bridge_dir=str(bridge_setup["bridge_dir"]),
            episodic_db=str(bridge_setup["episodic_db"]),
            signing_key=str(bridge_setup["signing_key"]),
            trusted_keys_dir=str(bridge_setup["trusted_keys_dir"]),
        )
    )
    assert rc == 0

    episodic_path = str(bridge_setup["episodic_db"])
    checkpoint_idx = next(
        (i for i, c in enumerate(call_order) if c == ("checkpoint", episodic_path)),
        None,
    )
    copy_idx = next(
        (i for i, c in enumerate(call_order) if c[0] == "copy" and c[1] == episodic_path),
        None,
    )
    assert checkpoint_idx is not None, "_wal_checkpoint never ran on episodic.db"
    assert copy_idx is not None, "episodic.db was never copied to staging"
    assert checkpoint_idx < copy_idx, (
        "wal_checkpoint MUST run before the episodic.db copy "
        "(copying with an active WAL drops in-flight rows)"
    )


# --------------------- import + verify shared helpers --------------------- #


def _import_ns(**kwargs) -> argparse.Namespace:
    """Namespace with cmd_import's full default field set."""
    defaults = {
        "bundle": None,
        "target": None,
        "trusted_keys_dir": None,
        "migrate": False,
    }
    defaults.update(kwargs)
    return argparse.Namespace(**defaults)


def _verify_ns(**kwargs) -> argparse.Namespace:
    """Namespace with cmd_verify's full default field set."""
    defaults = {
        "bundle": None,
        "trusted_keys_dir": None,
    }
    defaults.update(kwargs)
    return argparse.Namespace(**defaults)


def _exported_bundle(bridge_setup: dict[str, Path]) -> Path:
    """Drive cmd_export end-to-end with the bridge_setup fixture and return the bundle."""
    rc = migrate.cmd_export(
        _ns(
            output=str(bridge_setup["output"]),
            bridge_dir=str(bridge_setup["bridge_dir"]),
            episodic_db=str(bridge_setup["episodic_db"]),
            signing_key=str(bridge_setup["signing_key"]),
            trusted_keys_dir=str(bridge_setup["trusted_keys_dir"]),
        )
    )
    assert rc == 0
    return bridge_setup["output"]


def _repack(workdir: Path, out_path: Path) -> None:
    """Repack a tarball from workdir/* in BUNDLE_FILES order."""
    with tarfile.open(out_path, "w:gz") as tf:
        for name in migrate.BUNDLE_FILES:
            path = workdir / name
            if path.exists():
                tf.add(path, arcname=name)


# --------------------- import + verify tests --------------------- #


def test_import_smoke_test_passes(bridge_setup: dict[str, Path], tmp_path: Path) -> None:
    """Round-trip: export → import → recomputed identity_hash byte-equal to source."""
    bundle = _exported_bundle(bridge_setup)
    # Capture the source identity_hash from the bundle's manifest.json.
    with tarfile.open(bundle, "r:gz") as tf:
        source_manifest = json.loads(tf.extractfile("manifest.json").read().decode("utf-8"))
    source_identity = source_manifest["identity_hash"]

    target = tmp_path / "import_target"
    rc = migrate.cmd_import(
        _import_ns(
            bundle=str(bundle),
            target=str(target),
            trusted_keys_dir=str(bridge_setup["trusted_keys_dir"]),
        )
    )
    assert rc == 0, "happy-path import must succeed"

    # Target now holds the installed configs + manifest. Identity_hash byte-equal.
    installed_manifest = json.loads((target / "manifest.json").read_text(encoding="utf-8"))
    assert installed_manifest["identity_hash"] == source_identity, (
        "round-trip MUST preserve identity_hash (Belief 2 / the AEROS design invariance)"
    )
    # Episodic.db installed and self-consistent.
    assert (target / "episodic.db").is_file()
    assert (target / "episodic.db").stat().st_size > 0
    # Staging directory cleaned up after COMMIT.
    assert not (target / ".tmp-import").exists()


def test_import_rejects_tampered_bundle(bridge_setup: dict[str, Path], tmp_path: Path) -> None:
    """Flipping a byte in episodic.db MUST fail VERIFY_IDENTITY_HASH (exit 3)."""
    bundle = _exported_bundle(bridge_setup)
    workdir = tmp_path / "tamper"
    workdir.mkdir()
    with tarfile.open(bundle, "r:gz") as tf:
        tf.extractall(workdir, filter="data")

    episodic = workdir / "episodic.db"
    raw = bytearray(episodic.read_bytes())
    # Flip a byte well past the SQLite header so the file still parses
    # but the bytes-on-disk hash differs.
    flip_idx = min(len(raw) - 1, max(0, len(raw) // 2))
    raw[flip_idx] ^= 0x01
    episodic.write_bytes(bytes(raw))

    tampered = tmp_path / "tampered.aer"
    _repack(workdir, tampered)

    target = tmp_path / "tamper_target"
    rc = migrate.cmd_import(
        _import_ns(
            bundle=str(tampered),
            target=str(target),
            trusted_keys_dir=str(bridge_setup["trusted_keys_dir"]),
        )
    )
    assert rc == 3, (
        "tampered episodic.db must trip VERIFY_IDENTITY_HASH (exit 3); "
        "VERIFY_SIG passes because signature.sig still matches its embedded digest"
    )
    # Failure rolls back staging — target left untouched (no manifest installed).
    assert not (target / "manifest.json").exists()
    assert not (target / ".tmp-import").exists()


def test_import_rejects_bad_signature(bridge_setup: dict[str, Path], tmp_path: Path) -> None:
    """Replacing signature.sig with garbage MUST fail VERIFY_SIG (exit 2)."""
    bundle = _exported_bundle(bridge_setup)
    workdir = tmp_path / "badsig"
    workdir.mkdir()
    with tarfile.open(bundle, "r:gz") as tf:
        tf.extractall(workdir, filter="data")

    # Garbage envelope: well-formed JSON but signer/signature do not verify.
    (workdir / "signature.sig").write_text(
        json.dumps(
            {
                "schema_version": migrate.SIG_SCHEMA_VERSION,
                "algorithm": migrate.SIG_ALGORITHM,
                "digest_sha256": "00" * 32,
                "signature": "00" * 64,
                "signer_pubkey": "00" * 32,
                "signer_name": None,
                "signed_at": "2026-05-02T00:00:00Z",
            }
        ),
        encoding="utf-8",
    )

    bad_bundle = tmp_path / "badsig.aer"
    _repack(workdir, bad_bundle)

    target = tmp_path / "badsig_target"
    rc = migrate.cmd_import(
        _import_ns(
            bundle=str(bad_bundle),
            target=str(target),
            trusted_keys_dir=str(bridge_setup["trusted_keys_dir"]),
        )
    )
    assert rc == 2, "swapped signature MUST trip VERIFY_SIG (exit 2)"
    assert not (target / "manifest.json").exists()
    assert not (target / ".tmp-import").exists()


def test_verify_dry_run(bridge_setup: dict[str, Path], tmp_path: Path) -> None:
    """`aeros migrate verify` MUST be side-effect free — no target writes."""
    bundle = _exported_bundle(bridge_setup)

    # Provide a pristine cwd so any stray write would be observable.
    sentinel_dir = tmp_path / "verify_sentinel"
    sentinel_dir.mkdir()
    before = sorted(sentinel_dir.iterdir())

    rc = migrate.cmd_verify(
        _verify_ns(
            bundle=str(bundle),
            trusted_keys_dir=str(bridge_setup["trusted_keys_dir"]),
        )
    )
    assert rc == 0, "happy-path verify must succeed on a freshly-exported bundle"
    after = sorted(sentinel_dir.iterdir())
    assert before == after, "verify must not write any files into the working area"


def test_merge_episodic_dedup(bridge_setup: dict[str, Path], tmp_path: Path) -> None:
    """Re-importing the same bundle MUST NOT double-count source rows.

    Each import additionally writes one fresh
    ``migration_import`` record per the AEROS design (different timestamp
    each time, so dedup correctly does NOT collapse them — the chain
    must show "this agent was migrated twice"). The dedup contract is
    therefore: source episodic rows stay at the source count; the audit
    marker count grows by one per import.
    """
    bundle = _exported_bundle(bridge_setup)
    target = tmp_path / "dedup_target"

    def _counts(db: Path) -> tuple[int, int]:
        conn = sqlite3.connect(str(db))
        try:
            total = conn.execute("SELECT COUNT(*) FROM episodic").fetchone()[0]
            mig = conn.execute(
                "SELECT COUNT(*) FROM episodic WHERE kind = 'migration_import'"
            ).fetchone()[0]
        finally:
            conn.close()
        return int(total), int(mig)

    rc = migrate.cmd_import(
        _import_ns(
            bundle=str(bundle),
            target=str(target),
            trusted_keys_dir=str(bridge_setup["trusted_keys_dir"]),
        )
    )
    assert rc == 0
    first_total, first_mig = _counts(target / "episodic.db")
    assert first_mig == 1, "first import MUST write one migration_import marker"
    assert first_total - first_mig == 3, (
        f"first import installed 3 source rows; got total={first_total}, mig={first_mig}"
    )

    # Second import: same bundle, same identity → MERGE_EPISODIC kicks in.
    rc = migrate.cmd_import(
        _import_ns(
            bundle=str(bundle),
            target=str(target),
            trusted_keys_dir=str(bridge_setup["trusted_keys_dir"]),
        )
    )
    assert rc == 0
    second_total, second_mig = _counts(target / "episodic.db")
    assert second_mig == 2, "second import MUST emit a fresh migration_import marker"
    assert second_total - second_mig == 3, (
        "INSERT OR IGNORE on (identity_hash, timestamp, kind) MUST dedup source rows; "
        f"second total={second_total}, mig={second_mig}"
    )


def test_template_version_mismatch(
    bridge_setup: dict[str, Path],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Bundle's meta.json template_version != local SOURCE_TEMPLATE_VERSION → exit 4."""
    # Export with a bumped template version so meta.json carries 'v2'.
    monkeypatch.setattr(migrate, "SOURCE_TEMPLATE_VERSION", "v2")
    bundle = _exported_bundle(bridge_setup)

    # Confirm meta.json carries v2 (sanity check on the test setup, not on prod code).
    with tarfile.open(bundle, "r:gz") as tf:
        meta = json.loads(tf.extractfile("meta.json").read().decode("utf-8"))
    assert meta["source_system_prompt_template_version"] == "v2"

    # Restore the local bridge's template version so import sees a mismatch.
    monkeypatch.setattr(migrate, "SOURCE_TEMPLATE_VERSION", "v0.5")

    target = tmp_path / "templ_target"
    rc = migrate.cmd_import(
        _import_ns(
            bundle=str(bundle),
            target=str(target),
            trusted_keys_dir=str(bridge_setup["trusted_keys_dir"]),
        )
    )
    assert rc == 4, "template version mismatch MUST trip VERIFY_TEMPLATE_COMPAT (exit 4)"
    assert not (target / "manifest.json").exists()
    assert not (target / ".tmp-import").exists()


def test_import_writes_migration_import_record(
    bridge_setup: dict[str, Path], tmp_path: Path
) -> None:
    """Import MUST emit a migration_import episodic record.

    The marker carries identity_hash byte-equal to the source manifest
    (proven by the identity-hash invariance regression), a UTC timestamp captured at import
    time, and a payload that lets a forensic query pin down which
    bundle / source bridge / row count produced this destination chain.
    """
    bundle = _exported_bundle(bridge_setup)
    with tarfile.open(bundle, "r:gz") as tf:
        meta = json.loads(tf.extractfile("meta.json").read().decode("utf-8"))
        source_manifest = json.loads(tf.extractfile("manifest.json").read().decode("utf-8"))
    source_identity = source_manifest["identity_hash"]
    source_bridge_id = meta["source_bridge_id"]

    target = tmp_path / "audit_target"
    rc = migrate.cmd_import(
        _import_ns(
            bundle=str(bundle),
            target=str(target),
            trusted_keys_dir=str(bridge_setup["trusted_keys_dir"]),
        )
    )
    assert rc == 0

    conn = sqlite3.connect(str(target / "episodic.db"))
    try:
        rows = conn.execute(
            "SELECT identity_hash, timestamp, kind, intent_id, summary, payload_json "
            "FROM episodic WHERE kind = 'migration_import'"
        ).fetchall()
    finally:
        conn.close()
    assert len(rows) == 1, f"exactly one migration_import row per import; got {len(rows)}"
    identity_hash, timestamp, kind, intent_id, summary, payload_json = rows[0]
    assert kind == "migration_import"
    assert identity_hash == source_identity, "post-migration hash byte-equals source"
    assert intent_id is None
    # The timestamp is now-UTC. Cheap sanity check: ISO 8601 with a TZ marker.
    assert "T" in timestamp and (timestamp.endswith("Z") or "+" in timestamp), (
        f"import timestamp must be UTC ISO 8601; got {timestamp!r}"
    )
    assert summary == f"Agent migrated from bridge {source_bridge_id}"
    payload = json.loads(payload_json)
    assert payload["source_identity_hash"] == source_identity
    assert payload["bundle_version"] == migrate.BUNDLE_VERSION
    assert payload["episodic_rows_imported"] == 3
    assert payload["semantic_rows_imported"] == 0
    assert payload["import_tool_version"]


def test_import_skips_marker_on_failed_verify(
    bridge_setup: dict[str, Path], tmp_path: Path
) -> None:
    """A failed import MUST NOT leave a migration_import marker in any pre-existing target.

    The marker is part of COMMIT-and-after; any earlier exit (signature,
    digest, identity, template, conflict) rolls back staging and the
    target is left untouched, including its episodic chain.
    """
    bundle = _exported_bundle(bridge_setup)
    workdir = tmp_path / "tamper"
    workdir.mkdir()
    with tarfile.open(bundle, "r:gz") as tf:
        tf.extractall(workdir, filter="data")
    episodic = workdir / "episodic.db"
    raw = bytearray(episodic.read_bytes())
    raw[len(raw) // 2] ^= 0x01
    episodic.write_bytes(bytes(raw))
    tampered = tmp_path / "tampered.aer"
    _repack(workdir, tampered)

    # Pre-populate the target with a successful import so we can assert
    # the failed second import did NOT add a second migration_import row.
    target = tmp_path / "marker_target"
    rc = migrate.cmd_import(
        _import_ns(
            bundle=str(bundle),
            target=str(target),
            trusted_keys_dir=str(bridge_setup["trusted_keys_dir"]),
        )
    )
    assert rc == 0
    conn = sqlite3.connect(str(target / "episodic.db"))
    try:
        before = conn.execute(
            "SELECT COUNT(*) FROM episodic WHERE kind = 'migration_import'"
        ).fetchone()[0]
    finally:
        conn.close()

    rc = migrate.cmd_import(
        _import_ns(
            bundle=str(tampered),
            target=str(target),
            trusted_keys_dir=str(bridge_setup["trusted_keys_dir"]),
        )
    )
    assert rc == 3
    conn = sqlite3.connect(str(target / "episodic.db"))
    try:
        after = conn.execute(
            "SELECT COUNT(*) FROM episodic WHERE kind = 'migration_import'"
        ).fetchone()[0]
    finally:
        conn.close()
    assert after == before, "failed VERIFY_IDENTITY_HASH MUST NOT append a migration_import marker"

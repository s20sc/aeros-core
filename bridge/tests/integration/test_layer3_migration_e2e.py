"""Migration layer 3 — full export → verify → import round trip.

Drives the migration pipeline end-to-end through two consecutive bridge
lifespans inside a single test process:

1. **Bridge A** starts with an under-tmp_path episodic.db, runs a few
   intents to populate audit-able episodic rows, then stops.
2. ``aeros migrate export`` snapshots A's bridge configs + episodic.db
   into a signed ``.aer`` bundle.
3. ``aeros migrate verify`` confirms the bundle is well-formed without
   touching disk.
4. ``aeros migrate import`` installs it into a separate target dir,
   carrying over A's episodic chain and emitting the
   ``migration_import`` marker (acceptance criteria AC-3..AC-5).
5. **Bridge B** starts with the imported episodic.db; its
   ``GET /api/agent/identity`` returns the byte-equal identity_hash as
   A (identity invariance), and ``GET /api/evolution/audit`` surfaces the
   migration_import row (Belief 5: cross-deployment audit-chain gaps
   are structurally observable, not silenced).

Bridges A and B intentionally share the in-tree ``bridge/configs/``
YAML tree so the test stays focused on the migration of *episodic
state* rather than re-deriving identity from a divergent config copy.
The migration design explicitly requires byte-equal config hashes for
byte-equal identity hashes, so this is the realistic deployment shape:
same bridge code on a new machine, same configs, the migration carries
the robot's *memory*, not its constitution. The export runs against a
per-test bridge dir that mirrors those YAML configs and declares one
contract stub per capability the running bridge registers — the bridge
hashes its full registered capability list into the identity manifest,
while the exporter derives the list from contract manifests, and some
registered capabilities ship no contract file. Without the stubs the
two capability sets (and therefore the identity hashes) would diverge
and the migration marker would land under a different identity
partition than the one the live bridge queries.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sqlite3
from pathlib import Path

import pytest
from httpx import ASGITransport, AsyncClient

from aeros.cli import migrate
from aeros.runtime.persona import PersonaProfile
from bridge.app.aeros.evolution_validator import UpgradeValidator
from bridge.app.main import _REGISTERED_CAPABILITIES, app, lifespan
from bridge.tests._helpers import make_intent


def _intent_body() -> dict:
    """Canonical StructuredIntent the bridge will execute through the pipeline.

    manipulation.grasp has a live executor (mock backend short-circuits
    to success without a robot), so each seed intent runs the full
    pipeline cleanly and appends exactly one episodic row.
    """
    intent = make_intent(
        ["manipulation.grasp"],
        goal="Layer 3 e2e seed intent",
        risk_level="medium",
        extra_context={"object": "red_cup", "target": "tray"},
        planner_id="migration-e2e",
    )
    return intent.model_dump(mode="json")


def _build_export_bridge_dir(root: Path) -> Path:
    """Assemble a bridge dir whose exported identity matches the live bridge.

    Copies the in-tree YAML configs verbatim (they are hashed into the
    identity manifest, so they must be byte-equal) and writes one
    minimal contract stub per registered capability so the exporter's
    capability set equals the running bridge's registered list.
    """
    src_configs = migrate._DEFAULT_BRIDGE_DIR / "configs"  # noqa: SLF001
    export_dir = root / "export-bridge"
    contracts_dir = export_dir / "configs" / "contracts"
    contracts_dir.mkdir(parents=True, exist_ok=True)
    for name in ("persona.yaml", "env_policies.yaml", "policy.yaml"):
        shutil.copyfile(src_configs / name, export_dir / "configs" / name)
    for capability in _REGISTERED_CAPABILITIES:
        stub = contracts_dir / f"{capability.replace('.', '_')}.json"
        stub.write_text(
            json.dumps({"capability": capability}, indent=2),
            encoding="utf-8",
        )
    return export_dir


def _set_env(name: str, value: str | None, saved: dict[str, str | None]) -> None:
    """Snapshot ``name`` into *saved* (once) then assign / unset it."""
    if name not in saved:
        saved[name] = os.environ.get(name)
    if value is None:
        os.environ.pop(name, None)
    else:
        os.environ[name] = value


def _restore_env(saved: dict[str, str | None]) -> None:
    for key, value in saved.items():
        if value is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = value


@pytest.fixture
def migration_paths(tmp_path: Path) -> dict[str, Path]:
    """Per-test tmp paths for two bridge deployments + bundle + signing keys."""
    paths: dict[str, Path] = {
        "bridge_a_db": tmp_path / "bridge-a" / "episodic.db",
        "bridge_b_dir": tmp_path / "bridge-b",
        "bundle": tmp_path / "bundle.aer",
        "signing_key": tmp_path / "keys" / "export_signing.key",
        "trusted_keys_dir": tmp_path / "trusted_keys",
    }
    paths["bridge_a_db"].parent.mkdir(parents=True, exist_ok=True)
    paths["bridge_b_dir"].mkdir(parents=True, exist_ok=True)
    return paths


@pytest.mark.asyncio
async def test_layer3_export_import_round_trip(
    migration_paths: dict[str, Path],
) -> None:
    """End-to-end migration: A populates episodic → export/verify/import → B serves the chain."""
    saved: dict[str, str | None] = {}
    try:
        # ---------------- Bridge A: seed episodic ----------------
        _set_env("AEROS_EPISODIC_DB", str(migration_paths["bridge_a_db"]), saved)
        _set_env("AEROS_EXECUTION_STORE_DB", "", saved)
        _set_env("AEROS_EVOLUTION_AUDIT_DB", "", saved)

        async with lifespan(app):
            app.state.upgrade_validator = UpgradeValidator(
                persona=PersonaProfile(
                    name="test-permissive",
                    risk_appetite="aggressive",
                    accept_unsoaked_ecm=True,
                )
            )
            bridge_a_identity = app.state.persistent_agent.identity_hash
            transport = ASGITransport(app=app)
            async with AsyncClient(transport=transport, base_url="http://test") as client:
                identity_resp = await client.get("/api/agent/identity")
                assert identity_resp.status_code == 200
                bridge_a_api_identity = identity_resp.json()["identity_hash"]
                assert bridge_a_api_identity == bridge_a_identity
                for _ in range(3):
                    r = await client.post("/api/intent", json=_intent_body())
                    assert r.status_code == 200, r.text

        # Bridge A wrote at least one episodic row to disk (the lifespan
        # also emits an emergency_stop on shutdown, so the count is ≥ 4
        # in practice; we don't pin the exact value because adding new
        # audit kinds elsewhere shouldn't break this test).
        conn = sqlite3.connect(str(migration_paths["bridge_a_db"]))
        try:
            bridge_a_row_count = conn.execute(
                "SELECT COUNT(*) FROM episodic"
            ).fetchone()[0]
            bridge_a_kinds = {
                row[0]
                for row in conn.execute("SELECT DISTINCT kind FROM episodic").fetchall()
            }
        finally:
            conn.close()
        assert bridge_a_row_count > 0, "bridge A must have written episodic rows"
        assert "migration_import" not in bridge_a_kinds, (
            "fresh bridge must not pre-stamp itself with a migration_import marker"
        )

        # ---------------- export → verify → import ----------------
        export_bridge_dir = _build_export_bridge_dir(
            migration_paths["bundle"].parent
        )
        export_rc = migrate.cmd_export(
            argparse.Namespace(
                output=str(migration_paths["bundle"]),
                bridge_dir=str(export_bridge_dir),
                episodic_db=str(migration_paths["bridge_a_db"]),
                signing_key=str(migration_paths["signing_key"]),
                trusted_keys_dir=str(migration_paths["trusted_keys_dir"]),
                generate_key=True,
                signer_name="migration-e2e",
                runtime_version=None,
                expected_identity_hash=None,
            )
        )
        assert export_rc == 0
        assert migration_paths["bundle"].is_file()

        verify_rc = migrate.cmd_verify(
            argparse.Namespace(
                bundle=str(migration_paths["bundle"]),
                trusted_keys_dir=str(migration_paths["trusted_keys_dir"]),
            )
        )
        assert verify_rc == 0, "verify must pass on a freshly-exported, signed bundle"

        import_rc = migrate.cmd_import(
            argparse.Namespace(
                bundle=str(migration_paths["bundle"]),
                target=str(migration_paths["bridge_b_dir"]),
                trusted_keys_dir=str(migration_paths["trusted_keys_dir"]),
                migrate=False,
            )
        )
        assert import_rc == 0, "fresh import must succeed"
        bridge_b_db = migration_paths["bridge_b_dir"] / "episodic.db"
        assert bridge_b_db.is_file()

        # AC-1 (source rows preserved verbatim) + AC-3 (one new marker per import).
        conn = sqlite3.connect(str(bridge_b_db))
        try:
            total_b = conn.execute("SELECT COUNT(*) FROM episodic").fetchone()[0]
            mig_b = conn.execute(
                "SELECT COUNT(*) FROM episodic WHERE kind = 'migration_import'"
            ).fetchone()[0]
        finally:
            conn.close()
        assert mig_b == 1, "AC-3: exactly one migration_import marker per import"
        assert total_b - mig_b == bridge_a_row_count, (
            f"AC-1: source rows preserved (a={bridge_a_row_count}, "
            f"b non-marker={total_b - mig_b})"
        )

        # ---------------- Bridge B: serve the migrated chain ----------------
        _set_env("AEROS_EPISODIC_DB", str(bridge_b_db), saved)

        async with lifespan(app):
            app.state.upgrade_validator = UpgradeValidator(
                persona=PersonaProfile(
                    name="test-permissive",
                    risk_appetite="aggressive",
                    accept_unsoaked_ecm=True,
                )
            )
            bridge_b_identity = app.state.persistent_agent.identity_hash
            transport = ASGITransport(app=app)
            async with AsyncClient(transport=transport, base_url="http://test") as client:
                identity_resp = await client.get("/api/agent/identity")
                assert identity_resp.status_code == 200
                bridge_b_api_identity = identity_resp.json()["identity_hash"]

                audit_resp = await client.get("/api/evolution/audit")
                assert audit_resp.status_code == 200
                audit = audit_resp.json()

        # Identity invariance: identity_hash byte-equal across the migration.
        assert bridge_b_identity == bridge_a_identity, (
            "Layer 3 identity invariance: same configs MUST yield byte-equal identity_hash"
        )
        assert bridge_b_api_identity == bridge_a_api_identity

        # Belief 5: the cross-deployment boundary surfaces
        # in /api/evolution/audit so an operator does not see a silent
        # gap between the source's last governed event and the
        # destination's first locally-recorded one.
        migration_rows = [e for e in audit if e.get("action") == "migration_import"]
        assert len(migration_rows) == 1, (
            "GET /api/evolution/audit MUST surface exactly one migration_import "
            f"action; got actions={[e.get('action') for e in audit]}"
        )
        marker = migration_rows[0]
        assert marker["from_version"] == bridge_a_identity, (
            "marker from_version is the source identity_hash"
        )
        assert marker["to_version"] == bridge_b_identity, (
            "marker to_version is the destination identity_hash (AC-4: ==source)"
        )
        assert marker.get("migration", {}).get("episodic_rows_imported") == bridge_a_row_count
        assert marker.get("reason", "").startswith("Agent migrated from bridge ")

    finally:
        _restore_env(saved)

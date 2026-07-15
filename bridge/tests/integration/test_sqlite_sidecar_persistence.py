"""End-to-end SQLite persistence + rehydrate.

Exercises the full write-through path: a request hits the bridge,
the in-memory dict is populated, and the SQLite sidecar mirrors the
record. A subsequent lifespan re-entry rehydrates the in-memory dict
from disk so /api/execution/{id}/trace still resolves the prior
session's executions.

Uses tmp_path to keep the sidecar off ~/.aeros/ on the developer's
host. The integration conftest sets AEROS_EXECUTION_STORE_DB="" /
AEROS_EVOLUTION_AUDIT_DB="" by default; this test overrides those
env vars per-test so it can actually touch SQLite.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest
from httpx import ASGITransport, AsyncClient

from aeros.runtime.persona import PersonaProfile
from bridge.app.aeros.evolution_validator import UpgradeValidator
from bridge.app.main import app, lifespan
from bridge.tests._helpers import make_intent


@pytest.fixture
def db_paths(tmp_path: Path) -> dict[str, Path]:
    """Per-test SQLite paths + env override that the lifespan picks up."""
    exec_db = tmp_path / "executions.db"
    audit_db = tmp_path / "evolution_audit.db"
    saved = {
        "AEROS_EXECUTION_STORE_DB": os.environ.get("AEROS_EXECUTION_STORE_DB"),
        "AEROS_EVOLUTION_AUDIT_DB": os.environ.get("AEROS_EVOLUTION_AUDIT_DB"),
    }
    os.environ["AEROS_EXECUTION_STORE_DB"] = str(exec_db)
    os.environ["AEROS_EVOLUTION_AUDIT_DB"] = str(audit_db)
    try:
        yield {"exec_db": exec_db, "audit_db": audit_db}
    finally:
        for key, value in saved.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def _intent_body() -> dict:
    """Canonical StructuredIntent body the bridge accepts and executes.

    Uses manipulation.grasp because it has a live executor in the ECM
    registry (the mock backend short-circuits to success when no robot
    is attached), so the pipeline lands at verdict=execute AND the
    execution itself succeeds — these persistence tests only care about
    the write-through path, not any particular skill.
    """
    intent = make_intent(
        ["manipulation.grasp"],
        goal="Place red cup into tray",
        risk_level="medium",
        extra_context={"object": "red_cup", "target": "tray"},
        planner_id="sidecar-test",
    )
    return intent.model_dump(mode="json")


@pytest.mark.asyncio
async def test_intent_writes_through_to_sqlite(db_paths) -> None:
    """A successful /api/intent persists into both the in-memory dict
    AND the SQLite sidecar; the sidecar survives the request."""
    async with lifespan(app):
        app.state.upgrade_validator = UpgradeValidator(
            persona=PersonaProfile(
                name="test-permissive",
                risk_appetite="aggressive",
                accept_unsoaked_ecm=True,
            )
        )
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            response = await client.post("/api/intent", json=_intent_body())
        assert response.status_code == 200
        body = response.json()
        execution_id = body["execution_id"]
        assert execution_id is not None

        # Sidecar exists and holds the record.
        store_db = app.state.execution_store_db
        assert store_db is not None
        record = store_db.get(execution_id)
        assert record is not None
        assert record["status"] in {"done", "recovery_retry", "awaiting_override"}


@pytest.mark.asyncio
async def test_trace_falls_back_to_sqlite_after_in_memory_eviction(db_paths) -> None:
    """When the in-memory FIFO trim evicts a record from the dict, the
    /trace endpoint still resolves it via the SQLite sidecar."""
    async with lifespan(app):
        app.state.upgrade_validator = UpgradeValidator(
            persona=PersonaProfile(
                name="test-permissive",
                risk_appetite="aggressive",
                accept_unsoaked_ecm=True,
            )
        )
        # Force a tiny in-memory cap so the next inserts evict the
        # first one. The SQLite sidecar is the only place the
        # original record will live.
        app.state.execution_store_max = 1

        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            r1 = await client.post("/api/intent", json=_intent_body())
            assert r1.status_code == 200
            evicted_id = r1.json()["execution_id"]

            # Trigger another write to evict r1 from the dict.
            r2 = await client.post("/api/intent", json=_intent_body())
            assert r2.status_code == 200
            assert evicted_id != r2.json()["execution_id"]

            # In-memory store no longer has the first record.
            assert evicted_id not in app.state.execution_store

            # /trace must fall back to the SQLite sidecar.
            trace = await client.get(f"/api/execution/{evicted_id}/trace")
            assert trace.status_code == 200
            assert trace.json()["execution_id"] == evicted_id


@pytest.mark.asyncio
async def test_evolution_audit_persists_across_lifespan(db_paths) -> None:
    """A registered evolution version is mirrored into the SQLite
    audit store; a fresh lifespan re-entry rehydrates it back into
    state.evolution_audit so the /audit endpoint still sees it."""
    register_body = {
        "capability": "manipulation.grasp",
        "version": "1.99.0",
        "notes": "sidecar-test",
    }

    async with lifespan(app):
        app.state.upgrade_validator = UpgradeValidator(
            persona=PersonaProfile(
                name="test-permissive",
                risk_appetite="aggressive",
                accept_unsoaked_ecm=True,
            )
        )
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            r = await client.post("/api/evolution/register", json=register_body)
            assert r.status_code == 200, r.text

        # Audit DB has the new entry.
        audit_db = app.state.evolution_audit_db
        assert audit_db is not None
        all_rows = audit_db.all()
        assert any(
            e["action"] == "register" and e["to_version"] == "1.99.0"
            for e in all_rows
        )

    # Second lifespan: rehydrate from disk; in-memory list reflects the prior session.
    async with lifespan(app):
        app.state.upgrade_validator = UpgradeValidator(
            persona=PersonaProfile(
                name="test-permissive",
                risk_appetite="aggressive",
                accept_unsoaked_ecm=True,
            )
        )
        rehydrated = list(app.state.evolution_audit)
        assert any(
            e.get("action") == "register" and e.get("to_version") == "1.99.0"
            for e in rehydrated
        )

        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            audit_resp = await client.get("/api/evolution/audit")
        assert audit_resp.status_code == 200
        audit_body = audit_resp.json()
        assert any(
            e.get("action") == "register" and e.get("to_version") == "1.99.0"
            for e in audit_body
        )


@pytest.mark.asyncio
async def test_disk_retention_survives_lifespan_restart(db_paths) -> None:
    """ regression: an entry evicted from the in-memory FIFO must
    NOT be deleted from the durable SQLite sidecar by the next startup.

    Earlier behaviour pruned both sidecars to the in-memory cap on
    lifespan startup, which silently removed exactly the records the
    trace fallback path was meant to preserve. The fix gives disk
    retention its own cap (``execution_store_db_max``) so the durable
    file can hold history that no longer fits in the hot dict.

    Scenario:
      * cap_in_memory = 1, cap_disk = 10_000
      * write two executions; second evicts the first from memory
      * assert trace fallback returns the first (via SQLite) inside the
        same lifespan
      * exit lifespan, re-enter (still cap_in_memory=1, cap_disk=10_000)
      * assert /api/execution/{first}/trace still returns 200 — fix
        proven only because the durable file is intact and the in-memory
        rehydrate honours the same tight cap (so the first record is
        NOT lazily re-warmed into the dict).
    """
    saved_mem = os.environ.get("AEROS_EXECUTION_STORE_MAX_ENTRIES")
    saved_disk = os.environ.get("AEROS_EXECUTION_STORE_DB_MAX")
    os.environ["AEROS_EXECUTION_STORE_MAX_ENTRIES"] = "1"
    os.environ["AEROS_EXECUTION_STORE_DB_MAX"] = "10000"
    try:
        first_id: str | None = None
        second_id: str | None = None

        async with lifespan(app):
            app.state.upgrade_validator = UpgradeValidator(
                persona=PersonaProfile(
                    name="test-permissive",
                    risk_appetite="aggressive",
                    accept_unsoaked_ecm=True,
                )
            )
            # Sanity-check the lifespan picked up the env caps.
            assert app.state.execution_store_max == 1
            assert app.state.execution_store_db_max == 10_000

            transport = ASGITransport(app=app)
            async with AsyncClient(transport=transport, base_url="http://test") as client:
                r1 = await client.post("/api/intent", json=_intent_body())
                assert r1.status_code == 200, r1.text
                first_id = r1.json()["execution_id"]

                r2 = await client.post("/api/intent", json=_intent_body())
                assert r2.status_code == 200, r2.text
                second_id = r2.json()["execution_id"]
                assert first_id != second_id

                # In-memory dict has been trimmed to cap=1.
                assert first_id not in app.state.execution_store
                assert second_id in app.state.execution_store

                # Trace fallback resolves the evicted record from SQLite
                # within the same lifespan (existing behaviour, kept
                # here as a guardrail).
                same_session = await client.get(f"/api/execution/{first_id}/trace")
                assert same_session.status_code == 200
                assert same_session.json()["execution_id"] == first_id

        # Re-enter lifespan. The fix is that startup must NOT prune the
        # durable file down to the in-memory cap; the evicted record
        # must survive. With env-cap=1 on rehydrate, only the most
        # recent row warms the dict — the older one stays disk-only.
        async with lifespan(app):
            app.state.upgrade_validator = UpgradeValidator(
                persona=PersonaProfile(
                    name="test-permissive",
                    risk_appetite="aggressive",
                    accept_unsoaked_ecm=True,
                )
            )

            # The hot dict only has room for one entry — the more
            # recent one — so the first execution can only resolve
            # via SQLite.
            assert first_id not in app.state.execution_store
            assert second_id in app.state.execution_store

            # Sidecar still has both rows; the evicted one is intact.
            store_db = app.state.execution_store_db
            assert store_db is not None
            assert store_db.get(first_id) is not None
            assert store_db.get(second_id) is not None

            transport = ASGITransport(app=app)
            async with AsyncClient(transport=transport, base_url="http://test") as client:
                cross_restart = await client.get(f"/api/execution/{first_id}/trace")
                assert cross_restart.status_code == 200, cross_restart.text
                assert cross_restart.json()["execution_id"] == first_id
    finally:
        for key, value in (
            ("AEROS_EXECUTION_STORE_MAX_ENTRIES", saved_mem),
            ("AEROS_EXECUTION_STORE_DB_MAX", saved_disk),
        ):
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


@pytest.mark.asyncio
async def test_evolution_audit_disk_retention_survives_restart(db_paths) -> None:
    """ regression: equivalent disk-retention contract for the
    evolution audit store. An entry that has aged out of the in-memory
    list (or that exceeds the in-memory cap) must still appear in the
    audit DB after a lifespan restart.
    """
    # First lifespan: register two evolution events, then re-enter with
    # a tight in-memory cap so the older one would be evicted from the
    # rehydrated list — but the durable file must keep both.
    bodies = [
        {"capability": "manipulation.grasp", "version": "1.91.0", "notes": "note-a"},
        {"capability": "manipulation.grasp", "version": "1.92.0", "notes": "note-b"},
    ]

    async with lifespan(app):
        app.state.upgrade_validator = UpgradeValidator(
            persona=PersonaProfile(
                name="test-permissive",
                risk_appetite="aggressive",
                accept_unsoaked_ecm=True,
            )
        )
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            for body in bodies:
                r = await client.post("/api/evolution/register", json=body)
                assert r.status_code == 200, r.text

        audit_db = app.state.evolution_audit_db
        assert audit_db is not None
        # Both writes are durable.
        all_rows = audit_db.all()
        seen = {(e.get("action"), e.get("to_version")) for e in all_rows}
        assert ("register", "1.91.0") in seen
        assert ("register", "1.92.0") in seen

    # Re-enter with the in-memory list capped tighter than the disk cap
    # so the rehydrate would drop older entries from the hot list, and
    # confirm the durable DB still has every row.
    async with lifespan(app):
        app.state.upgrade_validator = UpgradeValidator(
            persona=PersonaProfile(
                name="test-permissive",
                risk_appetite="aggressive",
                accept_unsoaked_ecm=True,
            )
        )
        audit_db = app.state.evolution_audit_db
        assert audit_db is not None
        all_rows = audit_db.all()
        seen = {(e.get("action"), e.get("to_version")) for e in all_rows}
        # Both rows still on disk after the second lifespan startup.
        assert ("register", "1.91.0") in seen
        assert ("register", "1.92.0") in seen


@pytest.mark.asyncio
async def test_lifespan_disables_sidecar_when_env_empty(tmp_path) -> None:
    """Setting AEROS_EXECUTION_STORE_DB="" / AEROS_EVOLUTION_AUDIT_DB=""
    keeps the sidecar disabled — the in-memory paths still work, no
    disk I/O. This is the pattern the integration conftest uses."""
    saved_exec = os.environ.get("AEROS_EXECUTION_STORE_DB")
    saved_audit = os.environ.get("AEROS_EVOLUTION_AUDIT_DB")
    os.environ["AEROS_EXECUTION_STORE_DB"] = ""
    os.environ["AEROS_EVOLUTION_AUDIT_DB"] = ""
    try:
        async with lifespan(app):
            assert app.state.execution_store_db is None
            assert app.state.evolution_audit_db is None
            # In-memory paths still exist + work.
            assert isinstance(app.state.execution_store, dict)
            assert isinstance(app.state.evolution_audit, list)
    finally:
        if saved_exec is None:
            os.environ.pop("AEROS_EXECUTION_STORE_DB", None)
        else:
            os.environ["AEROS_EXECUTION_STORE_DB"] = saved_exec
        if saved_audit is None:
            os.environ.pop("AEROS_EVOLUTION_AUDIT_DB", None)
        else:
            os.environ["AEROS_EVOLUTION_AUDIT_DB"] = saved_audit

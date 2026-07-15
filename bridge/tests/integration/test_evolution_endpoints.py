"""Integration tests for /api/evolution/* (phase B).

The load-bearing claim these tests pin: switching ECM versions does NOT
flip identity_hash (Belief 2). Adding / removing a capability NAME would,
but version evolution must not.
"""

from __future__ import annotations

import pytest


@pytest.mark.asyncio
async def test_active_endpoint_lists_initial_versions(client) -> None:
    resp = await client.get("/api/evolution/active")
    assert resp.status_code == 200
    body = resp.json()
    # Each shipped contract carries its own contract_version; ,
    # ,  each shipped a 1.1.0 superset for one capability;
    #  then bumped navigation, manipulation.place, and
    # manipulation.fold_and_pinch with declared parameter bounds.
    assert body["manipulation.grasp"] == "1.0.0"
    assert body["manipulation.fold_and_pinch"] == "1.1.0"
    assert body["navigation.move_to"] == "1.2.0"
    assert body["perception.locate_object"] == "1.1.0"
    assert body["manipulation.place"] == "1.2.0"


@pytest.mark.asyncio
async def test_registry_endpoint_lists_known_versions(client) -> None:
    resp = await client.get("/api/evolution/registry")
    assert resp.status_code == 200
    body = resp.json()
    assert "manipulation.grasp" in body
    assert "1.0.0" in body["manipulation.grasp"]


@pytest.mark.asyncio
async def test_register_new_version_returns_accepted(client) -> None:
    resp = await client.post(
        "/api/evolution/register",
        json={
            "capability": "manipulation.grasp",
            "version": "1.1.0",
            "notes": "added force_torque feedback",
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["accepted"] is True
    assert "1.1.0" in body["known_versions"]
    # Active version unchanged — register only adds, doesn't switch.
    assert body["active_version"] == "1.0.0"


@pytest.mark.asyncio
async def test_register_duplicate_version_is_idempotent(client) -> None:
    # First register
    await client.post(
        "/api/evolution/register",
        json={"capability": "manipulation.grasp", "version": "1.2.0"},
    )
    # Same version again
    resp = await client.post(
        "/api/evolution/register",
        json={"capability": "manipulation.grasp", "version": "1.2.0"},
    )
    body = resp.json()
    assert body["accepted"] is False
    assert "already known" in body["message"]


@pytest.mark.asyncio
async def test_register_unknown_capability_404(client) -> None:
    resp = await client.post(
        "/api/evolution/register",
        json={"capability": "ghost.skill", "version": "1.0.0"},
    )
    assert resp.status_code == 404


@pytest.mark.asyncio
async def test_upgrade_preserves_identity_hash(client) -> None:
    """Belief 2 invariance — upgrade must NOT flip identity_hash."""
    pre = (await client.get("/api/agent/identity")).json()
    pre_hash = pre["identity_hash"]

    # Register the new version, then upgrade to it.
    await client.post(
        "/api/evolution/register",
        json={"capability": "manipulation.grasp", "version": "2.0.0"},
    )
    resp = await client.post(
        "/api/evolution/upgrade",
        json={
            "capability": "manipulation.grasp",
            "version": "2.0.0",
            "reason": "test invariance",
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["accepted"] is True
    assert body["active_version"] == "2.0.0"
    assert body["previous_version"] == "1.0.0"

    # Hash should be byte-identical.
    assert body["identity_hash"] == pre_hash, (
        f"Belief 2 violated! upgrade flipped identity:\n"
        f"  before: {pre_hash}\n  after:  {body['identity_hash']}"
    )
    assert body["identity_drift"] == 0.0


@pytest.mark.asyncio
async def test_upgrade_to_unregistered_version_400(client) -> None:
    resp = await client.post(
        "/api/evolution/upgrade",
        json={"capability": "manipulation.grasp", "version": "99.99.99"},
    )
    assert resp.status_code == 400


@pytest.mark.asyncio
async def test_upgrade_to_current_version_no_op(client) -> None:
    """Upgrading to the already-active version is a no-op, not an error."""
    # manipulation.grasp still ships at contract_version=1.0.0 (no v2
    # was introduced for grasp by any of /35/40); it's the
    # cleanest target for this no-op check.
    resp = await client.post(
        "/api/evolution/upgrade",
        json={"capability": "manipulation.grasp", "version": "1.0.0"},
    )
    body = resp.json()
    assert body["accepted"] is False
    assert "already on" in body["message"]


@pytest.mark.asyncio
async def test_rollback_returns_to_previous_version(client) -> None:
    # manipulation.grasp ships at contract_version=1.0.0, so after the
    # register + upgrade below, 1.0.0 is a known earlier version the
    # rollback endpoint accepts as a target.
    pre = (await client.get("/api/agent/identity")).json()
    pre_hash = pre["identity_hash"]

    await client.post(
        "/api/evolution/register",
        json={"capability": "manipulation.grasp", "version": "1.5.0"},
    )
    await client.post(
        "/api/evolution/upgrade",
        json={"capability": "manipulation.grasp", "version": "1.5.0"},
    )
    rollback = await client.post(
        "/api/evolution/rollback",
        json={
            "capability": "manipulation.grasp",
            "version": "1.0.0",
            "reason": "regression in 1.5.0",
        },
    )
    body = rollback.json()
    assert body["accepted"] is True
    assert body["active_version"] == "1.0.0"
    # Hash invariance holds across rollback too.
    assert body["identity_hash"] == pre_hash


@pytest.mark.asyncio
async def test_rollback_to_unregistered_version_400(client) -> None:
    resp = await client.post(
        "/api/evolution/rollback",
        json={"capability": "manipulation.grasp", "version": "0.0.0"},
    )
    assert resp.status_code == 400


@pytest.mark.asyncio
async def test_audit_records_actions_in_order(client) -> None:
    # Reset isn't available; test in a way that doesn't depend on state.
    audit_before_resp = await client.get("/api/evolution/audit")
    n_before = len(audit_before_resp.json())

    # manipulation.grasp still ships at contract_version=1.0.0 (no v2
    # was introduced for grasp by any of /35/40); use it for this
    # audit-ordering check so the test stays decoupled from those v2
    # evolutions which moved the active version off 1.0.0.
    await client.post(
        "/api/evolution/register",
        json={"capability": "manipulation.grasp", "version": "1.3.0"},
    )
    await client.post(
        "/api/evolution/upgrade",
        json={"capability": "manipulation.grasp", "version": "1.3.0"},
    )
    audit = (await client.get("/api/evolution/audit")).json()
    new_rows = audit[n_before:]
    assert len(new_rows) == 2
    assert new_rows[0]["action"] == "register"
    assert new_rows[1]["action"] == "upgrade"
    assert new_rows[1]["from_version"] == "1.0.0"
    assert new_rows[1]["to_version"] == "1.3.0"

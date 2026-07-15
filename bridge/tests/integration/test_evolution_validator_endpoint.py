"""Integration tests for the /api/evolution/upgrade validator path (phase B).

Uses a SEPARATE conftest with the default conservative persona so the
validator's blocking behaviour is observable end-to-end. Tests the
interplay between persona, force_major_bump, and the audit chain.
"""

from __future__ import annotations

import pytest
from httpx import ASGITransport, AsyncClient

from bridge.app.main import app, lifespan


@pytest.fixture
async def strict_client():
    """Client where the bridge runs with the default persona (no overrides).

    Default persona = conservative-leaning balanced + accept_unsoaked_ecm=False
    + min_ecm_soak_days=7. With this fixture, major bumps and freshly-registered
    versions get blocked unless the request explicitly opts in.
    """
    async with lifespan(app):
        # Note: NOT replacing the validator like the permissive conftest does.
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as c:
            yield c


@pytest.mark.asyncio
async def test_major_bump_rejected_without_force(strict_client) -> None:
    """1.0.0 → 2.0.0 with the default persona must be denied — no force flag."""
    await strict_client.post(
        "/api/evolution/register",
        json={"capability": "manipulation.grasp", "version": "2.0.0"},
    )
    resp = await strict_client.post(
        "/api/evolution/upgrade",
        json={"capability": "manipulation.grasp", "version": "2.0.0"},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["accepted"] is False
    # The reason can be either major_bump (default persona is "balanced")
    # or soak_window (registered just now). Both are valid rejections.
    assert any(
        kind in body["message"]
        for kind in ("semver.major_bump", "persona.soak_window")
    )
    # active_version must NOT have flipped.
    assert body["active_version"] == "1.0.0"


@pytest.mark.asyncio
async def test_major_bump_accepted_with_force(strict_client) -> None:
    """force_major_bump=true unblocks the major-bump check, but soak still bites."""
    await strict_client.post(
        "/api/evolution/register",
        json={"capability": "manipulation.grasp", "version": "2.5.0"},
    )
    resp = await strict_client.post(
        "/api/evolution/upgrade",
        json={
            "capability": "manipulation.grasp",
            "version": "2.5.0",
            "force_major_bump": True,
        },
    )
    body = resp.json()
    # Still rejected because soak window — but reason should be soak, not major.
    if not body["accepted"]:
        assert "persona.soak_window" in body["message"]
        assert "semver.major_bump" not in body["message"]


@pytest.mark.asyncio
async def test_minor_bump_rejected_by_soak(strict_client) -> None:
    """A non-major bump still trips on the soak window with default persona."""
    # manipulation.grasp still ships at 1.0.0; pick a fresh minor bump
    # so the test exercises soak rejection without colliding with the
    #  /  /  baked-in 1.1.0 active versions.
    await strict_client.post(
        "/api/evolution/register",
        json={"capability": "manipulation.grasp", "version": "1.1.0"},
    )
    resp = await strict_client.post(
        "/api/evolution/upgrade",
        json={"capability": "manipulation.grasp", "version": "1.1.0"},
    )
    body = resp.json()
    assert body["accepted"] is False
    assert "persona.soak_window" in body["message"]


@pytest.mark.asyncio
async def test_rejection_records_upgrade_rejected_audit_entry(strict_client) -> None:
    """A blocked upgrade must still leave an audit row so the operator can
    see what was attempted and why."""
    await strict_client.post(
        "/api/evolution/register",
        json={"capability": "perception.locate_object", "version": "1.2.0"},
    )
    audit_before = (await strict_client.get("/api/evolution/audit")).json()
    n_before = len(audit_before)

    await strict_client.post(
        "/api/evolution/upgrade",
        json={"capability": "perception.locate_object", "version": "1.2.0"},
    )
    audit_after = (await strict_client.get("/api/evolution/audit")).json()
    new_rows = audit_after[n_before:]
    rejection_actions = [r["action"] for r in new_rows if r["action"] == "upgrade_rejected"]
    assert rejection_actions, "expected at least one upgrade_rejected audit row"

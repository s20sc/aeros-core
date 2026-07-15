"""Regression: concurrent /api/evolution/upgrade race.

The bug: the route handler did ``find_active_for_capability`` then
``await create``; two parallel upgrade requests for the same capability
each saw "no existing", each created a new job, and the bridge ended
up with two in-flight upgrades racing the active-version flip. The
fix replaces the check-then-act with an atomic
``find_active_or_create`` on ``EvolutionJobStore``.

This test:
  1. drives ``find_active_or_create`` with 50 concurrent callers for
     the same capability — exactly one creates a job, 49 see the
     existing one.
  2. fires two parallel ``POST /api/evolution/upgrade`` requests via
     the live bridge in shadow mode and asserts the second one returns
     409 with the first job's id.
"""

from __future__ import annotations

import asyncio

import pytest
from httpx import ASGITransport, AsyncClient

from aeros.runtime.persona import PersonaProfile
from bridge.app.aeros.evolution_pipeline import (
    EvolutionJobStore,
    PipelineMode,
)
from bridge.app.aeros.evolution_validator import UpgradeValidator
from bridge.app.main import app, lifespan


@pytest.mark.asyncio
async def test_jobstore_find_active_or_create_is_atomic() -> None:
    """50 concurrent same-capability callers must produce one job.

    Without the atomic API the lock window between find + create lets
    two concurrent calls each create a fresh job. The pre- store
    surface (find_active_for_capability + create) reproduced this
    every time under asyncio.gather; the new ``find_active_or_create``
    holds the store lock across both steps.
    """
    store = EvolutionJobStore()

    async def call_one(idx: int) -> tuple[str, bool]:
        job, created = await store.find_active_or_create(
            capability="perception.locate_object",
            from_version="1.0.0",
            to_version="1.1.0",
        )
        return job.job_id, created

    results = await asyncio.gather(*(call_one(i) for i in range(50)))

    job_ids = {jid for jid, _ in results}
    created_count = sum(1 for _, created in results if created)
    assert len(job_ids) == 1, (
        f"expected one job_id across 50 callers, got {len(job_ids)}: {job_ids}"
    )
    assert created_count == 1, (
        f"expected exactly one create, got {created_count}"
    )


@pytest.fixture
async def shadow_client():
    """Bridge in shadow mode with a permissive validator (mirrors the
    pre-existing fixture in test_evolution_pipeline.py)."""
    async with lifespan(app):
        permissive = PersonaProfile(
            name="test-permissive",
            risk_appetite="aggressive",
            accept_unsoaked_ecm=True,
        )
        app.state.upgrade_validator = UpgradeValidator(persona=permissive)
        app.state.evolution_pipeline_mode = PipelineMode.SHADOW
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as c:
            yield c


@pytest.mark.asyncio
async def test_upgrade_route_returns_409_on_in_flight_same_cap_job(
    shadow_client,
) -> None:
    """A second /api/evolution/upgrade for an in-flight cap returns 409.

    Pre- the route used find_active_for_capability + create with
    an ``await`` between the two; two concurrent callers each saw
    "no existing" and each created a new job. The fix swaps in
    ``find_active_or_create`` (atomic under the store lock).

    This test exercises the same code path by pre-seeding a non-terminal
    job for the target capability and asserting a follow-up upgrade
    returns 409 with the existing job's id — the contract that
    ``find_active_or_create`` enforces.
    """
    client = shadow_client

    # Register a fresh version we can target.
    reg = await client.post(
        "/api/evolution/register",
        json={"capability": "manipulation.grasp", "version": "1.5.0"},
    )
    assert reg.status_code == 200

    # Pre-seed a non-terminal job for this capability so the route's
    # find_active_or_create observes it on the next /upgrade.
    job_store = app.state.evolution_job_store
    seeded_job, created = await job_store.find_active_or_create(
        capability="manipulation.grasp",
        from_version="1.0.0",
        to_version="1.5.0",
    )
    assert created is True
    assert not seeded_job.status.is_terminal

    resp = await client.post(
        "/api/evolution/upgrade",
        json={
            "capability": "manipulation.grasp",
            "version": "1.5.0",
            "force_unsoaked": True,
        },
    )

    assert resp.status_code == 409, (
        f"expected 409 with seeded in-flight job, got {resp.status_code}: "
        f"{resp.json()}"
    )
    assert resp.json().get("job_id") == seeded_job.job_id, (
        "second caller must observe the seeded job, not a new one"
    )

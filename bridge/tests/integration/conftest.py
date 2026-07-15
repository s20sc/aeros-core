"""Shared fixtures for integration tests."""

from __future__ import annotations

import os
import tempfile

# Force the bridge's episodic memory to the in-process list backend during
# integration tests so we never touch ~/.aeros/episodic.db on the host.
# Layer-1 persistence has its own dedicated tests under
# tests/runtime/test_episodic_persistence.py with tmp_path-scoped DB files.
os.environ.setdefault("AEROS_EPISODIC_DB", "")
# Same defence for the bridge's execution_store and
# evolution_audit SQLite sidecars. Their own dedicated tests under
# bridge/tests/bridge/test_execution_store_db.py and
# test_evolution_audit_store.py use tmp_path-scoped DB files.
os.environ.setdefault("AEROS_EXECUTION_STORE_DB", "")
os.environ.setdefault("AEROS_EVOLUTION_AUDIT_DB", "")
# Keep the persona auto-emit path's resident Ed25519 key
# off the host filesystem during integration tests. ensure_resident_keypair
# auto-generates if the file is missing, so a tmpdir-scoped path gives us a
# fresh keypair per test process and the test never persists keys.
_TEST_AUDIT_DIR = os.path.join(tempfile.gettempdir(), "aeros_integration_audit")
os.environ.setdefault(
    "AEROS_AUDIT_KEY_PATH",
    os.path.join(_TEST_AUDIT_DIR, "keys", "export_signing.key"),
)
os.environ.setdefault(
    "AEROS_TRUSTED_KEYS_DIR",
    os.path.join(_TEST_AUDIT_DIR, "trusted_keys"),
)

import pytest
from httpx import ASGITransport, AsyncClient

from aeros.runtime.persona import PersonaProfile
from bridge.app.aeros.evolution_validator import UpgradeValidator
from bridge.app.main import app, lifespan


@pytest.fixture
async def client():
    """Async test client that runs the full app lifespan (startup + shutdown).

    Uses the app's lifespan context manager so all components (planner, bridge,
    executor, etc.) are initialized exactly as they would be in production.

    The bridge's UpgradeValidator is replaced with a permissive
    one (aggressive persona + accept_unsoaked_ecm=True) so the existing
    integration tests that exercise upgrade mechanics work without
    fighting the soak-window / major-bump policy. Tests that specifically
    exercise the validator policy use a separate fixture and live in
    test_evolution_validator.py.
    """
    async with lifespan(app):
        # Override with a permissive persona for the validator only.
        permissive = PersonaProfile(
            name="test-permissive",
            risk_appetite="aggressive",
            accept_unsoaked_ecm=True,
        )
        app.state.upgrade_validator = UpgradeValidator(persona=permissive)
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as c:
            yield c

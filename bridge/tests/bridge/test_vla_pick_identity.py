"""Identity is invariant across a VLA backend swap (DoD Stage1-T1 #3).

Registering / running the ``manipulation.vla_pick`` capability with the
``stub`` backend vs the ``smolvla`` backend must leave the agent's
``identity_hash`` unchanged: identity is keyed on capability *name*, not on
which inference backend (or which ECM version) sits behind it. The swap is
nonetheless real — the two ECM instances report different backends.
"""

from __future__ import annotations

import asyncio

from aeros.runtime.persistent_agent import (
    IdentityManifest,
    hash_ecm_registry,
)
from bridge.app.main import _build_ecm_registry

_CAP = "manipulation.vla_pick"


def _identity_hash_for(backend: str, monkeypatch) -> tuple[str, str]:
    """Build the live registry with the given VLA backend; return (hash, backend)."""
    monkeypatch.setenv("AEROS_VLA_BACKEND", backend)
    registry = _build_ecm_registry(None)
    vla_ecm = registry[_CAP]
    manifest = IdentityManifest(
        system_prompt="fixed-system-prompt",
        env_policies_hash="fixed-env",
        policy_rules_hash="fixed-policy",
        ecm_registry_hash=hash_ecm_registry(sorted(registry.keys())),
    )
    return manifest.identity_hash, vla_ecm.backend


def test_identity_hash_invariant_across_backend_swap(monkeypatch) -> None:
    stub_hash, stub_backend = _identity_hash_for("stub", monkeypatch)
    smolvla_hash, smolvla_backend = _identity_hash_for("smolvla", monkeypatch)

    # The swap is real…
    assert stub_backend == "stub"
    assert smolvla_backend == "smolvla"
    assert stub_backend != smolvla_backend
    # …yet identity is unchanged: same capability name behind both backends.
    assert stub_hash == smolvla_hash


def test_vla_pick_capability_name_stable_across_backends(monkeypatch) -> None:
    for backend in ("stub", "smolvla"):
        monkeypatch.setenv("AEROS_VLA_BACKEND", backend)
        registry = _build_ecm_registry(None)
        assert _CAP in registry
        assert registry[_CAP].capability == _CAP


def test_both_backends_register_and_run_mock(monkeypatch) -> None:
    """Each backend can be registered and dispatched once (mock robot path)."""
    skill = type("S", (), {"parameters": {}, "contract": None})()
    for backend in ("stub", "smolvla"):
        monkeypatch.setenv("AEROS_VLA_BACKEND", backend)
        registry = _build_ecm_registry(None)
        result = asyncio.run(registry[_CAP].execute(skill=skill, world_state={}))
        assert result["success"] is True

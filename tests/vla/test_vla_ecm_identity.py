"""Identity + live-wiring gates for the three Franka VLA-ECMs.

Pins DoD Stage1-T2 #2/#3 for ``vla_pour_water`` / ``vla_place_plate`` /
``vla_place_bowl``:

  * each capability is actually wired into the live ECM registry
    (``_build_ecm_registry``) and the registered-capability list
    (``_REGISTERED_CAPABILITIES``) the bridge hashes into agent identity —
    i.e. the ECMs are on-line, not just importable;
  * each capability name enters ``ecm_registry_hash`` (adding/removing it
    flips the hash — identity tracks the capability set by name);
  * swapping the inference backend (``stub`` <-> ``smolvla``) does NOT change
    the capability set, so the identity hash is invariant across the swap.
"""

from __future__ import annotations

import pytest

pytest.importorskip("fastapi", reason="aeros[bridge] not installed")
pytest.importorskip("yaml", reason="ECM loader needs pyyaml")

from bridge.app.ecm.vla_place_bowl import VLAPlaceBowlECM  # noqa: E402
from bridge.app.ecm.vla_place_plate import VLAPlacePlateECM  # noqa: E402
from bridge.app.ecm.vla_pour_water import VLAPourWaterECM  # noqa: E402
from bridge.app.main import _REGISTERED_CAPABILITIES, _build_ecm_registry  # noqa: E402

from aeros.runtime.persistent_agent import hash_ecm_registry  # noqa: E402

_NEW_ECMS = [
    ("manipulation.vla_pour_water", VLAPourWaterECM),
    ("manipulation.vla_place_plate", VLAPlacePlateECM),
    ("manipulation.vla_place_bowl", VLAPlaceBowlECM),
]
_IDS = [cap for cap, _ in _NEW_ECMS]


@pytest.mark.parametrize("capability,ecm_cls", _NEW_ECMS, ids=_IDS)
def test_capability_is_registered_in_live_registry(capability: str, ecm_cls: type) -> None:
    """The capability is on-line: present in the registry the bridge dispatches
    against, mapped to its own ECM class, and in the hashed capability list."""
    registry = _build_ecm_registry(robot=None)
    assert capability in registry, f"{capability} not wired into _build_ecm_registry"
    assert isinstance(registry[capability], ecm_cls)
    assert registry[capability].capabilities == [capability]
    assert capability in _REGISTERED_CAPABILITIES


@pytest.mark.parametrize("capability,ecm_cls", _NEW_ECMS, ids=_IDS)
def test_capability_enters_registry_hash_by_name(capability: str, ecm_cls: type) -> None:
    """Dropping the capability from the set changes ecm_registry_hash, so the
    capability is a load-bearing part of the agent's identity (hash-by-name)."""
    full = list(_REGISTERED_CAPABILITIES)
    without = [c for c in full if c != capability]
    assert capability in full
    assert hash_ecm_registry(full) != hash_ecm_registry(without)


@pytest.mark.parametrize("capability,ecm_cls", _NEW_ECMS, ids=_IDS)
def test_backend_swap_does_not_change_capability_identity(capability: str, ecm_cls: type) -> None:
    """stub <-> smolvla is a sidecar property, not an identity property: the
    capability the ECM exposes (and thus its contribution to the hash) is the
    same under either backend."""
    stub = ecm_cls(robot=None, backend="stub")
    smol = ecm_cls(robot=None, backend="smolvla")
    assert stub.capabilities == smol.capabilities == [capability]
    assert stub.backend != smol.backend  # the label differs...
    # ...but the hashed identity contribution does not.
    assert hash_ecm_registry(stub.capabilities) == hash_ecm_registry(smol.capabilities)


def test_registry_hash_is_backend_invariant_end_to_end(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Building the whole live registry under stub vs smolvla yields the same
    ecm_registry_hash — the agent's identity survives a fleet-wide backend swap."""
    monkeypatch.setenv("AEROS_VLA_BACKEND", "stub")
    stub_keys = sorted(_build_ecm_registry(robot=None).keys())
    monkeypatch.setenv("AEROS_VLA_BACKEND", "smolvla")
    smol_keys = sorted(_build_ecm_registry(robot=None).keys())
    assert stub_keys == smol_keys
    assert hash_ecm_registry(stub_keys) == hash_ecm_registry(smol_keys)
    for cap, _ in _NEW_ECMS:
        assert cap in stub_keys

"""Persona-split acceptance: the refactor preserves persona_hash and
identity_hash byte-equal on every shipped fixture.

Per the AEROS design and HR-1, the post-refactor hash function reads
only ``PersonaCore.to_manifest_payload()``; the test pins the three hash
values that were captured pre-refactor (in an earlier commit)
and asserts they hold post-refactor for both ``persona_hash``
and the full ``IdentityManifest.identity_hash``.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from aeros.runtime.persistent_agent import IdentityManifest, hash_persona
from aeros.runtime.persona import PersonaProfile, load_persona, load_persona_core
from aeros.runtime.persona_adaptive import PersonaAdaptive
from aeros.runtime.persona_core import PersonaCore
from aeros.runtime.persona_resolver import effective_persona

REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIGS = REPO_ROOT / "bridge" / "configs"


# Captured 2026-05-03 against ``hash_persona(PersonaProfile.to_manifest_payload())``
# (the AEROS design). Post-refactor these MUST byte-equal
# ``hash_persona(PersonaCore.to_manifest_payload())``.
PERSONA_HASH_BASELINE: dict[str, str] = {
    "persona": "07dcad0365f7e7b5d9e6e189997d5a9f7ece9ce9775b8fe52f61c47012859bd3",
    "persona.cautious": "3589c8431262ce96fabc106918883632624dd50d941e5dc276f2796459be367a",
    "persona.ambitious": "de1535e4a2816fa0e34f59fb89218ee042ff9d238eb6ba9d63c118d71d192473",
}

# IdentityManifest.identity_hash baselines computed with deterministic
# placeholder values for the non-persona fields (system_prompt /
# env_policies_hash / policy_rules_hash / ecm_registry_hash / runtime /
# schema). The non-persona inputs are constants here so the assertion
# isolates persona_hash's contribution to identity_hash.
_BASELINE_SYSTEM_PROMPT = "aeros-bridge governance v0.5"
_BASELINE_ENV_POLICIES_HASH = "env_h"
_BASELINE_POLICY_RULES_HASH = "pol_h"
_BASELINE_ECM_REGISTRY_HASH = "ecm_h"

IDENTITY_HASH_BASELINE: dict[str, str] = {
    "persona": "4d9040b23f392a95f18418e6043d8f218ad2d6ff4f2cb952ebd76f9a89042f00",
    "persona.cautious": "3db7ee83ac844b5e2dbc445ad117ed0cfe5867d163b391ba39900a2bfaf49279",
    "persona.ambitious": "6abdb6bfc1fbbe817c3268cf2b908b36d5f05ef6fed5a16b20620630146375e5",
}


def _baseline_manifest(persona_hash: str) -> IdentityManifest:
    return IdentityManifest(
        system_prompt=_BASELINE_SYSTEM_PROMPT,
        env_policies_hash=_BASELINE_ENV_POLICIES_HASH,
        policy_rules_hash=_BASELINE_POLICY_RULES_HASH,
        ecm_registry_hash=_BASELINE_ECM_REGISTRY_HASH,
        persona_hash=persona_hash,
    )


@pytest.mark.parametrize("fixture", sorted(PERSONA_HASH_BASELINE))
def test_persona_hash_byte_equal_via_core(fixture: str) -> None:
    """``hash_persona(core.to_manifest_payload())`` matches the pinned baseline."""
    core = load_persona_core(CONFIGS / f"{fixture}.yaml")
    assert hash_persona(core.to_manifest_payload()) == PERSONA_HASH_BASELINE[fixture]


@pytest.mark.parametrize("fixture", sorted(PERSONA_HASH_BASELINE))
def test_persona_hash_byte_equal_via_profile_delegates_to_core(fixture: str) -> None:
    """``PersonaProfile.to_manifest_payload`` MUST delegate to PersonaCore."""
    profile = load_persona(CONFIGS / f"{fixture}.yaml")
    core_hash = hash_persona(profile.core.to_manifest_payload())
    profile_hash = hash_persona(profile.to_manifest_payload())
    assert core_hash == profile_hash == PERSONA_HASH_BASELINE[fixture]


@pytest.mark.parametrize("fixture", sorted(IDENTITY_HASH_BASELINE))
def test_identity_hash_byte_equal_against_baseline(fixture: str) -> None:
    """Full ``IdentityManifest.identity_hash`` byte-equals the kickoff baseline."""
    core = load_persona_core(CONFIGS / f"{fixture}.yaml")
    persona_hash = hash_persona(core.to_manifest_payload())
    manifest = _baseline_manifest(persona_hash)
    assert manifest.identity_hash == IDENTITY_HASH_BASELINE[fixture]


def test_three_fixtures_yield_three_distinct_hashes() -> None:
    """The three shipped personas must remain distinguishable by hash."""
    hashes = {
        name: hash_persona(load_persona_core(CONFIGS / f"{name}.yaml").to_manifest_payload())
        for name in PERSONA_HASH_BASELINE
    }
    assert len(set(hashes.values())) == 3


def test_resolver_returns_persona_profile_byte_equal_to_from_core() -> None:
    """4a invariant: ``effective_persona(core, [])`` == ``PersonaProfile.from_core(core)``."""
    for name in PERSONA_HASH_BASELINE:
        core = load_persona_core(CONFIGS / f"{name}.yaml")
        resolved = effective_persona(core, ())
        from_core = PersonaProfile.from_core(core)
        assert resolved == from_core
        assert resolved.to_manifest_payload() == core.to_manifest_payload()


def test_persona_adaptive_is_empty_before_first_adaptation() -> None:
    """After the persona split, PersonaAdaptive contributes nothing to the hash.

    HR-1 — adaptive bytes never enter persona_hash. The empty container
    is a structural placeholder for the persona-adaptation work.
    """
    a = PersonaAdaptive()
    b = PersonaAdaptive.empty()
    assert a == b
    # PersonaCore-only payload byte-equals the read-model payload because
    # the adaptive overlay is empty.
    core = PersonaCore(risk_appetite="aggressive", verbosity="terse")
    profile = PersonaProfile.from_core(core, adaptive=a)
    assert profile.to_manifest_payload() == core.to_manifest_payload()


def test_default_personacore_yields_distinct_hash_from_empty_payload() -> None:
    """Empty dict (no persona layer) hash MUST differ from default PersonaCore hash."""
    assert hash_persona({}) != hash_persona(PersonaCore().to_manifest_payload())

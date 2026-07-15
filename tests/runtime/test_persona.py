"""Tests for PersonaProfile loading and identity-hash integration (phase F)."""

from __future__ import annotations

from pathlib import Path

import pytest

from aeros.runtime.persistent_agent import (
    IdentityManifest,
    hash_persona,
)
from aeros.runtime.persona import PersonaProfile, load_persona


def test_default_profile_is_neutral() -> None:
    p = PersonaProfile()
    assert p.name == "default"
    assert p.risk_appetite == "balanced"
    assert p.human_check == "on_high_risk"
    assert p.value_ordering == "human_first"
    assert p.verbosity == "balanced"
    assert p.accept_unsoaked_ecm is False
    assert p.min_ecm_soak_days == 7


def test_load_returns_default_when_file_missing(tmp_path: Path) -> None:
    p = load_persona(tmp_path / "absent.yaml")
    assert p == PersonaProfile()


def test_load_default_yaml(tmp_path: Path) -> None:
    yaml_file = tmp_path / "persona.yaml"
    yaml_file.write_text(
        "persona:\n"
        "  name: test\n"
        "  description: test profile\n"
        "  risk_appetite: balanced\n"
        "  human_check: always\n"
        "  value_ordering: human_first\n"
        "  verbosity: terse\n"
        "  accept_unsoaked_ecm: true\n"
        "  min_ecm_soak_days: 14\n"
        "  tags:\n"
        "    - sample\n"
        "    - hospital\n",
        encoding="utf-8",
    )
    p = load_persona(yaml_file)
    assert p.name == "test"
    assert p.human_check == "always"
    assert p.verbosity == "terse"
    assert p.accept_unsoaked_ecm is True
    assert p.min_ecm_soak_days == 14
    assert p.tags == ("sample", "hospital")


def test_load_without_persona_wrapper(tmp_path: Path) -> None:
    """The top-level mapping IS the persona body — wrapper is optional."""
    yaml_file = tmp_path / "flat.yaml"
    yaml_file.write_text(
        "name: flat\nrisk_appetite: aggressive\n",
        encoding="utf-8",
    )
    p = load_persona(yaml_file)
    assert p.name == "flat"
    assert p.risk_appetite == "aggressive"


def test_invalid_risk_value_raises(tmp_path: Path) -> None:
    yaml_file = tmp_path / "bad.yaml"
    yaml_file.write_text(
        "persona:\n  risk_appetite: yolo\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="risk_appetite"):
        load_persona(yaml_file)


def test_invalid_human_check_raises(tmp_path: Path) -> None:
    yaml_file = tmp_path / "bad.yaml"
    yaml_file.write_text(
        "persona:\n  human_check: maybe\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="human_check"):
        load_persona(yaml_file)


def test_invalid_top_level_raises(tmp_path: Path) -> None:
    yaml_file = tmp_path / "bad.yaml"
    yaml_file.write_text("just_a_string\n", encoding="utf-8")
    with pytest.raises(ValueError, match="must be a mapping"):
        load_persona(yaml_file)


def test_tags_must_be_strings(tmp_path: Path) -> None:
    yaml_file = tmp_path / "bad.yaml"
    yaml_file.write_text(
        "persona:\n  tags:\n    - foo\n    - 42\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="tags"):
        load_persona(yaml_file)


# -------- hashing --------


def test_default_persona_yields_stable_hash() -> None:
    p1 = PersonaProfile()
    p2 = PersonaProfile()
    assert hash_persona(p1.to_manifest_payload()) == hash_persona(p2.to_manifest_payload())


def test_different_persona_yields_different_hash() -> None:
    a = PersonaProfile(risk_appetite="conservative")
    b = PersonaProfile(risk_appetite="aggressive")
    assert hash_persona(a.to_manifest_payload()) != hash_persona(b.to_manifest_payload())


def test_empty_payload_yields_distinct_hash_from_default_profile() -> None:
    """Hashing an empty dict (representing 'no persona layer') must not
    collide with the default PersonaProfile() hash."""
    assert hash_persona({}) != hash_persona(PersonaProfile().to_manifest_payload())


def test_manifest_persona_field_changes_identity_hash() -> None:
    base = IdentityManifest(
        system_prompt="x",
        env_policies_hash="env_h",
        policy_rules_hash="pol_h",
        ecm_registry_hash="ecm_h",
        persona_hash=hash_persona(PersonaProfile().to_manifest_payload()),
    )
    diff_persona = IdentityManifest(
        system_prompt="x",
        env_policies_hash="env_h",
        policy_rules_hash="pol_h",
        ecm_registry_hash="ecm_h",
        persona_hash=hash_persona(
            PersonaProfile(risk_appetite="aggressive").to_manifest_payload(),
        ),
    )
    assert base.identity_hash != diff_persona.identity_hash


def test_manifest_default_persona_hash_is_distinct_from_empty() -> None:
    """An IdentityManifest constructed without persona_hash must differ from
    one constructed with a default-PersonaProfile hash."""
    no_persona = IdentityManifest(
        system_prompt="x",
        env_policies_hash="env_h",
        policy_rules_hash="pol_h",
        ecm_registry_hash="ecm_h",
    )
    with_default_persona = IdentityManifest(
        system_prompt="x",
        env_policies_hash="env_h",
        policy_rules_hash="pol_h",
        ecm_registry_hash="ecm_h",
        persona_hash=hash_persona(PersonaProfile().to_manifest_payload()),
    )
    assert no_persona.identity_hash != with_default_persona.identity_hash


# -------- shipped fixtures --------


def test_shipped_persona_yaml_loads() -> None:
    """The default bridge/configs/persona.yaml must load without error."""
    repo_root = Path(__file__).resolve().parents[2]
    persona_path = repo_root / "bridge" / "configs" / "persona.yaml"
    p = load_persona(persona_path)
    assert p.name == "default"


def test_shipped_alternative_personas_load() -> None:
    repo_root = Path(__file__).resolve().parents[2]
    cautious = load_persona(repo_root / "bridge" / "configs" / "persona.cautious.yaml")
    ambitious = load_persona(repo_root / "bridge" / "configs" / "persona.ambitious.yaml")
    assert cautious.risk_appetite == "conservative"
    assert ambitious.risk_appetite == "aggressive"
    # The three shipped personas must yield three distinct identity hashes.
    default_hash = hash_persona(PersonaProfile().to_manifest_payload())
    cautious_hash = hash_persona(cautious.to_manifest_payload())
    ambitious_hash = hash_persona(ambitious.to_manifest_payload())
    assert len({default_hash, cautious_hash, ambitious_hash}) == 3

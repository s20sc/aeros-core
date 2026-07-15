"""Unit tests for UpgradeValidator (phase B).

Pin the policy semantics that gate /api/evolution/upgrade:
  * semver bump kind detection
  * major bump requires force_major_bump or aggressive persona
  * soak window enforcement against persona.min_ecm_soak_days
  * accept_unsoaked_ecm bypass
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

from bridge.app.aeros.evolution_validator import (
    UpgradeValidator,
    _semver_bump_kind,
)

from aeros.runtime.persona import PersonaProfile

# -------- _semver_bump_kind --------


def test_bump_kind_major() -> None:
    assert _semver_bump_kind("1.0.0", "2.0.0") == "major"


def test_bump_kind_minor() -> None:
    assert _semver_bump_kind("1.0.0", "1.1.0") == "minor"


def test_bump_kind_patch() -> None:
    assert _semver_bump_kind("1.0.0", "1.0.1") == "patch"


def test_bump_kind_downgrade() -> None:
    assert _semver_bump_kind("2.0.0", "1.0.0") == "downgrade"


def test_bump_kind_sidegrade() -> None:
    assert _semver_bump_kind("1.0.0", "1.0.0") == "sidegrade"


def test_bump_kind_unknown_for_non_semver() -> None:
    # `packaging.version` is lenient and accepts "v1" / "v2" as valid;
    # truly bogus strings produce "unknown".
    assert _semver_bump_kind("1.0.0", "garbage!!!") == "unknown"
    assert _semver_bump_kind("not_a_version", "1.0.0") == "unknown"


# -------- conservative persona blocks major bumps --------


def test_conservative_persona_blocks_major_without_force() -> None:
    persona = PersonaProfile(
        risk_appetite="conservative",
        accept_unsoaked_ecm=True,  # take soak out of the equation
    )
    v = UpgradeValidator(persona=persona)
    out = v.validate(
        capability="test.cap",
        from_version="1.0.0",
        to_version="2.0.0",
    )
    assert out.accepted is False
    assert any("semver.major_bump" in f for f in out.failures)


def test_conservative_persona_allows_major_with_force() -> None:
    persona = PersonaProfile(
        risk_appetite="conservative",
        accept_unsoaked_ecm=True,
    )
    v = UpgradeValidator(persona=persona)
    out = v.validate(
        capability="test.cap",
        from_version="1.0.0",
        to_version="2.0.0",
        force_major_bump=True,
    )
    assert out.accepted is True


def test_balanced_persona_blocks_major_without_force() -> None:
    persona = PersonaProfile(
        risk_appetite="balanced",
        accept_unsoaked_ecm=True,
    )
    v = UpgradeValidator(persona=persona)
    out = v.validate(
        capability="test.cap",
        from_version="1.0.0",
        to_version="2.0.0",
    )
    assert out.accepted is False


def test_aggressive_persona_allows_major_without_force() -> None:
    persona = PersonaProfile(
        risk_appetite="aggressive",
        accept_unsoaked_ecm=True,
    )
    v = UpgradeValidator(persona=persona)
    out = v.validate(
        capability="test.cap",
        from_version="1.0.0",
        to_version="2.0.0",
    )
    assert out.accepted is True


def test_minor_bump_does_not_require_force() -> None:
    persona = PersonaProfile(
        risk_appetite="conservative",
        accept_unsoaked_ecm=True,
    )
    v = UpgradeValidator(persona=persona)
    out = v.validate(
        capability="test.cap",
        from_version="1.0.0",
        to_version="1.1.0",
    )
    assert out.accepted is True


def test_no_persona_is_permissive() -> None:
    v = UpgradeValidator(persona=None)
    out = v.validate(
        capability="test.cap",
        from_version="1.0.0",
        to_version="2.0.0",
    )
    assert out.accepted is True


# -------- soak window --------


def test_unsoaked_version_blocked_by_default_persona() -> None:
    persona = PersonaProfile(
        risk_appetite="aggressive",  # take major-bump out
        accept_unsoaked_ecm=False,
        min_ecm_soak_days=7,
    )
    v = UpgradeValidator(persona=persona)
    # Mark the version as registered just now.
    v.record_registration("test.cap", "1.1.0", at=datetime.now(UTC))
    out = v.validate(
        capability="test.cap",
        from_version="1.0.0",
        to_version="1.1.0",
    )
    assert out.accepted is False
    assert any("soak_window" in f for f in out.failures)


def test_soaked_version_allowed() -> None:
    persona = PersonaProfile(
        risk_appetite="aggressive",
        accept_unsoaked_ecm=False,
        min_ecm_soak_days=7,
    )
    v = UpgradeValidator(persona=persona)
    # Mark the version as registered 8 days ago.
    eight_days_ago = datetime.now(UTC) - timedelta(days=8)
    v.record_registration("test.cap", "1.1.0", at=eight_days_ago)
    out = v.validate(
        capability="test.cap",
        from_version="1.0.0",
        to_version="1.1.0",
    )
    assert out.accepted is True


def test_accept_unsoaked_ecm_bypasses_soak_check() -> None:
    persona = PersonaProfile(
        risk_appetite="aggressive",
        accept_unsoaked_ecm=True,  # bypass enabled
        min_ecm_soak_days=30,
    )
    v = UpgradeValidator(persona=persona)
    v.record_registration("test.cap", "1.1.0", at=datetime.now(UTC))
    out = v.validate(
        capability="test.cap",
        from_version="1.0.0",
        to_version="1.1.0",
    )
    assert out.accepted is True


def test_unknown_registration_time_does_not_block() -> None:
    """Bridge bootstrap baseline versions don't have a registration record;
    we treat unknown timestamp as "old enough"."""
    persona = PersonaProfile(
        risk_appetite="aggressive",
        accept_unsoaked_ecm=False,
        min_ecm_soak_days=30,
    )
    v = UpgradeValidator(persona=persona)
    # Don't call record_registration — simulating bootstrap baseline.
    out = v.validate(
        capability="test.cap",
        from_version="0.9.0",
        to_version="1.0.0",
    )
    assert out.accepted is True


# -------- multi-failure --------


def test_major_bump_AND_unsoaked_reports_both() -> None:
    persona = PersonaProfile(
        risk_appetite="conservative",
        accept_unsoaked_ecm=False,
        min_ecm_soak_days=7,
    )
    v = UpgradeValidator(persona=persona)
    v.record_registration("test.cap", "2.0.0", at=datetime.now(UTC))
    out = v.validate(
        capability="test.cap",
        from_version="1.0.0",
        to_version="2.0.0",
    )
    assert out.accepted is False
    failure_kinds = {f.split(":", 1)[0] for f in out.failures}
    assert "semver.major_bump" in failure_kinds
    assert "persona.soak_window" in failure_kinds


def test_downgrade_warns_but_does_not_fail() -> None:
    persona = PersonaProfile(
        risk_appetite="conservative",
        accept_unsoaked_ecm=True,
    )
    v = UpgradeValidator(persona=persona)
    out = v.validate(
        capability="test.cap",
        from_version="2.0.0",
        to_version="1.5.0",
    )
    assert out.accepted is True
    assert any("downgrade" in w for w in out.warnings)

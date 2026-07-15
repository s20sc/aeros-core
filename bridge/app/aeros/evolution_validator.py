"""UpgradeValidator — pre-flight checks for /api/evolution/upgrade.

A narrow slice of the evolution machinery: every upgrade goes
through a small set of validators before active_ecm_versions flips. The
validators read the persona profile and the target/current versions, and
return a structured verdict. Failed verdicts deny the upgrade with a
reason that lands in the audit chain.

Out of scope (deferred to later evolution work):
  * SQLite-backed VersionRegistry from src/aeros/evolution/registry.py
  * Behavioural shadow execution (requires running both ECM versions
    side-by-side, which needs version-aware dispatch)
  * Canary deployment (gradual rollout to a subset of intents)
  * Rollback orchestrator monitoring runtime metrics post-upgrade

What lands here:
  * Semver compatibility check — major bumps need explicit ack via
    `force_major_bump=True` or persona.risk_appetite='aggressive'
  * Soak window — newly-registered versions younger than persona's
    min_ecm_soak_days are blocked unless persona.accept_unsoaked_ecm
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING

from packaging.version import InvalidVersion, Version

if TYPE_CHECKING:
    from aeros.runtime.persona import PersonaProfile

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ValidationOutcome:
    """Result of running the upgrade validators against a target version."""

    accepted: bool
    reason: str
    failures: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()


def _parse_or_none(version: str) -> Version | None:
    try:
        return Version(version)
    except InvalidVersion:
        return None


def _semver_bump_kind(from_v: str, to_v: str) -> str:
    """Return 'major', 'minor', 'patch', 'downgrade', 'sidegrade', or 'unknown'."""
    a = _parse_or_none(from_v)
    b = _parse_or_none(to_v)
    if a is None or b is None:
        return "unknown"
    if a == b:
        return "sidegrade"
    if b < a:
        return "downgrade"
    if b.major > a.major:
        return "major"
    if b.minor > a.minor:
        return "minor"
    return "patch"


class UpgradeValidator:
    """Pre-flight checks for an `/api/evolution/upgrade` request.

    Holds a reference to the persona so soak / risk policies are read
    fresh on every call. State-free otherwise.
    """

    def __init__(
        self,
        persona: "PersonaProfile | None" = None,
        version_registered_at: dict[tuple[str, str], datetime] | None = None,
    ) -> None:
        self._persona = persona
        # Maps (capability, version) -> when that version was first registered.
        # Bridge maintains this on every /api/evolution/register call.
        self._registered_at = version_registered_at or {}

    def record_registration(self, capability: str, version: str, at: datetime | None = None) -> None:
        """Bridge calls this on each successful /api/evolution/register so soak
        windows can be measured."""
        ts = at or datetime.now(UTC)
        self._registered_at[(capability, version)] = ts

    def validate(
        self,
        *,
        capability: str,
        from_version: str,
        to_version: str,
        force_major_bump: bool = False,
        force_unsoaked: bool = False,
    ) -> ValidationOutcome:
        """Run the validators. Returns a single accepted/rejected verdict.

        force_major_bump: caller-side acknowledgement that a major version
        change is intentional. Without it, persona.risk_appetite must be
        'aggressive' (or no persona). Conservative + balanced personas
        require explicit ack.

        force_unsoaked: caller-side ack that the soak window is being
        deliberately waived (emergency hotfix, demo path, etc.). Without
        it, the persona's min_ecm_soak_days is enforced.
        """
        failures: list[str] = []
        warnings: list[str] = []

        # --- Semver bump kind ---
        bump = _semver_bump_kind(from_version, to_version)
        if bump == "downgrade":
            warnings.append(
                f"semver: target {to_version} < current {from_version} "
                f"(downgrade — usually only meaningful for explicit rollback)"
            )
        elif bump == "major":
            if not force_major_bump and not self._persona_accepts_major():
                failures.append(
                    f"semver.major_bump: {from_version} → {to_version} is a major "
                    f"version change. Persona risk_appetite="
                    f"'{self._persona_risk()}' requires explicit "
                    f"force_major_bump=true to proceed."
                )
        elif bump == "unknown":
            warnings.append(
                f"semver: could not parse {from_version!r} or {to_version!r} "
                "as semver — falling through to other validators"
            )

        # --- Soak window ---
        if not force_unsoaked:
            soak_failure = self._check_soak_window(capability, to_version)
            if soak_failure:
                failures.append(soak_failure)

        if failures:
            return ValidationOutcome(
                accepted=False,
                reason="upgrade rejected by validator",
                failures=tuple(failures),
                warnings=tuple(warnings),
            )

        return ValidationOutcome(
            accepted=True,
            reason=f"all validators passed for {capability}: {from_version} → {to_version}",
            warnings=tuple(warnings),
        )

    # ----- helpers ----- #

    def _persona_accepts_major(self) -> bool:
        if self._persona is None:
            return True  # no persona = no policy = permissive
        return self._persona.risk_appetite == "aggressive"

    def _persona_risk(self) -> str:
        if self._persona is None:
            return "(none)"
        return self._persona.risk_appetite

    def _check_soak_window(self, capability: str, target_version: str) -> str | None:
        """Returns a failure string if the target version was registered too
        recently for the persona's policy."""
        if self._persona is None:
            return None
        if self._persona.accept_unsoaked_ecm:
            return None
        registered_at = self._registered_at.get((capability, target_version))
        if registered_at is None:
            # We don't know when this version was registered — be permissive.
            # (For bridge bootstrap, baseline 1.0.0 versions don't get a record.)
            return None
        soak_required = timedelta(days=self._persona.min_ecm_soak_days)
        elapsed = datetime.now(UTC) - registered_at
        if elapsed < soak_required:
            remaining = soak_required - elapsed
            days_left = max(0, int(remaining.total_seconds() // 86400))
            return (
                f"persona.soak_window: target version registered "
                f"{int(elapsed.total_seconds() // 60)} min ago; persona "
                f"requires {self._persona.min_ecm_soak_days} days soak "
                f"(~{days_left} days remaining). Toggle "
                f"persona.accept_unsoaked_ecm=true to override."
            )
        return None

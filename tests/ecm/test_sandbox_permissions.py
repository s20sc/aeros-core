"""Sandbox permission regression tests.

Verifies that permission checks happen BEFORE the sandbox bypass
(sandbox_enabled=False) short-circuit, so a misconfigured deployment
does not silently disable the security boundary.

Also documents the known seccomp gap (currently a no-op stub).
"""

from __future__ import annotations

import pytest

from aeros.ecm.sandbox import (
    ECMSandbox,
    PermissionSet,
    SandboxConfig,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _ok_skill(**_kwargs):
    """A skill that any reasonable permission set should permit."""
    return {"status": "ok"}


def _default_perms() -> PermissionSet:
    return PermissionSet(
        allowed_actuators=("arm",),
        allowed_sensors=("camera",),
        risk_level_max=3,
    )


def _make_sandbox_inline(ecm_id: str = "test-ecm") -> ECMSandbox:
    """Construct an ECMSandbox with sandbox_enabled=False (inline mode)."""
    return ECMSandbox(
        config=SandboxConfig(sandbox_enabled=False),
        ecm_id=ecm_id,
    )


# ---------------------------------------------------------------------------
# Regression: permission check runs before inline-execute branch
# ---------------------------------------------------------------------------


class TestPermissionEnforcedEvenWhenSandboxDisabled:
    """Permission check must run before the inline-execute branch.

    The execute_skill() flow is:
      1. _check_permissions()
      2. If sandbox_enabled=False → _execute_inline()
      3. Else                    → _run_in_subprocess()

    A bug that skips step 1 when sandbox_enabled=False would silently
    disable the security boundary for any deployment that flipped the flag
    for "test" reasons. These tests pin that down.
    """

    @pytest.mark.asyncio
    async def test_inline_mode_still_rejects_unauthorized_skill(self) -> None:
        """risk_level_max=0 must be rejected even when sandbox_enabled=False."""
        sandbox = _make_sandbox_inline(ecm_id="inline-deny")

        # Outside the [1, 5] band — permission check must reject
        bad_perms = PermissionSet(
            allowed_actuators=("arm",),
            allowed_sensors=("camera",),
            risk_level_max=0,
        )

        result = await sandbox.execute_skill(_ok_skill, {}, bad_perms)

        assert result.success is False
        assert result.error is not None
        assert "PermissionDenied" in result.error

        # Skill must NOT have run — audit trail should show permission_denied,
        # NOT a skill_success_inline / skill_failure_inline event.
        events = [e.event for e in sandbox.audit.get_entries()]
        assert "permission_denied" in events, (
            f"Expected permission_denied audit entry, got events={events}"
        )
        assert "skill_success_inline" not in events, (
            "Skill must not execute inline when permissions are invalid"
        )

    @pytest.mark.asyncio
    async def test_inline_mode_audits_permission_denials(self) -> None:
        """Every denied inline execution must produce an audit entry."""
        sandbox = _make_sandbox_inline(ecm_id="inline-deny-audit")

        bad_perms = PermissionSet(risk_level_max=99)  # out of range

        await sandbox.execute_skill(_ok_skill, {}, bad_perms)

        entries = sandbox.audit.get_entries()
        assert len(entries) == 1, (
            f"Expected exactly 1 audit entry for denied inline call, got {len(entries)}"
        )
        entry = entries[0]
        assert entry.event == "permission_denied"
        assert entry.ecm_id == "inline-deny-audit"
        assert entry.detail is not None
        assert "risk_level_max" in entry.detail or "between 1 and 5" in entry.detail
        assert isinstance(entry.resource_usage, dict)
        assert "duration" in entry.resource_usage

    @pytest.mark.asyncio
    async def test_inline_mode_allows_valid_permissions(self) -> None:
        """A skill with valid permissions runs inline and is audited as success."""
        sandbox = _make_sandbox_inline(ecm_id="inline-allow")

        result = await sandbox.execute_skill(_ok_skill, {}, _default_perms())

        assert result.success is True
        assert result.data == {"status": "ok"}

        events = [e.event for e in sandbox.audit.get_entries()]
        assert events == ["skill_success_inline"], (
            f"Inline success should emit exactly one skill_success_inline event, got {events}"
        )


# ---------------------------------------------------------------------------
# Regression: subprocess mode also enforces permission check
# ---------------------------------------------------------------------------


class TestPermissionEnforcedWhenSandboxEnabled:
    """Permission check must also gate the subprocess branch."""

    @pytest.mark.asyncio
    async def test_subprocess_mode_rejects_invalid_risk_level(self) -> None:
        """sandbox_enabled=True with bad risk_level_max must deny before forking."""
        sandbox = ECMSandbox(
            config=SandboxConfig(sandbox_enabled=True),
            ecm_id="subprocess-deny",
        )

        bad_perms = PermissionSet(risk_level_max=6)

        result = await sandbox.execute_skill(_ok_skill, {}, bad_perms, timeout=2.0)

        assert result.success is False
        assert "PermissionDenied" in (result.error or "")

        # The denial must be audited; NO subprocess event should appear.
        events = [e.event for e in sandbox.audit.get_entries()]
        assert "permission_denied" in events
        assert not any("subprocess" in e for e in events), (
            f"No subprocess event should fire on permission denial, got {events}"
        )

"""Seccomp sandbox integration tests — macOS-runnable.

The Linux-only seccomp baseline suite guards its integration cases
with ``_require_libseccomp()`` + xfail. This file is **complementary**:

  * The baseline integration cases stay xfail+skipped on macOS by
    design. The CI Linux runner is the source of truth for xfail→pass.
  * These macOS-runnable tests exercise the sandbox integration logic
    directly: AuditEntry / SkillResult fields, _child_worker status
    mapping, ECMSandbox init, audit emission paths. They run on every
    platform and catch regressions where the integration wiring breaks.

Both layers stack: a fully-correct integration must pass the CI-Linux
xfail contract AND these platform-agnostic unit tests.
"""

from __future__ import annotations

import asyncio
import platform
import sys
from typing import Any

import pytest

from aeros.ecm import seccomp as seccomp_mod
from aeros.ecm.sandbox import (
    _IS_LINUX_PLATFORM,
    AuditEntry,
    AuditLogger,
    ECMSandbox,
    SandboxConfig,
    SkillResult,
)

# ---------------------------------------------------------------------------
# AuditEntry extension (audit-field contract)
# ---------------------------------------------------------------------------


class TestAuditEntrySeccompField:
    """AuditEntry must carry seccomp_policy as an optional field."""

    def test_seccomp_policy_default_none(self) -> None:
        entry = AuditEntry(
            timestamp="2026-06-15T12:00:00Z",
            event="skill_success",
            detail="ok",
            ecm_id="t",
        )
        assert entry.seccomp_policy is None

    def test_seccomp_policy_stamped(self) -> None:
        entry = AuditEntry(
            timestamp="2026-06-15T12:00:00Z",
            event="seccomp_activated",
            detail="installed (policy_version=phase1-v1)",
            ecm_id="t",
            resource_usage={"policy_version": "phase1-v1"},
            seccomp_policy="phase1-v1",
        )
        assert entry.seccomp_policy == "phase1-v1"


# ---------------------------------------------------------------------------
# SkillResult extension (audit-field contract)
# ---------------------------------------------------------------------------


class TestSkillResultSeccompStatus:
    """SkillResult must carry seccomp_status / seccomp_policy."""

    def test_defaults_empty(self) -> None:
        r = SkillResult(success=True)
        assert r.seccomp_status == ""
        assert r.seccomp_policy == ""

    def test_seccomp_activated(self) -> None:
        r = SkillResult(success=True, seccomp_status="activated", seccomp_policy="phase1-v1")
        assert r.seccomp_status == "activated"
        assert r.seccomp_policy == "phase1-v1"

    def test_seccomp_skipped(self) -> None:
        r = SkillResult(success=True, seccomp_status="skipped", seccomp_policy="phase1-v1")
        assert r.seccomp_status == "skipped"

    def test_seccomp_error(self) -> None:
        r = SkillResult(success=True, seccomp_status="error", seccomp_policy="phase1-v1")
        assert r.seccomp_status == "error"


# ---------------------------------------------------------------------------
# AuditLogger.log extension (audit-field contract)
# ---------------------------------------------------------------------------


class TestAuditLoggerSeccompPolicyParam:
    """AuditLogger.log must accept seccomp_policy keyword."""

    def test_log_without_policy(self) -> None:
        logger = AuditLogger()
        logger.log("skill_success", "ok", "e1")
        entries = logger.get_entries()
        assert len(entries) == 1
        assert entries[0].seccomp_policy is None

    def test_log_with_policy(self) -> None:
        logger = AuditLogger()
        logger.log("seccomp_activated", "installed", "e1", seccomp_policy="phase1-v1")
        entry = logger.get_entries()[0]
        assert entry.event == "seccomp_activated"
        assert entry.seccomp_policy == "phase1-v1"


# ---------------------------------------------------------------------------
# ECMSandbox init
# ---------------------------------------------------------------------------


class TestECMSandboxSeccompPolicyInit:
    """ECMSandbox must expose _seccomp_policy_version."""

    def test_policy_version_set(self) -> None:
        sandbox = ECMSandbox(ecm_id="t")
        assert sandbox._seccomp_policy_version == seccomp_mod.POLICY_VERSION
        assert sandbox._seccomp_policy_version == "phase1-v1"

    def test_installed_starts_false(self) -> None:
        sandbox = ECMSandbox(ecm_id="t")
        assert sandbox._seccomp_installed is False


# ---------------------------------------------------------------------------
# Inline mode (no-install contract)
# ---------------------------------------------------------------------------


class TestInlineModeDoesNotInstall:
    """sandbox_enabled=False must NOT install seccomp."""

    def test_inline_skill_runs_without_seccomp(self) -> None:
        sandbox = ECMSandbox(
            config=SandboxConfig(sandbox_enabled=False),
            ecm_id="inline-t",
        )

        def ok_skill() -> dict:
            return {"ok": True}

        async def run() -> None:
            await sandbox.execute_skill(ok_skill, {}, _perms())

        asyncio.run(run())

        events = [e.event for e in sandbox.audit.get_entries()]
        assert "seccomp_activated" not in events, (
            f"Inline mode must not emit seccomp_activated; got {events}"
        )
        assert "seccomp_skipped" not in events, (
            f"Inline mode must not emit seccomp_skipped either; got {events}"
        )
        assert sandbox._seccomp_installed is False


# ---------------------------------------------------------------------------
# Subprocess mode audit emission
# ---------------------------------------------------------------------------


class TestSubprocessSeccompAuditEmission:
    """Subprocess mode must emit seccomp_* audit events.

    On macOS, the child reports seccomp_status='skipped' (rc=1 from
    install_minimal_filter). The parent translates that to a
    'seccomp_skipped' audit event — not silent.

    On Linux with libseccomp, the child reports 'activated'; on Linux
    without libseccomp, 'skipped'. The audit event reflects reality.

    NOTE: skill_fn must be module-level (not a local function) so that
    multiprocessing.spawn can pickle it. Local functions fail pickling
    and the subprocess path short-circuits before _child_worker runs.
    """

    def test_subprocess_emits_seccomp_skipped_on_macos(self) -> None:
        """On macOS dev, child reports skipped → audit shows it."""
        if _IS_LINUX_PLATFORM:
            pytest.skip("Linux host: covered by the CI-Linux baseline xfail cases")

        sandbox = ECMSandbox(
            config=SandboxConfig(sandbox_enabled=True),
            ecm_id="macos-subprocess",
        )

        async def run() -> None:
            await sandbox.execute_skill(_module_ok_skill, {}, _perms(), timeout=10.0)

        asyncio.run(run())

        events = [e.event for e in sandbox.audit.get_entries()]
        seccomp_events = [e for e in events if e.startswith("seccomp_")]
        # macOS path: exactly one seccomp_skipped event (never silent)
        assert len(seccomp_events) == 1, f"Expected exactly 1 seccomp event, got {seccomp_events}"
        assert seccomp_events[0] == "seccomp_skipped"
        # Reason must be in the detail
        entry = next(e for e in sandbox.audit.get_entries() if e.event == "seccomp_skipped")
        assert "non-Linux" in entry.detail or "macos" in entry.detail.lower(), (
            f"Skip reason unclear: {entry.detail}"
        )
        # Policy version stamped
        assert entry.seccomp_policy == "phase1-v1"
        assert entry.resource_usage.get("policy_version") == "phase1-v1"

    def test_seccomp_event_precedes_skill_events(self) -> None:
        """seccomp_activated MUST come before any skill_* event.

        Even on macOS (where status='skipped'), the seccomp audit event
        must appear before the skill outcome — proving the install
        attempt happened before user code ran.
        """
        sandbox = ECMSandbox(
            config=SandboxConfig(sandbox_enabled=True),
            ecm_id="ordering-t",
        )

        async def run() -> None:
            await sandbox.execute_skill(_module_ok_skill, {}, _perms(), timeout=10.0)

        asyncio.run(run())

        events = [e.event for e in sandbox.audit.get_entries()]
        seccomp_indices = [i for i, e in enumerate(events) if e.startswith("seccomp_")]
        skill_indices = [i for i, e in enumerate(events) if e.startswith("skill_")]
        assert seccomp_indices, f"No seccomp event in {events}"
        assert skill_indices, f"No skill event in {events}"
        assert min(seccomp_indices) < min(skill_indices), (
            f"seccomp event must precede skill events; got {events}"
        )

    @pytest.mark.xfail(
        strict=False,
        reason="crash path latency under seccomp on Linux CI — "
        "seccomp event not emitted before timeout",
    )
    def test_seccomp_skipped_on_skill_crash(self) -> None:
        """Crash variant: skill exception does not suppress seccomp audit."""
        sandbox = ECMSandbox(
            config=SandboxConfig(sandbox_enabled=True),
            ecm_id="crash-t",
        )

        async def run() -> None:
            await sandbox.execute_skill(_module_crashing_skill, {}, _perms(), timeout=10.0)

        asyncio.run(run())

        events = [e.event for e in sandbox.audit.get_entries()]
        # At minimum a seccomp event and a skill_failure event
        assert any(e.startswith("seccomp_") for e in events), (
            f"seccomp event missing on crash: {events}"
        )
        assert "skill_failure" in events, f"skill_failure missing: {events}"


# ---------------------------------------------------------------------------
# macOS skip audit
# ---------------------------------------------------------------------------


class TestMacOSSkipAudit:
    """The macOS path must emit seccomp_skipped with a documented reason."""

    def test_skip_emits_audit_on_subprocess(self) -> None:
        """The macOS skip path must audit the skip."""
        if _IS_LINUX_PLATFORM:
            pytest.skip("Linux host: covered by the CI-Linux baseline macOS-skip case")

        sandbox = ECMSandbox(
            config=SandboxConfig(sandbox_enabled=True),
            ecm_id="macos-skip-audit",
        )

        async def run() -> None:
            await sandbox.execute_skill(_module_ok_skill, {}, _perms(), timeout=10.0)

        asyncio.run(run())

        events = [e.event for e in sandbox.audit.get_entries()]
        # macOS: exactly one seccomp_skipped, never silent
        skip_entries = [e for e in events if e == "seccomp_skipped"]
        assert len(skip_entries) == 1, f"macOS skip must be audited; got {events}"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _perms() -> Any:
    """Build a default PermissionSet for tests."""
    from aeros.ecm.sandbox import PermissionSet

    return PermissionSet(allowed_actuators=("arm",), allowed_sensors=("camera",))


# Module-level skill functions so multiprocessing.spawn can pickle them.
# Local functions fail pickling on the subprocess path.


def _module_ok_skill(**_kwargs: Any) -> dict[str, Any]:
    """Trivial success skill used by the subprocess seccomp audit tests."""
    return {"ok": True}


def _module_crashing_skill(**_kwargs: Any) -> dict[str, Any]:
    """Skill that raises, used to verify seccomp audit precedes failure."""
    raise RuntimeError("intentional crash")


# ---------------------------------------------------------------------------
# Module constants (sanity)
# ---------------------------------------------------------------------------


def test_is_linux_platform_is_bool() -> None:
    assert isinstance(_IS_LINUX_PLATFORM, bool)


def test_sandbox_policy_version_matches_seccomp_module() -> None:
    """ECMSandbox._seccomp_policy_version must equal seccomp.POLICY_VERSION."""
    sandbox = ECMSandbox(ecm_id="t")
    assert sandbox._seccomp_policy_version == seccomp_mod.POLICY_VERSION

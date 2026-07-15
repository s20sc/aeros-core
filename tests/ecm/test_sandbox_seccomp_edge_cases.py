"""Seccomp sandbox follow-up tests — edge-case audit paths.

Covers the child signal-kill / queue.Empty paths, which previously had
no seccomp audit coverage.

Three early-return paths in _run_in_subprocess skip _record_seccomp_audit:

1. **queue.Empty / timeout** — child killed before putting a result.
2. **Non-zero exit code + result is None** — child crashed without queue put.
3. **Picklable error** — spawn failed, child never started.

All three are CORRECT by design: the parent has no way to know whether
seccomp was installed in a child that never reported back.  Emitting a
fake ``seccomp_skipped`` would be misleading; silence is the honest
audit trail.  These tests pin that behaviour so a future refactor
doesn't accidentally add a bogus event.
"""

from __future__ import annotations

import asyncio
import sys
from typing import Any

import pytest

from aeros.ecm.sandbox import ECMSandbox, SandboxConfig, SkillResult

# ---------------------------------------------------------------------------
# Module-level skill functions (must be top-level for multiprocessing.spawn)
# ---------------------------------------------------------------------------


def _slow_skill_sleep(**_kwargs: Any) -> dict[str, Any]:
    """Sleep longer than the test timeout to trigger queue.Empty."""
    import time

    time.sleep(10)
    return {"ok": True}


def _ok_skill(**_kwargs: Any) -> dict[str, Any]:
    return {"ok": True}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _perms() -> Any:
    from aeros.ecm.sandbox import PermissionSet

    return PermissionSet(allowed_actuators=("arm",), allowed_sensors=("camera",))


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class TestTimeoutPathNoSeccompAudit:
    """queue.Empty path: child killed on timeout → no seccomp audit emitted.

    The parent cannot know whether the child installed seccomp before
    being killed — silence is the correct, honest audit trail.
    """

    def test_timeout_emits_no_seccomp_event(self) -> None:
        sandbox = ECMSandbox(
            config=SandboxConfig(sandbox_enabled=True),
            ecm_id="timeout-t",
        )

        async def run() -> None:
            await sandbox.execute_skill(_slow_skill_sleep, {}, _perms(), timeout=1.0)

        asyncio.run(run())

        events = [e.event for e in sandbox.audit.get_entries()]
        seccomp_events = [e for e in events if e.startswith("seccomp_")]
        assert seccomp_events == [], (
            f"Timeout path must not emit seccomp audit (child status unknown); got {seccomp_events}"
        )
        # The skill_failure event should still be present (timeout = failure)
        assert "skill_failure" in events, f"skill_failure missing on timeout: {events}"


class TestPicklableErrorPathNoSeccompAudit:
    """Spawn-fail path: skill_fn not picklable → no seccomp audit emitted.

    The child never started — there is nothing to audit.
    """

    def test_picklable_error_emits_no_seccomp_event(self) -> None:
        sandbox = ECMSandbox(
            config=SandboxConfig(sandbox_enabled=True),
            ecm_id="pickle-t",
        )

        # Local function — cannot be pickled by multiprocessing.spawn
        def local_skill() -> dict:
            return {"ok": True}

        async def run() -> None:
            await sandbox.execute_skill(local_skill, {}, _perms(), timeout=5.0)

        asyncio.run(run())

        events = [e.event for e in sandbox.audit.get_entries()]
        seccomp_events = [e for e in events if e.startswith("seccomp_")]
        assert seccomp_events == [], (
            f"Picklable error path must not emit seccomp audit; got {seccomp_events}"
        )


class TestNormalPathStillEmitsAudit:
    """Sanity: normal subprocess completion still emits seccomp audit.

    This confirms the new edge-case tests above don't accidentally
    suppress the normal audit path.
    """

    def test_normal_subprocess_emits_seccomp_audit(self) -> None:
        from aeros.ecm.sandbox import _IS_LINUX_PLATFORM

        if _IS_LINUX_PLATFORM:
            pytest.skip("Linux host: covered by the Linux-only xfail integration cases")

        sandbox = ECMSandbox(
            config=SandboxConfig(sandbox_enabled=True),
            ecm_id="normal-t",
        )

        async def run() -> None:
            await sandbox.execute_skill(_ok_skill, {}, _perms(), timeout=10.0)

        asyncio.run(run())

        events = [e.event for e in sandbox.audit.get_entries()]
        seccomp_events = [e for e in events if e.startswith("seccomp_")]
        assert len(seccomp_events) == 1, (
            f"Normal path must emit exactly 1 seccomp event; got {seccomp_events}"
        )

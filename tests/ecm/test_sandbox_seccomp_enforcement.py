"""Seccomp enforcement guarantees: fail-closed + production-mode pinning.

These tests are NOT
xfail / skip on any platform — they assert behaviour that must hold
regardless of whether libseccomp is installed on the host:

  * If the seccomp filter fails to install on a host where libseccomp IS
    available (rc >= 3), the sandbox must REFUSE to run the skill rather
    than silently executing untrusted code unsandboxed (fail-closed).
  * The production policy must be deny-by-default and must NOT be running
    in the debug TRAP mode that turns a kill into a catchable signal.
"""

from __future__ import annotations

import multiprocessing

import aeros.ecm.seccomp as seccomp
from aeros.ecm import sandbox as sandbox_mod
from aeros.ecm.sandbox import ResourceLimits


def _patch_install(monkeypatch, rc: int) -> None:
    """Stub seccomp install -> ``rc`` and neutralise rlimit application.

    These tests call ``_child_worker`` directly in the pytest process to
    exercise the fail-closed branch. ``_apply_resource_limits_in_child``
    would otherwise apply RLIMIT_AS / RLIMIT_CPU to the *test runner*
    itself (and SIGKILL it once cumulative CPU crosses the limit), so we
    stub it out — the resource-limit logic is covered by its own tests.
    """
    monkeypatch.setattr(seccomp, "install_minimal_filter", lambda apply=False: rc)
    monkeypatch.setattr(sandbox_mod, "_apply_resource_limits_in_child", lambda _limits: None)


def test_fail_closed_when_filter_install_errors(monkeypatch) -> None:
    """rc >= 3 (libseccomp present, install failed) => skill must NOT run.

    Exercises the real ``_child_worker`` fail-closed branch directly (no
    spawn), with ``install_minimal_filter`` stubbed to report an install
    error. The worker must enqueue a failed SkillResult and never invoke
    the skill function.
    """
    _patch_install(monkeypatch, 3)

    ran = {"skill": False}

    def _skill(**_kwargs) -> dict:
        ran["skill"] = True
        return {"ok": True}

    result_queue: multiprocessing.Queue = multiprocessing.get_context("spawn").Queue()
    sandbox_mod._child_worker(_skill, {}, ResourceLimits(), result_queue)

    result = result_queue.get(timeout=5)
    assert result.success is False, "fail-closed must return a failed SkillResult"
    assert ran["skill"] is False, "skill_fn MUST NOT run when seccomp install fails"
    assert result.seccomp_status == "error"
    msg = (result.error or "").lower()
    assert "seccomp" in msg and "fail-closed" in msg, (
        f"error must explain the fail-closed reason, got: {result.error!r}"
    )


def test_install_error_higher_rc_also_fails_closed(monkeypatch) -> None:
    """Any rc >= 3 (e.g. seccomp_load failure -> rc=100+) fails closed."""
    _patch_install(monkeypatch, 101)

    ran = {"skill": False}

    def _skill(**_kwargs) -> dict:
        ran["skill"] = True
        return {"ok": True}

    result_queue: multiprocessing.Queue = multiprocessing.get_context("spawn").Queue()
    sandbox_mod._child_worker(_skill, {}, ResourceLimits(), result_queue)

    result = result_queue.get(timeout=5)
    assert result.success is False
    assert ran["skill"] is False


def test_production_policy_is_deny_by_default_not_debug_trap() -> None:
    """Pin the production seccomp policy: deny-by-default, no TRAP mode.

    ``DEBUG_TRAP=True`` swaps SCMP_ACT_KILL for SCMP_ACT_TRAP, which turns
    a blocked syscall from a fatal kill into a catchable SIGSYS — silently
    defanging enforcement. This guards against that flag being flipped on
    in a shipped build.
    """
    assert seccomp.DEBUG_TRAP is False, (
        "DEBUG_TRAP must be False in production — TRAP mode makes blocked "
        "syscalls catchable instead of fatal, silently disabling enforcement"
    )
    assert seccomp.DEFAULT_ACTION == "kill", (
        f"Default seccomp action must be 'kill' (deny-by-default), got {seccomp.DEFAULT_ACTION!r}"
    )

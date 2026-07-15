"""Pure-Python unit tests for src.aeros.ecm.seccomp — macOS-runnable.

The Linux-only seccomp baseline suite guards its unit cases with
``_require_libseccomp()``, which skips on macOS. This file is
**complementary**, not replacing:

  * The baseline unit cases remain xfail+skipped on macOS; the contract
    is the CI-Linux-runner gate, and the merge workflow is "remove
    the xfail once CI shows it actually passes."
  * These macOS-runnable tests cover **everything the seccomp module
    can answer without libseccomp** — constants, the policy summary,
    and the install return-code contract. They're the "module reads
    correctly" sanity layer that runs in any environment.

The two test layers stack: a fully-correct seccomp module must pass
both the CI-Linux xfail contract AND these platform-agnostic
purity tests.
"""

from __future__ import annotations

import importlib
import sys

import pytest

# ---------------------------------------------------------------------------
# Module constants
# ---------------------------------------------------------------------------


class TestSeccompConstants:
    def test_default_action_is_kill_string(self) -> None:
        from aeros.ecm.seccomp import DEFAULT_ACTION

        assert isinstance(DEFAULT_ACTION, str)
        assert DEFAULT_ACTION == "kill"

    def test_policy_version_is_nonempty(self) -> None:
        from aeros.ecm.seccomp import POLICY_VERSION

        assert isinstance(POLICY_VERSION, str)
        assert len(POLICY_VERSION) > 0

    def test_default_allow_is_nonempty_list(self) -> None:
        from aeros.ecm.seccomp import DEFAULT_ALLOW

        assert isinstance(DEFAULT_ALLOW, list)
        assert len(DEFAULT_ALLOW) >= 20, "Allowlist too small — likely missing required syscalls"

    def test_default_allow_no_duplicates(self) -> None:
        from aeros.ecm.seccomp import DEFAULT_ALLOW

        assert len(DEFAULT_ALLOW) == len(set(DEFAULT_ALLOW)), (
            f"Duplicate syscalls in allowlist: "
            f"{[x for x in DEFAULT_ALLOW if DEFAULT_ALLOW.count(x) > 1]}"
        )

    def test_default_allow_are_strings(self) -> None:
        from aeros.ecm.seccomp import DEFAULT_ALLOW

        for name in DEFAULT_ALLOW:
            assert isinstance(name, str), f"non-string entry: {name!r}"
            assert name == name.strip(), f"whitespace in entry: {name!r}"


# ---------------------------------------------------------------------------
# Allowlist minimum-set contract
# ---------------------------------------------------------------------------


class TestAllowlistCompleteness:
    """Allowlist minimum set: syscalls the Python runtime requires.

    Mirrors the required-syscall set pinned by the CI-Linux baseline
    suite.
    """

    REQUIRED_SYSCALLS = frozenset(
        {
            # Process lifecycle
            "exit",
            "exit_group",
            "getpid",
            "gettid",
            "getppid",
            "setsid",
            # Memory
            "brk",
            "mmap",
            "mprotect",
            "munmap",
            "madvise",
            "mremap",
            # File descriptors (Python import-time open path)
            "close",
            "dup",
            "dup2",
            "read",
            "write",
            "lseek",
            "fstat",
            "fstat64",
            "fstatfs",
            # Signals (timeout / kill delivery)
            "rt_sigaction",
            "rt_sigprocmask",
            "rt_sigreturn",
            "rt_sigtimedwait",
            "sigaltstack",
            "kill",
            "tkill",
            "tgkill",
            # Scheduling / timing
            "futex",
            "futex_time64",
            "sched_yield",
            "nanosleep",
            "clock_nanosleep",
            "clock_gettime",
            "clock_getres",
            "gettimeofday",
            # Process info
            "getuid",
            "geteuid",
            "getgid",
            "getegid",
            "getrlimit",
            "prlimit64",
            "uname",
            # Multiprocessing IPC (pipe2 / eventfd2 / epoll_*)
            "set_robust_list",
            "arch_prctl",
            "pipe2",
            "eventfd2",
            "epoll_create1",
            "epoll_ctl",
            "epoll_pwait",
            "epoll_wait",
        }
    )

    def test_all_required_present(self) -> None:
        from aeros.ecm.seccomp import DEFAULT_ALLOW

        allowset = set(DEFAULT_ALLOW)
        missing = self.REQUIRED_SYSCALLS - allowset
        assert not missing, f"Allowlist missing required syscalls: {sorted(missing)}"

    def test_specific_required_present(self) -> None:
        """Spot-check the exact required set from the CI-Linux baseline contract."""
        from aeros.ecm.seccomp import DEFAULT_ALLOW

        required = {
            "read",
            "write",
            "exit",
            "exit_group",
            "brk",
            "mmap",
            "mprotect",
            "munmap",
            "futex",
            "clock_gettime",
            "close",
            "dup",
            "dup2",
            "rt_sigaction",
            "rt_sigprocmask",
            "pipe2",
            "eventfd2",
            "epoll_wait",
            "epoll_pwait",
        }
        allowset = set(DEFAULT_ALLOW)
        missing = required - allowset
        assert not missing, f"Required syscall set has gaps: {sorted(missing)}"


# ---------------------------------------------------------------------------
# Denylist contract (forbidden syscalls NOT in allowlist)
# ---------------------------------------------------------------------------


class TestDenylistExclusion:
    """Dangerous syscalls MUST NOT be in the allowlist.

    Mirrors the forbidden-syscall set pinned by the CI-Linux baseline
    suite.
    """

    FORBIDDEN_SYSCALLS = frozenset(
        {
            # Network
            "socket",
            "connect",
            "bind",
            "listen",
            "accept",
            "accept4",
            "sendto",
            "recvfrom",
            # Process replacement
            "execve",
            "execveat",
            # Process introspection / manipulation
            "ptrace",
            "process_vm_readv",
            "process_vm_writev",
            # Namespace manipulation
            "unshare",
            "setns",
            # Mount / chroot
            "mount",
            "umount2",
            "chroot",
            "pivot_root",
            # Reboot / kernel
            "reboot",
            "kexec_load",
            "kexec_file_load",
            "init_module",
            "finit_module",
            "delete_module",
            # Privilege changes
            "setuid",
            "setgid",
            "setreuid",
            "setregid",
            "setresuid",
            "setresgid",
        }
    )

    def test_forbidden_not_in_allowlist(self) -> None:
        from aeros.ecm.seccomp import DEFAULT_ALLOW

        allowset = set(DEFAULT_ALLOW)
        leaked = self.FORBIDDEN_SYSCALLS & allowset
        assert not leaked, f"Dangerous syscalls leaked into allowlist: {sorted(leaked)}"

    def test_specific_forbidden_syscalls_blocked(self) -> None:
        """Spot-check the exact forbidden set from the CI-Linux baseline contract."""
        from aeros.ecm.seccomp import DEFAULT_ALLOW

        forbidden = {
            "socket",
            "connect",
            "bind",
            "listen",
            "accept",
            "accept4",
            "sendto",
            "recvfrom",
            "execve",
            "execveat",
            "ptrace",
            "process_vm_readv",
            "process_vm_writev",
            "mount",
            "umount2",
            "chroot",
            "pivot_root",
            "setuid",
            "setgid",
            "setreuid",
            "setregid",
            "setresuid",
            "setresgid",
            "reboot",
            "kexec_load",
            "kexec_file_load",
            "init_module",
            "finit_module",
            "delete_module",
        }
        allowset = set(DEFAULT_ALLOW)
        leaked = forbidden & allowset
        assert not leaked, f"Forbidden syscall set leaked into allowlist: {sorted(leaked)}"


# ---------------------------------------------------------------------------
# summarize_policy shape contract
# ---------------------------------------------------------------------------


class TestSummarizePolicy:
    """The introspection API exposes policy_version,
    default_action, allow_count + values are reasonable."""

    def test_returns_dict(self) -> None:
        from aeros.ecm.seccomp import summarize_policy

        summary = summarize_policy()
        assert isinstance(summary, dict)

    def test_required_keys_present(self) -> None:
        from aeros.ecm.seccomp import summarize_policy

        summary = summarize_policy()
        for key in ("policy_version", "default_action", "allow_count"):
            assert key in summary, f"Missing key in summary: {key}"

    def test_default_action_value(self) -> None:
        from aeros.ecm.seccomp import summarize_policy

        summary = summarize_policy()
        assert summary["default_action"] == "kill"

    def test_allow_count_matches_allowlist(self) -> None:
        from aeros.ecm.seccomp import DEFAULT_ALLOW, summarize_policy

        summary = summarize_policy()
        assert summary["allow_count"] == len(DEFAULT_ALLOW)

    def test_allow_count_at_least_20(self) -> None:
        from aeros.ecm.seccomp import summarize_policy

        summary = summarize_policy()
        assert summary["allow_count"] >= 20, (
            f"Allowlist suspiciously small: {summary['allow_count']} entries"
        )

    def test_policy_version_is_string(self) -> None:
        from aeros.ecm.seccomp import summarize_policy

        summary = summarize_policy()
        assert isinstance(summary["policy_version"], str)
        assert len(summary["policy_version"]) > 0

    def test_host_linux_is_bool(self) -> None:
        from aeros.ecm.seccomp import summarize_policy

        summary = summarize_policy()
        assert isinstance(summary["host_linux"], bool)
        # Sanity: on a Linux CI runner this should be True; on macOS
        # dev it's False.
        import platform

        if platform.system().lower() == "linux":
            assert summary["host_linux"] is True
        else:
            assert summary["host_linux"] is False


# ---------------------------------------------------------------------------
# install_minimal_filter return-code contract
# ---------------------------------------------------------------------------


class TestInstallReturnCodes:
    """install_minimal_filter returns a documented integer code:

    0  — installed (Linux + libseccomp available)
    1  — non-Linux host (seccomp is Linux-only)
    2  — Linux host, libseccomp.so.2 not installed
    3+ — installation errors (caller should log + fail closed)
    """

    def test_returns_int(self) -> None:
        from aeros.ecm.seccomp import install_minimal_filter

        result = install_minimal_filter()
        assert isinstance(result, int)

    def test_non_linux_returns_one(self) -> None:
        """macOS / Windows dev path: install returns 1, NOT silent success.

        Inline mode must not install seccomp — but if
        anyone calls install_minimal_filter directly on macOS, the
        return code MUST be 1 (not 0, not a crash).
        """
        from aeros.ecm.seccomp import (
            install_minimal_filter,
            sys_platform_is_linux,
        )

        if sys_platform_is_linux():
            pytest.skip("Linux host: covered by the CI-Linux baseline xfail cases")
        result = install_minimal_filter(apply=True)
        assert result == 1, f"Non-Linux install must return 1 (seccomp is Linux-only), got {result}"

    def test_install_idempotent(self) -> None:
        """Calling install twice in a row must be safe on any platform.

        On Linux-with-libseccomp, the second call would attempt to
        load another filter (which is permitted by the kernel — the
        most-restrictive union is what's applied). On macOS, both
        return 1 cleanly.
        """
        from aeros.ecm.seccomp import install_minimal_filter

        first = install_minimal_filter()
        second = install_minimal_filter()
        # Both should return the same code (idempotent semantics on
        # macOS; on Linux it's a no-op second load which is fine).
        assert first == second, (
            f"install_minimal_filter not idempotent: first={first}, second={second}"
        )


# ---------------------------------------------------------------------------
# is_libseccomp_available
# ---------------------------------------------------------------------------


class TestLibseccompAvailable:
    def test_returns_bool(self) -> None:
        from aeros.ecm.seccomp import is_libseccomp_available

        assert isinstance(is_libseccomp_available(), bool)

    def test_false_on_macos(self) -> None:
        """On macOS dev machines the library is never loadable."""
        from aeros.ecm.seccomp import is_libseccomp_available, sys_platform_is_linux

        if sys_platform_is_linux():
            pytest.skip("Linux host: CI-Linux xfail contract covers this")
        assert is_libseccomp_available() is False


# ---------------------------------------------------------------------------
# Module import contract
# ---------------------------------------------------------------------------


class TestModuleImport:
    """The module must import cleanly on any platform (no top-level
    libseccomp dependency that would crash on macOS)."""

    def test_import_no_error(self) -> None:
        # The test file already does this at module load; the
        # explicit reimport protects against a future refactor that
        # accidentally moves libseccomp to top-level.
        if "aeros.ecm.seccomp" in sys.modules:
            importlib.reload(sys.modules["aeros.ecm.seccomp"])
        else:
            import aeros.ecm.seccomp  # noqa: F401

    def test_module_has_docstring(self) -> None:
        import aeros.ecm.seccomp

        assert aeros.ecm.seccomp.__doc__ is not None
        assert len(aeros.ecm.seccomp.__doc__.strip()) > 0

    def test_module_has_dunder_all(self) -> None:
        import aeros.ecm.seccomp

        assert hasattr(aeros.ecm.seccomp, "__all__")
        for name in (
            "DEFAULT_ACTION",
            "DEFAULT_ALLOW",
            "POLICY_VERSION",
            "install_minimal_filter",
            "summarize_policy",
            "is_libseccomp_available",
        ):
            assert name in aeros.ecm.seccomp.__all__, f"{name!r} not in __all__"

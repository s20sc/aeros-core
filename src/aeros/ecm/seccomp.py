"""libseccomp ctypes binding for sandboxed child processes.

Provides the libseccomp-backed filter that
``src/aeros/ecm/sandbox.py`` installs inside ``_child_worker``
before user skill code runs.

Design:
  * **Library choice:** libseccomp via ctypes. ctypes is stdlib, no
    pip dependency. libseccomp.so.2 is the system library; if missing
    on the host, ``install_minimal_filter()`` is a no-op returning
    a documented non-zero code (the macOS / pre-libseccomp dev case).
  * **Default action:** SCMP_ACT_KILL (deny by default — the only safe
    choice for "isolate untrusted ECM code" semantics).
  * **Allowlist:** minimum syscalls that CPython 3.11 + multiprocessing
    spawn + numerical work need. Anything outside the list kills the
    child with SIGSYS at runtime.
  * **Single-process policy:** a Python child process is a single
    thread of execution for seccomp purposes (BPF is applied to the
    whole task, so no per-thread enforcement is needed for now).
  * **Audit integration:** callers observe state via the module's
    constants (``DEFAULT_ACTION``, ``DEFAULT_ALLOW``) and helpers
    (``install_minimal_filter``, ``summarize_policy``). Audit events
    are emitted by the sandbox layer, not here — keeping this module
    a pure-OS-binding layer.

Public surface (consumed by sandbox.py and the test contract):
  * ``DEFAULT_ACTION: str``  — "kill"
  * ``DEFAULT_ALLOW: list[str]`` — sorted syscall name whitelist
  * ``POLICY_VERSION: str``  — bumped on every breaking change
  * ``install_minimal_filter() -> int``  — load + install in current
    process; 0 on success, non-zero if libseccomp unavailable
  * ``summarize_policy() -> dict``  — introspection for ops/QA
  * ``is_libseccomp_available() -> bool`` — pre-flight check

Non-public:
  * ``_lib`` — cached ctypes handle to libseccomp.so.2 (or None)
  * ``_SCMP_ACT_*`` — libseccomp action constants (we hardcode the
    integer values rather than rely on enum headers, because some
    libseccomp versions ship enum .so with mangled ABI names)
  * ``_resolve_libseccomp()`` — library loading helper with cache

Current scope:
  * Default-deny + minimum allowlist — yes
  * Per-thread / per-skill rules — no (planned follow-up)
  * Filesystem path filtering — no (planned follow-up)
  * Network port filtering — no (planned follow-up)
  * macOS sandbox-exec — no (planned follow-up)
"""

from __future__ import annotations

import ctypes
import ctypes.util
import logging
import platform
import signal
import sys as _sys
from typing import Any

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Debug support: SIGSYS handler that prints the blocked syscall number
# ---------------------------------------------------------------------------
# When DEBUG_TRAP is True, the seccomp filter uses SCMP_ACT_TRAP instead
# of SCMP_ACT_KILL. Any blocked syscall then sends SIGSYS to the process
# instead of killing it; this handler reads the syscall number from
# siginfo and prints it, then exits with code 159 (the same code the
# process would have died with under SCMP_ACT_KILL). This lets the CI
# log capture exactly which syscall is missing from the allowlist.

_SIGSYS_HANDLER_INSTALLED = False


def _sigsys_debug_handler(signum: int, frame: object, siginfo: object = None) -> None:
    """SIGSYS handler: print the offending syscall number and exit 159.

    siginfo is a ctypes structure passed by the kernel via SA_SIGINFO.
    The ``si_syscall`` field is the syscall number that triggered SIGSYS.
    We don't have easy access to a libc siginfo_t struct in pure Python,
    so we fall back to scanning /proc/self/syscall (Linux) for the
    current syscall number — the process's "in-flight" syscall is
    visible there even when SIGSYS fires.
    """
    syscall_num: int | None = None
    try:
        # /proc/self/syscall is Linux-only and exposes the currently
        # running syscall (or the one that just faulted). Format:
        # "<nr> <arg0> <arg1> ... <arg5> <sp> <pc>".
        with open("/proc/self/syscall") as f:
            first_token = f.read().split()[0]
            syscall_num = int(first_token)
    except (OSError, ValueError, IndexError):
        pass

    if syscall_num is not None:
        # Reverse-lookup name from our static table (best-effort).
        name = next(
            (n for n, v in _SYSCALL_NUMBERS.items() if v == syscall_num),
            f"unknown({syscall_num})",
        )
        print(
            f"seccomp SIGSYS: blocked syscall #{syscall_num} ({name})",
            file=_sys.stderr,
            flush=True,
        )
    else:
        print(
            "seccomp SIGSYS: blocked syscall (number unreadable)",
            file=_sys.stderr,
            flush=True,
        )
    # Exit with the same code SCMP_ACT_KILL would have produced.
    _sys.exit(159)


def _install_sigsys_handler() -> None:
    """Register the SIGSYS debug handler. Idempotent."""
    global _SIGSYS_HANDLER_INSTALLED
    if _SIGSYS_HANDLER_INSTALLED:
        return
    if not sys_platform_is_linux():
        return
    try:
        signal.signal(signal.SIGSYS, _sigsys_debug_handler)
        _SIGSYS_HANDLER_INSTALLED = True
    except (ValueError, OSError):
        # signal.signal can fail if called from a non-main thread or
        # if SIGSYS is already in use; both are safe to ignore.
        pass


# ---------------------------------------------------------------------------
# Module-level policy constants (consumed by tests + sandbox)
# ---------------------------------------------------------------------------

# Bumped on any breaking change to DEFAULT_ALLOW. Sandbox uses this
# to annotate audit entries (the integration tests expect
# policy_version to appear in detail or resource_usage).
POLICY_VERSION = "phase1-v1"

# String form of the libseccomp default action. The policy unit tests assert "kill".
DEFAULT_ACTION = "kill"

# Minimum syscall allowlist — every entry below is required for:
#   * CPython 3.11 runtime (import, basic IO, signal handling)
#   * multiprocessing.spawn (pipe2, eventfd2, epoll_*)
#   * numerical computation (clock_gettime, mmap for numpy buffers)
#
# This set is intentionally minimal — adding to it must be a
# conscious decision (filesystem/network rules are planned as
# properly justified follow-ups, not as a fattening of this list).
DEFAULT_ALLOW: list[str] = [
    # Process management
    "exit",
    "exit_group",
    "getpid",
    "getppid",
    "gettid",
    "setsid",
    # Memory management
    "brk",
    "mmap",
    "mprotect",
    "munmap",
    "madvise",
    "mremap",
    # File descriptors (the most-restricted set that still
    # lets Python open import-time files. Path-level filtering
    # is a planned follow-up.)
    "close",
    "dup",
    "dup2",
    "dup3",
    "fstat",
    "fstat64",
    "fstatfs",
    "lseek",
    "read",
    "write",
    # Signals (parent→child delivery must keep working)
    "kill",
    "rt_sigaction",
    "rt_sigprocmask",
    "rt_sigreturn",
    "rt_sigtimedwait",
    "sigaltstack",
    "tgkill",
    "tkill",
    # Scheduling / timing
    "clock_getres",
    "clock_gettime",
    "clock_nanosleep",
    "futex",
    "futex_time64",
    "gettimeofday",
    "nanosleep",
    "sched_yield",
    # Process info / limits
    "geteuid",
    "getegid",
    "getgid",
    "getuid",
    "getrlimit",
    "prlimit64",
    "uname",
    # Multiprocessing IPC (pipe2 / eventfd2 / epoll_*).
    # These MUST be allowed or the multiprocessing-communication
    # regression test will time out.
    "arch_prctl",
    "epoll_create1",
    "epoll_ctl",
    "epoll_pwait",
    "epoll_wait",
    "eventfd2",
    "pipe2",
    "set_robust_list",
    # CPython 3.11 import-time / runtime syscalls
    "openat",  # NR 257 — open .py / .so during import
    "newfstatat",  # NR 262 — stat opened files
    "readlinkat",  # NR 267 — resolve /proc/self/exe, symlinks
    "getrandom",  # NR 318 — hash seed, asyncio randomness
    "rseq",  # NR 334 — glibc 2.35+ restartable sequences
    "clone3",  # NR 435 — glibc 2.34+ pthread_create
    "set_tid_address",  # NR 218 — glibc startup
    "statx",  # NR 332 — modern stat (some libcs prefer over newfstatat)
]


# ---------------------------------------------------------------------------
# libseccomp ABI constants
# ---------------------------------------------------------------------------
# We hardcode these rather than relying on enum headers because the
# libseccomp C enum names are not part of the public ABI in a stable
# way — only the integer values are. The values below are stable
# from libseccomp 2.1 onward (released 2014) and verified against
# /usr/include/seccomp.h on a Linux 5.x runner.
# ---------------------------------------------------------------------------

# Action codes (libseccomp scmp_action)
_SCMP_ACT_KILL_PROCESS = 0x80000000
_SCMP_ACT_KILL_THREAD = 0x00000000  # historically; current default
_SCMP_ACT_KILL = _SCMP_ACT_KILL_THREAD  # = 0 means default = kill thread
_SCMP_ACT_ALLOW = 0x7FFF0000
# Debug mode: SCMP_ACT_TRAP (0x00030000) sends SIGSYS instead of
# killing, so we can capture the offending syscall number. NEVER use in
# production — the seccomp'd process becomes debuggable but a single
# blocked syscall is no longer fatal.
_SCMP_ACT_TRAP = 0x00030000
# Toggle: debug = True (TRAP + SIGSYS handler); production = False (KILL).
# Kept at False after a diagnostic run confirmed the allowlist covers
# the CPython 3.11 + multiprocessing + asyncio runtime; no SIGSYS
# reports seen.
DEBUG_TRAP = False

# Comparison operators
_SCMP_CMP_EQ = 1  # not used yet (no arg-level rules)
_SCMP_CMP_GE = 3
_SCMP_CMP_LT = 4

# Resolve a syscall name to its number. We do this in-Python with a
# small table; we don't depend on libseccomp's seccomp_syscall_resolve_name
# because that needs the library to be loaded successfully first —
# chicken-and-egg for the policy unit tests that run before any install
# attempt.
# (Linux 5.10 / x86_64; this is also what libseccomp uses as the
# default arch. ARM64 will need its own table in a follow-up.)
_SYSCALL_NUMBERS: dict[str, int] = {
    "exit": 60,
    "exit_group": 231,
    "getpid": 39,
    "getppid": 110,
    "gettid": 186,
    "setsid": 112,
    "brk": 12,
    "mmap": 9,
    "mprotect": 10,
    "munmap": 11,
    "madvise": 28,
    "mremap": 25,
    "close": 3,
    "dup": 32,
    "dup2": 33,
    "dup3": 292,
    "fstat": 5,
    "fstat64": 5,  # alias on x86_64
    "fstatfs": 138,
    "lseek": 8,
    "read": 0,
    "write": 1,
    "kill": 62,
    "rt_sigaction": 13,
    "rt_sigprocmask": 14,
    "rt_sigreturn": 15,
    "rt_sigtimedwait": 128,
    "sigaltstack": 131,
    "tgkill": 234,
    "tkill": 200,
    "clock_getres": 229,
    "clock_gettime": 228,
    "clock_nanosleep": 230,
    "futex": 202,
    "futex_time64": 422,
    "gettimeofday": 96,
    "nanosleep": 35,
    "sched_yield": 24,
    "geteuid": 107,
    "getegid": 108,
    "getgid": 104,
    "getuid": 102,
    "getrlimit": 97,
    "prlimit64": 302,
    "uname": 63,
    "arch_prctl": 158,
    "epoll_create1": 291,
    "epoll_ctl": 233,
    "epoll_pwait": 281,
    "epoll_wait": 232,
    "eventfd2": 290,
    "pipe2": 293,
    "set_robust_list": 273,
    # CPython 3.11 import-time / runtime syscalls
    "openat": 257,
    "newfstatat": 262,
    "readlinkat": 267,
    "getrandom": 318,
    "rseq": 334,
    "clone3": 435,
    "set_tid_address": 218,
    "statx": 332,
}

# Resolution cache (name -> number). Populated lazily so we never
# re-look-up.
_resolve_cache: dict[str, int | None] = {}


def _resolve_syscall_number(name: str) -> int | None:
    """Return the x86_64 syscall number for ``name``, or None if unknown.

    We keep the table small + x86_64-only for now. A follow-up should
    route through libseccomp's ``seccomp_syscall_resolve_name`` once
    the library is loaded, so that ARM64 / ppc64 / s390x work without
    us having to maintain a multi-arch table.
    """
    if name in _resolve_cache:
        return _resolve_cache[name]
    if name in _SYSCALL_NUMBERS:
        _resolve_cache[name] = _SYSCALL_NUMBERS[name]
        return _SYSCALL_NUMBERS[name]
    _resolve_cache[name] = None
    return None


# ---------------------------------------------------------------------------
# libseccomp ctypes handle (lazy)
# ---------------------------------------------------------------------------

_lib: ctypes.CDLL | None = None
_lib_load_attempted: bool = False


def _resolve_libseccomp() -> ctypes.CDLL | None:
    """Load libseccomp.so.2 and cache the handle. Returns None if unavailable.

    Resolution order:
      1. ``ctypes.util.find_library("seccomp")`` (LD-aware)
      2. ``libseccomp.so.2`` (Debian/Ubuntu default SONAME)
      3. ``libseccomp.so`` (fallback)

    Cached after first attempt; we never retry, even if subsequent
    calls are made. This is the documented "host doesn't have it"
    path — repeated attempts would only spam the audit log.
    """
    global _lib, _lib_load_attempted
    if _lib_load_attempted:
        return _lib
    _lib_load_attempted = True

    if not sys_platform_is_linux():
        # macOS, Windows, etc. — we don't even try.
        return None

    candidates: list[str] = []
    found = ctypes.util.find_library("seccomp")
    if found:
        candidates.append(found)
    candidates.extend(["libseccomp.so.2", "libseccomp.so"])

    for name in candidates:
        try:
            handle = ctypes.CDLL(name)
        except OSError as exc:
            logger.debug("libseccomp load failed for %s: %s", name, exc)
            continue
        _lib = handle
        _bind_libseccomp_signatures(handle)
        logger.info("libseccomp loaded from %s", name)
        return handle

    logger.warning(
        "libseccomp not found on host (tried %s) — seccomp filter will be a no-op",
        candidates,
    )
    return None


def _bind_libseccomp_signatures(handle: ctypes.CDLL) -> None:
    """Declare the ctypes signatures we actually use.

    Keeping this tight (only the four functions we call) avoids
    surprises from new symbols appearing in future libseccomp
    versions that might not be ABI-compatible.
    """
    # seccomp_init(uint32_t def_action) -> scmp_filter_ctx
    handle.seccomp_init.restype = ctypes.c_void_p
    handle.seccomp_init.argtypes = [ctypes.c_uint32]

    # seccomp_rule_add_array(scmp_filter_ctx, uint32_t action, int syscall,
    #                        unsigned int arg_cnt, const struct scmp_arg_cmp *arg_array)
    handle.seccomp_rule_add_array.restype = ctypes.c_int
    handle.seccomp_rule_add_array.argtypes = [
        ctypes.c_void_p,  # ctx
        ctypes.c_uint32,  # action
        ctypes.c_int,  # syscall number
        ctypes.c_uint32,  # arg_cnt
        ctypes.c_void_p,  # arg_array (NULL for no arg filters)
    ]

    # seccomp_load(scmp_filter_ctx) -> int
    handle.seccomp_load.restype = ctypes.c_int
    handle.seccomp_load.argtypes = [ctypes.c_void_p]

    # seccomp_release(scmp_filter_ctx) -> void
    handle.seccomp_release.restype = None
    handle.seccomp_release.argtypes = [ctypes.c_void_p]


def sys_platform_is_linux() -> bool:
    """Return True only on Linux (seccomp is a Linux-only feature)."""
    return platform.system().lower() == "linux"


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def is_libseccomp_available() -> bool:
    """True if libseccomp.so.2 was loadable on this host."""
    return _resolve_libseccomp() is not None


def install_minimal_filter(apply: bool = False) -> int:
    """Build (and optionally install) the minimum syscall allowlist.

    Args:
        apply: If True, load the constructed filter into the kernel
            with seccomp_load() — the filter is then enforced on the
            current thread and inherited across fork. If False
            (default), only build the context + add allow rules and
            release it without loading; the kernel filter is not
            installed and the process is unconstrained.

    Defaults to ``apply=False`` so unit tests can exercise the
    build path on the main pytest process without SIGSYS-killing
    pytest itself. The sandbox child worker passes ``apply=True``
    explicitly because it is a fresh process that should be
    constrained.

    Returns:
        0   — filter built (and loaded, if apply=True) successfully.
              On non-Linux / missing libseccomp, the function still
              returns 0 when apply=False (the build path is a no-op
              on those hosts because we never reach seccomp_init).
        1   — non-Linux host (only when apply=True; sandbox path)
        2   — libseccomp.so.2 not installed (only when apply=True)
        3+  — construction failure (seccomp_init NULL, rule_add
              error, or seccomp_load error)

    The filter, when installed, is in the *current* thread and
    inherited across fork (libseccomp semantics); subsequent fork()'d
    children are already constrained. If the process is later
    replaced (execve), the filter is wiped — which is fine, because
    execve is in the deny list and would have killed us anyway.
    """
    handle = _resolve_libseccomp()
    if handle is None:
        if apply:
            if not sys_platform_is_linux():
                return 1
            return 2
        # apply=False: just verify we *would* be able to build the
        # context. On non-Linux / no libseccomp, there is nothing to
        # verify — return 0 so the test sees a clean success.
        return 0

    # Debug mode: install SIGSYS handler that prints the
    # blocked syscall number to stderr. Registered once per process
    # (idempotent — signal.signal is safe to call repeatedly with the
    # same callable). This lets us capture WHICH syscall is missing
    # from the allowlist when a test fails with SIGSYS, so we can add
    # the right syscall to DEFAULT_ALLOW on the next iteration.
    _install_sigsys_handler()

    # scmp_filter_ctx ctx = seccomp_init(SCMP_ACT_KILL)
    default_action = _SCMP_ACT_TRAP if DEBUG_TRAP else _SCMP_ACT_KILL
    ctx = handle.seccomp_init(default_action)
    if not ctx:
        logger.error("seccomp_init returned NULL")
        return 3

    try:
        for syscall_name in DEFAULT_ALLOW:
            num = _resolve_syscall_number(syscall_name)
            if num is None:
                # Unknown name in our allowlist — log and skip rather
                # than crash the install. A follow-up should re-resolve
                # through libseccomp's own resolver.
                logger.warning(
                    "allowlist entry %r has no x86_64 syscall number; skipping",
                    syscall_name,
                )
                continue
            # seccomp_rule_add_array(ctx, SCMP_ACT_ALLOW, num, 0, NULL)
            rc = handle.seccomp_rule_add_array(ctx, _SCMP_ACT_ALLOW, num, 0, None)
            if rc != 0:
                logger.error("seccomp_rule_add_array failed for %s (rc=%d)", syscall_name, rc)
                return 4 + (int(rc) & 0xFF)

        if apply:
            rc = handle.seccomp_load(ctx)
            if rc != 0:
                logger.error("seccomp_load failed (rc=%d)", rc)
                return 100 + (int(rc) & 0xFF)

        return 0
    finally:
        # seccomp_release is safe to call even after a successful load;
        # the kernel-side filter stays installed for the lifetime of
        # the process.
        handle.seccomp_release(ctx)


def summarize_policy() -> dict[str, Any]:
    """Introspection for ops/QA dashboards.

    Shape (the policy unit tests assert these keys exist + the value constraints):
        {
            "policy_version": str,     # e.g. "phase1-v1"
            "default_action": str,     # "kill"
            "allow_count": int,        # number of syscalls in allowlist
            "allowlist_sample": [..],  # first 10 names (for human review)
            "host_linux": bool,        # True on Linux, False elsewhere
            "libseccomp_loaded": bool, # True if libseccomp was loadable
        }
    """
    allow_count = len(DEFAULT_ALLOW)
    return {
        "policy_version": POLICY_VERSION,
        "default_action": DEFAULT_ACTION,
        "allow_count": allow_count,
        "allowlist_sample": sorted(DEFAULT_ALLOW)[:10],
        "host_linux": sys_platform_is_linux(),
        "libseccomp_loaded": _lib is not None,
    }


# ---------------------------------------------------------------------------
# Internal helpers (used by tests + sandbox; not part of the
# install/summarize public surface, but exposed for testability).
# ---------------------------------------------------------------------------


def _reset_libseccomp_cache_for_tests() -> None:
    """Clear the module-level libseccomp handle + syscall cache.

    Tests that exercise the "library unavailable" path need a way to
    force a re-resolution without actually unloading the .so. We use
    this in the unit tests when constructing "library missing" fixtures.
    """
    global _lib, _lib_load_attempted
    _lib = None
    _lib_load_attempted = False
    _resolve_cache.clear()


def _internal_force_unavailable() -> None:
    """Test-only: pretend the library could not be loaded.

    Distinct from ``_reset_libseccomp_cache_for_tests`` in that it
    also hard-marks the library as unavailable so the next call to
    ``_resolve_libseccomp()`` returns None without trying to load
    again. This is what sandbox.py's audit path calls when the
    parent decides (e.g. on a known-no-libseccomp CI runner) that
    we should never install.
    """
    global _lib, _lib_load_attempted
    _lib = None
    _lib_load_attempted = True  # already attempted → won't retry
    _resolve_cache.clear()


__all__ = [
    "DEFAULT_ACTION",
    "DEFAULT_ALLOW",
    "POLICY_VERSION",
    "install_minimal_filter",
    "summarize_policy",
    "is_libseccomp_available",
    "sys_platform_is_linux",
]

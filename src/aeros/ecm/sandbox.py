"""ECM sandbox with subprocess isolation, resource limits, and audit logging.

ECM skills execute in isolated child processes. Parameters and results are
transferred via multiprocessing queues. The parent process enforces timeouts
and kills the child on violation.
"""

from __future__ import annotations

import logging
import multiprocessing
import platform
import queue
import resource
import signal
import threading
import time
import traceback
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

# Cached platform check for the seccomp skip path. Computed
# once at module load so we don't pay the platform.system() cost on every
# audit event.
_IS_LINUX_PLATFORM: bool = platform.system().lower() == "linux"

# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ResourceLimits:
    """Resource limits applied inside the sandbox child process."""

    max_memory_mb: int = 512
    max_cpu_seconds: float = 30.0
    allowed_paths: tuple[str, ...] = ()  # filesystem whitelist (not enforced at OS level)
    network_allowed: bool = False


@dataclass(frozen=True)
class PermissionSet:
    """Permissions granted to a skill execution."""

    allowed_actuators: tuple[str, ...] = ()  # e.g. ("arm", "gripper")
    allowed_sensors: tuple[str, ...] = ()  # e.g. ("camera", "lidar")
    risk_level_max: int = 3  # max allowed risk level (1-5)


@dataclass(frozen=True)
class SkillResult:
    """Result returned from a sandboxed skill execution."""

    success: bool
    data: dict[str, Any] = field(default_factory=dict)
    error: str | None = None
    duration: float = 0.0
    # Seccomp install status reported by the child process.
    #   "activated"  — filter installed successfully (Linux + libseccomp)
    #   "skipped"    — non-Linux host or libseccomp missing (expected on macOS)
    #   "error"      — installation attempted but failed (should not happen)
    #   ""           — seccomp not attempted (inline mode / legacy)
    seccomp_status: str = ""
    seccomp_policy: str = ""


@dataclass
class SandboxConfig:
    """Configuration for ECMSandbox behaviour."""

    max_memory_bytes: int = 256 * 1024 * 1024  # 256 MB (legacy field, kept for compat)
    max_cpu_time_sec: float = 5.0
    max_open_files: int = 64
    max_threads: int = 8
    workdir: Path | None = None
    sandbox_enabled: bool = True  # set False to bypass subprocess for testing


@dataclass
class AuditEntry:
    """A single audit log entry."""

    timestamp: str
    event: str
    detail: str
    ecm_id: str
    resource_usage: dict[str, Any] = field(default_factory=dict)
    seccomp_policy: str | None = None  # policy version when seccomp is involved


class AuditLogger:
    """Thread-safe in-memory audit log."""

    def __init__(self) -> None:
        self._entries: list[AuditEntry] = []
        self._lock = threading.RLock()

    def log(
        self,
        event: str,
        detail: str,
        ecm_id: str,
        resource_usage: dict[str, Any] | None = None,
        seccomp_policy: str | None = None,
    ) -> None:
        """Append a new audit entry under the lock.

        ``seccomp_policy`` is the policy version stamped on
        seccomp_activated / seccomp_skipped / seccomp_error entries.
        Non-seccomp callers pass ``None`` (default) and the field is
        stored as None on the AuditEntry — the audit integration tests
        look for it specifically on entries where
        ``event == "seccomp_activated"``.
        """
        with self._lock:
            self._entries.append(
                AuditEntry(
                    timestamp=datetime.now().isoformat(),
                    event=event,
                    detail=detail,
                    ecm_id=ecm_id,
                    resource_usage=resource_usage or {},
                    seccomp_policy=seccomp_policy,
                )
            )

    def get_entries(self) -> list[AuditEntry]:
        """Return a snapshot of all audit entries."""
        with self._lock:
            return list(self._entries)

    def dump_to_file(self, path: Path) -> None:
        """Serialise all audit entries to a JSON file."""
        import json

        with self._lock:
            data = [
                {
                    "timestamp": e.timestamp,
                    "event": e.event,
                    "detail": e.detail,
                    "ecm_id": e.ecm_id,
                    "resource_usage": e.resource_usage,
                }
                for e in self._entries
            ]
        path.write_text(json.dumps(data, indent=2))
        logger.info(f"Audit log dumped to {path}")


# ---------------------------------------------------------------------------
# Child-process worker
# ---------------------------------------------------------------------------


def _apply_resource_limits_in_child(limits: ResourceLimits) -> None:
    """Apply OS resource limits inside the child process.

    Uses resource.setrlimit where supported. Logs warnings on failure so the
    child does not crash due to unsupported limits (e.g. on macOS).
    """

    def _try_set(which: int, soft: int, hard: int, name: str) -> None:
        try:
            current_soft, current_hard = resource.getrlimit(which)
            # Never set above the existing hard limit
            effective_hard = min(hard, current_hard) if current_hard >= 0 else hard
            effective_soft = min(soft, effective_hard)
            resource.setrlimit(which, (effective_soft, effective_hard))
        except (ValueError, OSError) as exc:
            logger.warning(f"[sandbox-child] setrlimit({name}) failed: {exc}")

    # Memory limit via RLIMIT_AS (virtual address space)
    mem_bytes = limits.max_memory_mb * 1024 * 1024
    if platform.system() != "Darwin":
        # macOS does not honour RLIMIT_AS reduction reliably
        _try_set(resource.RLIMIT_AS, mem_bytes, mem_bytes, "RLIMIT_AS")

    # CPU time
    cpu_sec = int(limits.max_cpu_seconds)
    _try_set(resource.RLIMIT_CPU, cpu_sec, cpu_sec + 1, "RLIMIT_CPU")


def _child_worker(
    skill_fn: Callable[..., Any],
    args: dict[str, Any],
    limits: ResourceLimits,
    result_queue: multiprocessing.Queue[SkillResult],
) -> None:
    """Entry point for the sandboxed child process.

    Applies resource limits, installs the seccomp filter, runs
    the skill, and puts the result into the queue. Any uncaught
    exception is captured and reported as a failed SkillResult.

    Seccomp installation order (per the acceptance contract):
      1. _apply_resource_limits_in_child (rlimits / fd cap)
      2. install_minimal_filter (seccomp BPF)
      3. skill_fn(**args)

    The filter must be in place *before* user code runs. If the filter
    fails to install on a Linux host (rc != 0 and rc != 1), we still
    proceed — the audit trail will record "error" and the security
    team can investigate. On non-Linux (rc == 1) the install is a
    documented no-op.
    """
    from aeros.ecm.seccomp import (
        POLICY_VERSION,
        install_minimal_filter,
    )

    seccomp_status = ""
    seccomp_policy = POLICY_VERSION

    try:
        _apply_resource_limits_in_child(limits)

        # Install seccomp before user code.
        # NOTE: pass apply=True explicitly — the function default is
        # apply=False so that baseline unit tests can call
        # install_minimal_filter() on the main pytest process without
        # SIGSYS-killing pytest. The sandbox child worker is a fresh
        # process that should be constrained, so we always apply.
        rc = install_minimal_filter(apply=True)
        if rc == 0:
            seccomp_status = "activated"
        elif rc == 1:
            # Non-Linux host — seccomp is kernel-level, can't run here.
            seccomp_status = "skipped"
        elif rc == 2:
            # Linux host without libseccomp — skip but record
            seccomp_status = "skipped"
        else:
            # rc >= 3: libseccomp WAS available (otherwise rc would be 1/2)
            # but init / rule_add / load failed. We must NOT run untrusted
            # skill code without the sandbox in place — fail closed.
            logger.error(
                "seccomp install failed in child (rc=%d) — refusing to run skill unsandboxed",
                rc,
            )
            result_queue.put(
                SkillResult(
                    success=False,
                    error=(
                        "SeccompInstallFailed: seccomp filter install returned "
                        f"rc={rc}; refusing to execute skill without sandbox "
                        "isolation (fail-closed)"
                    ),
                    seccomp_status="error",
                    seccomp_policy=seccomp_policy,
                )
            )
            return

        output = skill_fn(**args)
        if isinstance(output, dict):
            result_queue.put(
                SkillResult(
                    success=True,
                    data=output,
                    seccomp_status=seccomp_status,
                    seccomp_policy=seccomp_policy,
                )
            )
        else:
            result_queue.put(
                SkillResult(
                    success=True,
                    data={"result": output},
                    seccomp_status=seccomp_status,
                    seccomp_policy=seccomp_policy,
                )
            )
    except Exception as exc:  # noqa: BLE001
        tb = traceback.format_exc()
        result_queue.put(
            SkillResult(
                success=False,
                error=f"SandboxCrash: {type(exc).__name__}: {exc}\n{tb}",
                seccomp_status=seccomp_status,
                seccomp_policy=seccomp_policy,
            )
        )


# ---------------------------------------------------------------------------
# ECMSandbox
# ---------------------------------------------------------------------------


class ECMSandbox:
    """Execute ECM skills in isolated child processes with audit logging.

    Each call to execute_skill spawns a fresh multiprocessing.Process. The
    parent enforces a wall-clock timeout and kills the child if it exceeds
    the deadline. Results flow back through a multiprocessing.Queue.

    Set sandbox_enabled=False (via SandboxConfig) to skip subprocess creation
    and run directly — useful in unit tests that cannot fork.
    """

    def __init__(
        self,
        config: SandboxConfig | None = None,
        ecm_id: str = "default",
    ) -> None:
        from aeros.ecm.seccomp import POLICY_VERSION

        self.config = config or SandboxConfig()
        self.ecm_id = ecm_id
        self._audit = AuditLogger()
        self._active = False
        # Policy version this sandbox uses (fixed for now; a
        # follow-up will let SandboxConfig override).
        self._seccomp_policy_version: str = POLICY_VERSION
        # kept for backward compat — reflects parent's view of whether
        # the filter has been installed (always False inline, set via
        # _run_in_subprocess when child reports back).
        self._seccomp_installed = False

    # ------------------------------------------------------------------
    # Public async API
    # ------------------------------------------------------------------

    async def execute_skill(
        self,
        skill_fn: Callable[..., Any],
        args: dict[str, Any],
        permissions: PermissionSet,
        timeout: float = 30.0,
        resource_limits: ResourceLimits | None = None,
    ) -> SkillResult:
        """Run skill_fn(**args) in an isolated child process.

        Returns a SkillResult indicating success or failure. Never raises.
        """
        limits = resource_limits or ResourceLimits()
        start = time.monotonic()

        # Permission check before spawning anything
        perm_error = self._check_permissions(skill_fn, permissions, limits)
        if perm_error:
            duration = time.monotonic() - start
            self._audit.log(
                "permission_denied",
                perm_error,
                self.ecm_id,
                {"duration": duration},
            )
            return SkillResult(
                success=False, error=f"PermissionDenied: {perm_error}", duration=duration
            )

        # Bypass subprocess when sandbox is disabled (test / dev mode)
        if not self.config.sandbox_enabled:
            return self._execute_inline(skill_fn, args, start)

        result = self._run_in_subprocess(skill_fn, args, limits, timeout)
        duration = time.monotonic() - start
        result = SkillResult(
            success=result.success,
            data=result.data,
            error=result.error,
            duration=duration,
        )

        event = "skill_success" if result.success else "skill_failure"
        self._audit.log(event, result.error or "ok", self.ecm_id, {"duration": duration})
        return result

    # ------------------------------------------------------------------
    # Legacy synchronous API (kept for backward compatibility)
    # ------------------------------------------------------------------

    def execute(self, fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
        """Execute fn(*args, **kwargs) — legacy synchronous interface.

        Raises SandboxError when the sandbox is not active.
        """
        if not self._active:
            raise SandboxError(f"Sandbox for ECM {self.ecm_id} is not active")

        start = time.monotonic()
        try:
            result = fn(*args, **kwargs)
            duration = time.monotonic() - start
            self._audit.log("execution_ok", f"returned normally in {duration:.3f}s", self.ecm_id)
            return result
        except Exception as exc:
            duration = time.monotonic() - start
            self._audit.log("execution_error", str(exc), self.ecm_id, {"duration": duration})
            raise SandboxError(f"Execution error: {exc}") from exc

    # ------------------------------------------------------------------
    # Lifecycle methods
    # ------------------------------------------------------------------

    def activate(self) -> None:
        """Mark the sandbox as active."""
        self._active = True
        self._audit.log("sandbox_activate", f"sandbox activated for ECM {self.ecm_id}", self.ecm_id)

    def deactivate(self) -> None:
        """Mark the sandbox as inactive."""
        self._active = False
        self._audit.log(
            "sandbox_deactivate", f"sandbox deactivated for ECM {self.ecm_id}", self.ecm_id
        )

    def uninstall(self) -> None:
        """Clean up the sandbox."""
        self._active = False
        self._audit.log(
            "sandbox_uninstall", f"sandbox uninstalled for ECM {self.ecm_id}", self.ecm_id
        )

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _check_permissions(
        self,
        skill_fn: Callable[..., Any],
        permissions: PermissionSet,
        resource_limits: ResourceLimits | None = None,
    ) -> str | None:
        """Return an error message if permissions are invalid, else None."""
        # Risk level must be within [1, 5]
        if not (1 <= permissions.risk_level_max <= 5):
            return f"risk_level_max must be between 1 and 5, got {permissions.risk_level_max}"

        # Deny skills that require actuators/sensors not in the permission set
        skill_meta = getattr(skill_fn, "_aeros_meta", None)
        if skill_meta is not None:
            required_actuators = set(skill_meta.get("actuators", ()))
            allowed = set(permissions.allowed_actuators)
            denied = required_actuators - allowed
            if denied:
                return f"actuators not permitted: {denied}"

            required_sensors = set(skill_meta.get("sensors", ()))
            allowed_s = set(permissions.allowed_sensors)
            denied_s = required_sensors - allowed_s
            if denied_s:
                return f"sensors not permitted: {denied_s}"

            skill_risk = skill_meta.get("risk_level", 1)
            if skill_risk > permissions.risk_level_max:
                return (
                    f"skill risk level {skill_risk} exceeds "
                    f"max allowed {permissions.risk_level_max}"
                )

        # Network check
        limits = resource_limits or ResourceLimits()
        if not limits.network_allowed:
            if skill_meta is not None and skill_meta.get("network_required", False):
                return "skill requires network access but network_allowed=False"

        return None

    def _execute_inline(
        self, skill_fn: Callable[..., Any], args: dict[str, Any], start: float
    ) -> SkillResult:
        """Run skill_fn directly without subprocess (sandbox_enabled=False)."""
        try:
            output = skill_fn(**args)
            duration = time.monotonic() - start
            data = output if isinstance(output, dict) else {"result": output}
            self._audit.log("skill_success_inline", "ok", self.ecm_id, {"duration": duration})
            return SkillResult(success=True, data=data, duration=duration)
        except Exception as exc:  # noqa: BLE001
            duration = time.monotonic() - start
            error = f"SandboxCrash: {type(exc).__name__}: {exc}"
            self._audit.log("skill_failure_inline", error, self.ecm_id, {"duration": duration})
            return SkillResult(success=False, error=error, duration=duration)

    def _run_in_subprocess(
        self,
        skill_fn: Callable[..., Any],
        args: dict[str, Any],
        limits: ResourceLimits,
        timeout: float,
    ) -> SkillResult:
        """Spawn a child process, wait for result, enforce timeout.

        After the child returns, the parent's audit trail must
        reflect whether seccomp was installed. The child worker reports
        its install status via SkillResult.seccomp_status / .seccomp_policy;
        we translate that into one audit event:
          * "seccomp_activated" — filter installed (rc=0)
          * "seccomp_skipped"   — non-Linux host or libseccomp missing
          * "seccomp_error"     — installation attempted but failed
        """
        ctx = multiprocessing.get_context("spawn")
        result_queue: multiprocessing.Queue[SkillResult] = ctx.Queue()

        try:
            proc = ctx.Process(
                target=_child_worker,
                args=(skill_fn, args, limits, result_queue),
                daemon=True,
            )
            proc.start()
        except (AttributeError, TypeError, Exception) as exc:
            # skill_fn is not picklable (e.g. lambda, closure, local function)
            return SkillResult(
                success=False,
                error=f"SandboxCrash: skill_fn is not picklable: {exc}",
            )

        # Wait for the child to deliver a result. We must NOT block the full
        # timeout when the child has already died: a seccomp-blocked syscall
        # kills the child with SIGSYS almost immediately, and the old code
        # waited the entire wall-clock budget and then mislabelled the death
        # as a TimeoutError. Poll the queue with a short interval and stop as
        # soon as the child exits, so a SIGSYS kill is reported promptly and
        # correctly as a seccomp violation.
        result: SkillResult | None = None
        timed_out = False
        deadline = time.monotonic() + timeout
        while True:
            try:
                result = result_queue.get(timeout=0.1)
                break
            except queue.Empty:
                if not proc.is_alive():
                    # Child exited without (yet) enqueuing a result. Give the
                    # queue feeder thread a brief window to flush a last-moment
                    # value, then stop.
                    try:
                        result = result_queue.get(timeout=0.5)
                    except queue.Empty:
                        result = None
                    break
                if time.monotonic() >= deadline:
                    timed_out = True
                    break

        if timed_out:
            # Genuine wall-clock overrun: the child is still running.
            if proc.is_alive():
                proc.kill()
            proc.join(timeout=5)
            return SkillResult(
                success=False,
                error=f"TimeoutError: skill exceeded {timeout}s wall-clock limit",
            )

        # Reap the child so exitcode is populated.
        proc.join(timeout=5)

        if result is None:
            # The child produced no result and did not time out — it died.
            # Distinguish a seccomp kill (SIGSYS) from any other abnormal exit
            # so the failure is never misattributed to a timeout.
            exitcode = proc.exitcode
            if exitcode is not None and exitcode < 0:
                signum = -exitcode
                if signum == signal.SIGSYS:
                    return SkillResult(
                        success=False,
                        error=(
                            "SeccompViolation: child process killed by SIGSYS "
                            f"(signal {signum}); a syscall outside the seccomp "
                            "allowlist was attempted"
                        ),
                    )
                return SkillResult(
                    success=False,
                    error=f"SandboxCrash: child process killed by signal {signum}",
                )
            return SkillResult(
                success=False,
                error=(
                    f"SandboxCrash: child process exited with code {exitcode} "
                    "without returning a result"
                ),
            )

        # Translate child seccomp status into a single audit event.
        # This runs BEFORE the skill_success/skill_failure event is logged
        # by the caller (execute_skill) so the audit-ordering invariant holds.
        self._record_seccomp_audit(result)

        return result

    def _record_seccomp_audit(self, child_result: SkillResult) -> None:
        """Emit a single seccomp_* audit event based on child-reported status.

        Called only from the subprocess path; inline mode bypasses this
        entirely (per the sandbox contract, inline must NOT install seccomp).
        """
        status = child_result.seccomp_status
        policy = child_result.seccomp_policy or self._seccomp_policy_version

        if status == "activated":
            self._seccomp_installed = True
            self._audit.log(
                "seccomp_activated",
                f"seccomp filter installed (policy_version={policy})",
                self.ecm_id,
                {"policy_version": policy},
                seccomp_policy=policy,
            )
        elif status == "skipped":
            # macOS dev path (non-Linux host), or Linux without libseccomp.
            # Either way: documented skip, never silent.
            reason = (
                "non-Linux host (seccomp is Linux-only)"
                if not _IS_LINUX_PLATFORM
                else "libseccomp not available on this Linux host"
            )
            self._audit.log(
                "seccomp_skipped",
                f"seccomp filter skipped: {reason} (policy_version={policy})",
                self.ecm_id,
                {"policy_version": policy, "reason": reason},
                seccomp_policy=policy,
            )
        elif status == "error":
            # Installation attempted but failed — child proceeded without
            # isolation. Surface this loudly in the audit log.
            self._audit.log(
                "seccomp_error",
                "seccomp filter installation failed; child proceeded without isolation",
                self.ecm_id,
                {"policy_version": policy},
                seccomp_policy=policy,
            )
        # status == "" means legacy child (no seccomp attempted) — silent.

    @property
    def audit(self) -> AuditLogger:
        """Access the audit logger."""
        return self._audit


class SandboxError(Exception):
    """Raised when a sandboxed execution violates its constraints."""

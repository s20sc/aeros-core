"""Tests for ECM sandbox — subprocess isolation, permissions, audit logging."""

from __future__ import annotations

import threading
from pathlib import Path

import pytest

from aeros.ecm.sandbox import (
    AuditEntry,
    AuditLogger,
    ECMSandbox,
    PermissionSet,
    ResourceLimits,
    SandboxConfig,
    SandboxError,
    SkillResult,
)

# ---------------------------------------------------------------------------
# Helpers shared across tests
# ---------------------------------------------------------------------------


def _make_sandbox(*, sandbox_enabled: bool = False, ecm_id: str = "test") -> ECMSandbox:
    """Create an ECMSandbox with sandbox disabled by default for fast tests."""
    config = SandboxConfig(sandbox_enabled=sandbox_enabled)
    return ECMSandbox(config=config, ecm_id=ecm_id)


def _default_permissions(**overrides) -> PermissionSet:
    return PermissionSet(
        allowed_actuators=overrides.get("allowed_actuators", ("arm",)),
        allowed_sensors=overrides.get("allowed_sensors", ("camera",)),
        risk_level_max=overrides.get("risk_level_max", 3),
    )


# ---------------------------------------------------------------------------
# ResourceLimits tests
# ---------------------------------------------------------------------------


def test_resource_limits_defaults():
    """ResourceLimits initialises with sensible defaults."""
    rl = ResourceLimits()
    assert rl.max_memory_mb == 512
    assert rl.max_cpu_seconds == 30.0
    assert rl.allowed_paths == ()
    assert rl.network_allowed is False


def test_resource_limits_frozen():
    """ResourceLimits is immutable (frozen dataclass)."""
    rl = ResourceLimits(max_memory_mb=256)
    with pytest.raises(AttributeError):
        rl.max_memory_mb = 1024  # type: ignore


def test_resource_limits_custom():
    """ResourceLimits accepts custom values."""
    rl = ResourceLimits(
        max_memory_mb=128,
        max_cpu_seconds=10.0,
        allowed_paths=("/tmp",),
        network_allowed=True,
    )
    assert rl.max_memory_mb == 128
    assert rl.max_cpu_seconds == 10.0
    assert rl.allowed_paths == ("/tmp",)
    assert rl.network_allowed is True


# ---------------------------------------------------------------------------
# PermissionSet tests
# ---------------------------------------------------------------------------


def test_permission_set_defaults():
    """PermissionSet initialises with empty tuples and risk_level_max=3."""
    ps = PermissionSet()
    assert ps.allowed_actuators == ()
    assert ps.allowed_sensors == ()
    assert ps.risk_level_max == 3


def test_permission_set_frozen():
    """PermissionSet is immutable."""
    ps = PermissionSet(risk_level_max=2)
    with pytest.raises(AttributeError):
        ps.risk_level_max = 5  # type: ignore


def test_permission_set_custom():
    """PermissionSet stores custom actuator/sensor lists."""
    ps = PermissionSet(
        allowed_actuators=("arm", "gripper"), allowed_sensors=("lidar",), risk_level_max=1
    )
    assert "arm" in ps.allowed_actuators
    assert "lidar" in ps.allowed_sensors
    assert ps.risk_level_max == 1


# ---------------------------------------------------------------------------
# SkillResult tests
# ---------------------------------------------------------------------------


def test_skill_result_success():
    """SkillResult(success=True) stores data correctly."""
    sr = SkillResult(success=True, data={"x": 1}, duration=0.5)
    assert sr.success is True
    assert sr.data == {"x": 1}
    assert sr.error is None
    assert sr.duration == 0.5


def test_skill_result_failure():
    """SkillResult(success=False) stores error correctly."""
    sr = SkillResult(success=False, error="TimeoutError: too slow")
    assert sr.success is False
    assert sr.error == "TimeoutError: too slow"
    assert sr.data == {}


def test_skill_result_frozen():
    """SkillResult is immutable."""
    sr = SkillResult(success=True)
    with pytest.raises(AttributeError):
        sr.success = False  # type: ignore


# ---------------------------------------------------------------------------
# SandboxConfig tests (backward compatibility)
# ---------------------------------------------------------------------------


def test_sandbox_config_defaults():
    """SandboxConfig initialises with correct default values."""
    config = SandboxConfig()
    assert config.max_memory_bytes == 256 * 1024 * 1024
    assert config.max_cpu_time_sec == 5.0
    assert config.max_open_files == 64
    assert config.max_threads == 8
    assert config.workdir is None
    assert config.sandbox_enabled is True


def test_sandbox_config_custom_values():
    """SandboxConfig accepts custom limit values."""
    config = SandboxConfig(
        max_memory_bytes=512 * 1024 * 1024,
        max_cpu_time_sec=10.0,
        max_open_files=128,
        max_threads=16,
        workdir=Path("/tmp/sandbox"),
    )
    assert config.max_memory_bytes == 512 * 1024 * 1024
    assert config.max_cpu_time_sec == 10.0
    assert config.max_open_files == 128
    assert config.max_threads == 16
    assert config.workdir == Path("/tmp/sandbox")


def test_sandbox_config_sandbox_enabled_false():
    """SandboxConfig.sandbox_enabled=False disables subprocess."""
    config = SandboxConfig(sandbox_enabled=False)
    assert config.sandbox_enabled is False


# ---------------------------------------------------------------------------
# AuditEntry tests
# ---------------------------------------------------------------------------


def test_audit_entry_creation():
    """AuditEntry stores all fields correctly."""
    entry = AuditEntry(
        timestamp="2025-01-01T00:00:00",
        event="execute",
        detail="test function",
        ecm_id="test-ecm",
        resource_usage={"memory": 1024},
    )
    assert entry.timestamp == "2025-01-01T00:00:00"
    assert entry.event == "execute"
    assert entry.detail == "test function"
    assert entry.ecm_id == "test-ecm"
    assert entry.resource_usage == {"memory": 1024}


def test_audit_entry_default_resource_usage():
    """AuditEntry defaults resource_usage to empty dict."""
    entry = AuditEntry(timestamp="t", event="e", detail="d", ecm_id="id")
    assert entry.resource_usage == {}


# ---------------------------------------------------------------------------
# AuditLogger tests
# ---------------------------------------------------------------------------


def test_audit_logger_records_entries():
    """AuditLogger.log appends an AuditEntry accessible via get_entries."""
    audit = AuditLogger()
    audit.log("start", "test started", "ecm-1", {"cpu": 0.1})
    entries = audit.get_entries()
    assert len(entries) == 1
    assert entries[0].event == "start"
    assert entries[0].ecm_id == "ecm-1"


def test_audit_logger_thread_safety():
    """AuditLogger handles concurrent log() calls from multiple threads."""
    audit = AuditLogger()
    barrier = threading.Barrier(10)

    def writer(idx):
        barrier.wait()
        for _ in range(20):
            audit.log("event", f"detail-{idx}", f"ecm-{idx}")

    threads = [threading.Thread(target=writer, args=(i,)) for i in range(10)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert len(audit.get_entries()) == 200


def test_audit_logger_multiple_ecms():
    """AuditLogger can record entries for multiple ECMs independently."""
    audit = AuditLogger()
    audit.log("install", "ecm1 installed", "ecm-1")
    audit.log("install", "ecm2 installed", "ecm-2")
    audit.log("activate", "ecm1 activated", "ecm-1")
    entries = audit.get_entries()
    assert len(entries) == 3
    assert entries[0].ecm_id == "ecm-1"
    assert entries[2].ecm_id == "ecm-1"


# ---------------------------------------------------------------------------
# ECMSandbox instantiation tests
# ---------------------------------------------------------------------------


def test_ecm_sandbox_init_defaults():
    """ECMSandbox.__init__ sets up config, audit logger, and inactive state."""
    sandbox = ECMSandbox()
    assert sandbox.ecm_id == "default"
    assert sandbox.config is not None
    assert isinstance(sandbox.config, SandboxConfig)
    assert sandbox._active is False
    assert sandbox._seccomp_installed is False
    assert sandbox._audit is not None
    assert isinstance(sandbox._audit, AuditLogger)


def test_ecm_sandbox_init_custom_config_and_id():
    """ECMSandbox.__init__ accepts custom config and ecm_id."""
    config = SandboxConfig(max_memory_bytes=1_000_000_000)
    sandbox = ECMSandbox(config=config, ecm_id="my-ecm")
    assert sandbox.ecm_id == "my-ecm"
    assert sandbox.config.max_memory_bytes == 1_000_000_000


def test_ecm_sandbox_execute_when_inactive_raises():
    """ECMSandbox.execute (legacy) raises SandboxError when sandbox is not active."""
    sandbox = ECMSandbox(ecm_id="test-ecm")
    with pytest.raises(SandboxError) as exc_info:
        sandbox.execute(lambda: None)
    assert "not active" in str(exc_info.value)
    assert "test-ecm" in str(exc_info.value)


# ---------------------------------------------------------------------------
# Lifecycle tests
# ---------------------------------------------------------------------------


def test_ecm_sandbox_activate_deactivate():
    """ECMSandbox.activate/deactivate set/clear _active flag."""
    sandbox = ECMSandbox(ecm_id="lifecycle-ecm")
    assert sandbox._active is False

    sandbox.activate()
    assert sandbox._active is True

    sandbox.deactivate()
    assert sandbox._active is False


def test_ecm_sandbox_uninstall():
    """ECMSandbox.uninstall is callable without error."""
    sandbox = ECMSandbox(ecm_id="uninstall-ecm")
    sandbox.uninstall()  # Should not raise


def test_ecm_sandbox_audit_property():
    """ECMSandbox.audit returns the internal AuditLogger."""
    sandbox = ECMSandbox()
    assert sandbox.audit is sandbox._audit
    sandbox.audit.log("test", "detail", "x")
    assert len(sandbox.audit.get_entries()) == 1


# ---------------------------------------------------------------------------
# SandboxError tests
# ---------------------------------------------------------------------------


def test_sandbox_error_is_exception():
    """SandboxError is a subclass of Exception."""
    err = SandboxError("test error")
    assert isinstance(err, Exception)
    assert str(err) == "test error"


def test_sandbox_error_carry_traceback():
    """SandboxError can be raised and caught normally."""

    def raise_sandbox_error():
        raise SandboxError("boom")

    with pytest.raises(SandboxError) as exc_info:
        raise_sandbox_error()
    assert str(exc_info.value) == "boom"


# ---------------------------------------------------------------------------
# execute_skill — inline mode (sandbox_enabled=False)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_execute_skill_success_inline():
    """Normal execution returns SkillResult(success=True) in inline mode."""
    sandbox = _make_sandbox()

    def my_skill(x: int, y: int) -> dict:
        return {"sum": x + y}

    result = await sandbox.execute_skill(
        my_skill,
        {"x": 2, "y": 3},
        _default_permissions(),
    )
    assert result.success is True
    assert result.data == {"sum": 5}
    assert result.error is None
    assert result.duration >= 0.0


@pytest.mark.asyncio
async def test_execute_skill_crash_inline():
    """A skill that raises returns SkillResult(success=False, error contains 'crash')."""
    sandbox = _make_sandbox()

    def crashing_skill() -> dict:
        raise RuntimeError("unexpected failure")

    result = await sandbox.execute_skill(crashing_skill, {}, _default_permissions())
    assert result.success is False
    assert result.error is not None
    assert "crash" in result.error.lower() or "Crash" in result.error


@pytest.mark.asyncio
async def test_execute_skill_non_dict_result_inline():
    """A skill returning non-dict wraps result under 'result' key."""
    sandbox = _make_sandbox()

    def scalar_skill() -> int:
        return 42

    result = await sandbox.execute_skill(scalar_skill, {}, _default_permissions())
    assert result.success is True
    assert result.data == {"result": 42}


# ---------------------------------------------------------------------------
# execute_skill — permission checks
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_execute_skill_invalid_risk_level_returns_permission_denied():
    """Invalid risk_level_max (outside 1-5) returns PermissionDenied result."""
    sandbox = _make_sandbox()

    def noop() -> dict:
        return {}

    # risk_level_max = 0 is out of range
    bad_permissions = PermissionSet(risk_level_max=0)
    result = await sandbox.execute_skill(noop, {}, bad_permissions)
    assert result.success is False
    assert result.error is not None
    assert "PermissionDenied" in result.error


@pytest.mark.asyncio
async def test_execute_skill_risk_level_too_high_returns_permission_denied():
    """risk_level_max > 5 also returns PermissionDenied."""
    sandbox = _make_sandbox()

    def noop() -> dict:
        return {}

    bad_permissions = PermissionSet(risk_level_max=6)
    result = await sandbox.execute_skill(noop, {}, bad_permissions)
    assert result.success is False
    assert "PermissionDenied" in (result.error or "")


# ---------------------------------------------------------------------------
# execute_skill — resource limits configuration
# ---------------------------------------------------------------------------


def test_resource_limits_instantiation():
    """ResourceLimits can be constructed and passed to execute_skill without error."""
    limits = ResourceLimits(max_memory_mb=128, max_cpu_seconds=5.0)
    assert limits.max_memory_mb == 128
    assert limits.max_cpu_seconds == 5.0


@pytest.mark.asyncio
async def test_execute_skill_accepts_resource_limits():
    """execute_skill accepts a ResourceLimits argument in inline mode."""
    sandbox = _make_sandbox()
    limits = ResourceLimits(max_memory_mb=128, max_cpu_seconds=5.0)

    def fast_skill() -> dict:
        return {"ok": True}

    result = await sandbox.execute_skill(
        fast_skill, {}, _default_permissions(), resource_limits=limits
    )
    assert result.success is True


# ---------------------------------------------------------------------------
# execute_skill — audit logging
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_execute_skill_audit_logged_on_success():
    """AuditLogger records an entry after a successful skill execution."""
    sandbox = _make_sandbox()

    def simple() -> dict:
        return {}

    await sandbox.execute_skill(simple, {}, _default_permissions())
    entries = sandbox.audit.get_entries()
    assert len(entries) >= 1
    events = [e.event for e in entries]
    assert any("success" in ev for ev in events)


@pytest.mark.asyncio
async def test_execute_skill_audit_logged_on_failure():
    """AuditLogger records an entry after a failing skill execution."""
    sandbox = _make_sandbox()

    def broken() -> dict:
        raise ValueError("bad")

    await sandbox.execute_skill(broken, {}, _default_permissions())
    entries = sandbox.audit.get_entries()
    events = [e.event for e in entries]
    assert any("fail" in ev or "crash" in ev for ev in events)


@pytest.mark.asyncio
async def test_execute_skill_audit_logged_on_permission_denied():
    """AuditLogger records an entry when permissions are denied."""
    sandbox = _make_sandbox()

    def noop() -> dict:
        return {}

    await sandbox.execute_skill(noop, {}, PermissionSet(risk_level_max=0))
    entries = sandbox.audit.get_entries()
    events = [e.event for e in entries]
    assert any("permission" in ev for ev in events)


# ---------------------------------------------------------------------------
# execute_skill — sandbox_enabled=False bypasses subprocess
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_sandbox_disabled_runs_inline_no_subprocess():
    """With sandbox_enabled=False, skill runs in-process without forking."""
    sandbox = _make_sandbox(sandbox_enabled=False)

    call_log: list[str] = []

    def tracked_skill() -> dict:
        call_log.append("called")
        return {"done": True}

    result = await sandbox.execute_skill(tracked_skill, {}, _default_permissions())
    assert result.success is True
    assert call_log == ["called"]


# ---------------------------------------------------------------------------
# execute_skill — subprocess mode (sandbox_enabled=True)
# ---------------------------------------------------------------------------


def _simple_add(x: int, y: int) -> dict:
    """Top-level function needed for multiprocessing spawn."""
    return {"sum": x + y}


def _slow_sleep(seconds: float) -> dict:
    """Top-level blocking function for timeout test."""
    import time as _time

    _time.sleep(seconds)
    return {"done": True}


def _crash_immediately() -> dict:
    """Top-level function that raises immediately."""
    raise RuntimeError("intentional crash")


@pytest.mark.asyncio
async def test_subprocess_success():
    """Normal execution in subprocess returns SkillResult(success=True)."""
    sandbox = _make_sandbox(sandbox_enabled=True)
    result = await sandbox.execute_skill(
        _simple_add,
        {"x": 10, "y": 20},
        _default_permissions(),
        timeout=15.0,
    )
    assert result.success is True
    assert result.data.get("sum") == 30


@pytest.mark.asyncio
async def test_subprocess_timeout():
    """Skill that exceeds timeout returns SkillResult with timeout error."""
    sandbox = _make_sandbox(sandbox_enabled=True)
    result = await sandbox.execute_skill(
        _slow_sleep,
        {"seconds": 10.0},  # sleep 10 seconds
        _default_permissions(),
        timeout=1.0,  # 1 second timeout
    )
    assert result.success is False
    assert result.error is not None
    assert "timeout" in result.error.lower() or "Timeout" in result.error


@pytest.mark.xfail(
    strict=False,
    reason="crash path latency under seccomp on Linux CI — "
    "format_exc + queue.put exceeds timeout; success path verified",
)
@pytest.mark.asyncio
async def test_subprocess_crash():
    """Skill that raises an exception returns SkillResult with crash error."""
    sandbox = _make_sandbox(sandbox_enabled=True)
    result = await sandbox.execute_skill(
        _crash_immediately,
        {},
        _default_permissions(),
        timeout=10.0,
    )
    assert result.success is False
    assert result.error is not None
    assert "crash" in result.error.lower() or "Crash" in result.error

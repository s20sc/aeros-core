"""Tests for governance policy engine, audit log, and runtime gateway."""

from __future__ import annotations

import pytest

from aeros.governance import (
    AuditRecord,
    GovernanceAuditLog,
    PermissionResult,
    PolicyEngine,
    RuntimeGateway,
    SystemPolicy,
)

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

ECM_ID = "ecm-001"

# Minimal ECM permissions that should pass all three layers
VALID_PERMISSIONS: dict = {
    "allowed_skills": ["move_arm", "grasp"],
    "risk_level": "low",
    "actuators": ["arm", "gripper"],
}


@pytest.fixture()
def engine() -> PolicyEngine:
    """Fresh PolicyEngine with default SystemPolicy."""
    return PolicyEngine()


@pytest.fixture()
def audit() -> GovernanceAuditLog:
    """Fresh audit log."""
    return GovernanceAuditLog()


@pytest.fixture()
def gateway(engine: PolicyEngine, audit: GovernanceAuditLog) -> RuntimeGateway:
    """RuntimeGateway wired with engine and audit."""
    return RuntimeGateway(policy=engine, audit=audit)


# ---------------------------------------------------------------------------
# Layer 1: operator override
# ---------------------------------------------------------------------------


def test_layer1_blocked_skill_is_denied(engine: PolicyEngine) -> None:
    """Skill in _blocked_skills must be denied regardless of ECM permissions."""
    engine.block_skill("move_arm")
    result = engine.check_permission("move_arm", ECM_ID, VALID_PERMISSIONS)
    assert result.allowed is False
    assert result.reason is not None
    assert "blocked" in result.reason


def test_layer1_unblock_restores_access(engine: PolicyEngine) -> None:
    """Unblocking a skill restores access when other layers allow it."""
    engine.block_skill("move_arm")
    engine.unblock_skill("move_arm")
    result = engine.check_permission("move_arm", ECM_ID, VALID_PERMISSIONS)
    assert result.allowed is True


# ---------------------------------------------------------------------------
# Layer 2: ECM allowed_skills scope
# ---------------------------------------------------------------------------


def test_layer2_skill_not_in_allowed_skills_denied(engine: PolicyEngine) -> None:
    """Skill absent from ECM allowed_skills list must be denied."""
    permissions = {**VALID_PERMISSIONS, "allowed_skills": ["grasp"]}
    result = engine.check_permission("move_arm", ECM_ID, permissions)
    assert result.allowed is False
    assert result.reason is not None
    assert "allowed_skills" in result.reason


def test_layer2_no_allowed_skills_key_passes(engine: PolicyEngine) -> None:
    """When ECM omits allowed_skills key entirely, layer 2 passes through."""
    permissions = {"risk_level": "low", "actuators": ["arm"]}
    result = engine.check_permission("any_skill", ECM_ID, permissions)
    assert result.allowed is True


# ---------------------------------------------------------------------------
# Layer 3: risk level and actuator scope
# ---------------------------------------------------------------------------


def test_layer3_high_risk_denied(engine: PolicyEngine) -> None:
    """High risk_level must be denied by system policy."""
    permissions = {**VALID_PERMISSIONS, "risk_level": "high"}
    result = engine.check_permission("move_arm", ECM_ID, permissions)
    assert result.allowed is False
    assert result.reason is not None
    assert "risk" in result.reason


def test_layer3_critical_risk_denied(engine: PolicyEngine) -> None:
    """Critical risk_level must also be denied."""
    permissions = {**VALID_PERMISSIONS, "risk_level": "critical"}
    result = engine.check_permission("move_arm", ECM_ID, permissions)
    assert result.allowed is False


def test_layer3_unauthorized_actuator_denied(engine: PolicyEngine) -> None:
    """Skill requiring an actuator not in SystemPolicy.allowed_actuators is denied."""
    permissions = {**VALID_PERMISSIONS, "actuators": ["arm", "laser_cutter"]}
    result = engine.check_permission("move_arm", ECM_ID, permissions)
    assert result.allowed is False
    assert result.reason is not None
    assert "actuator" in result.reason


# ---------------------------------------------------------------------------
# All layers pass → allowed
# ---------------------------------------------------------------------------


def test_all_layers_pass_allowed(engine: PolicyEngine) -> None:
    """Skill that satisfies all three layers should be allowed."""
    result = engine.check_permission("move_arm", ECM_ID, VALID_PERMISSIONS)
    assert result.allowed is True
    assert result.reason is None


# ---------------------------------------------------------------------------
# Audit log
# ---------------------------------------------------------------------------


def test_audit_record_is_appended(audit: GovernanceAuditLog) -> None:
    """record() appends an AuditRecord with correct fields."""
    audit.record("move_arm", ECM_ID, "allow")
    log = audit.get_log()
    assert len(log) == 1
    entry = log[0]
    assert isinstance(entry, AuditRecord)
    assert entry.skill == "move_arm"
    assert entry.ecm_id == ECM_ID
    assert entry.decision == "allow"
    assert entry.reason is None


def test_audit_get_log_returns_snapshot(audit: GovernanceAuditLog) -> None:
    """get_log() returns a copy — mutations don't affect internal state."""
    audit.record("move_arm", ECM_ID, "deny", "blocked")
    snapshot = audit.get_log()
    snapshot.clear()
    assert len(audit.get_log()) == 1


def test_audit_records_reason_on_deny(audit: GovernanceAuditLog) -> None:
    """Deny reason is stored correctly in the audit record."""
    audit.record("move_arm", ECM_ID, "deny", "operator blocked")
    entry = audit.get_log()[0]
    assert entry.decision == "deny"
    assert entry.reason == "operator blocked"


# ---------------------------------------------------------------------------
# RuntimeGateway integration
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_gateway_executes_allowed_skill(
    gateway: RuntimeGateway, audit: GovernanceAuditLog
) -> None:
    """Gateway runs skill and returns allow status when policy permits."""
    skill_called = []

    def my_skill() -> dict:
        skill_called.append(True)
        return {"data": 42}

    result = await gateway.execute_with_policy("move_arm", my_skill, ECM_ID, VALID_PERMISSIONS)

    assert result["status"] == "allow"
    assert result["skill"] == "move_arm"
    assert result["ecm_id"] == ECM_ID
    assert result["result"] == {"data": 42}
    assert result["elapsed_ms"] >= 0
    assert skill_called == [True]

    # Audit should have recorded "allow"
    log = audit.get_log()
    assert any(r.decision == "allow" and r.skill == "move_arm" for r in log)


@pytest.mark.asyncio
async def test_gateway_denies_blocked_skill(
    engine: PolicyEngine, gateway: RuntimeGateway, audit: GovernanceAuditLog
) -> None:
    """Gateway denies execution and records audit when policy blocks skill."""
    engine.block_skill("move_arm")
    skill_called = []

    def my_skill() -> dict:
        skill_called.append(True)
        return {}

    result = await gateway.execute_with_policy("move_arm", my_skill, ECM_ID, VALID_PERMISSIONS)

    assert result["status"] == "deny"
    assert skill_called == []  # skill must NOT have been called

    log = audit.get_log()
    assert any(r.decision == "deny" and r.skill == "move_arm" for r in log)


@pytest.mark.asyncio
async def test_gateway_handles_skill_crash(
    gateway: RuntimeGateway, audit: GovernanceAuditLog
) -> None:
    """Gateway catches exceptions and records skill_crash in audit."""

    def crashing_skill() -> None:
        raise RuntimeError("hardware failure")

    result = await gateway.execute_with_policy(
        "move_arm", crashing_skill, ECM_ID, VALID_PERMISSIONS
    )

    assert result["status"] == "skill_crash"
    assert "RuntimeError" in result["reason"]

    log = audit.get_log()
    assert any(r.decision == "skill_crash" for r in log)


@pytest.mark.asyncio
async def test_gateway_supports_async_skill(
    gateway: RuntimeGateway,
) -> None:
    """Gateway correctly awaits coroutine skill functions."""

    async def async_skill() -> dict:
        return {"async": True}

    result = await gateway.execute_with_policy("move_arm", async_skill, ECM_ID, VALID_PERMISSIONS)
    assert result["status"] == "allow"
    assert result["result"] == {"async": True}


# ---------------------------------------------------------------------------
# SystemPolicy immutability
# ---------------------------------------------------------------------------


def test_system_policy_is_frozen() -> None:
    """SystemPolicy dataclass must be immutable (frozen=True)."""
    policy = SystemPolicy()
    with pytest.raises(AttributeError):
        policy.allowed_actuators = ("arm",)  # type: ignore[misc]


def test_permission_result_is_frozen() -> None:
    """PermissionResult dataclass must be immutable (frozen=True)."""
    result = PermissionResult(allowed=True)
    with pytest.raises(AttributeError):
        result.allowed = False  # type: ignore[misc]

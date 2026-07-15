"""End-to-end integration tests for the AEROS governance engine.

All tests are marked @pytest.mark.integration and exercise the full
governance stack without external services.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest

from aeros.governance.audit.logger import AuditLogger
from aeros.governance.audit.store import AuditStore
from aeros.governance.contracts.checker import CompatibilityChecker
from aeros.governance.contracts.model import (
    ECMContract,
    FunctionalSignature,
    ResourceRequirement,
)
from aeros.governance.policy.evaluator import PolicyEvaluator
from aeros.governance.policy.parser import PolicyParser, PolicySet
from aeros.governance.recovery.orchestrator import (
    RecoveryConfig,
    RecoveryOrchestrator,
    RecoveryStrategy,
    RetryStrategy,
)
from aeros.governance.types import (
    EvalContext,
    FailureEvent,
    PolicyAction,
    RecoveryLevel,
    RuntimeState,
    Severity,
)
from aeros.governance.watcher.builtin import (
    AnomalousForceWatcher,
    DriftDetector,
    StuckActionWatcher,
)
from aeros.governance.watcher.engine import AlertHandler, WatcherEngine

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_parser = PolicyParser()


def _make_policy_set(yaml_body: str) -> PolicySet:
    """Parse a YAML policy body and return a PolicySet."""
    return _parser.parse(yaml_body)


def _make_ecm(
    name: str,
    version: str,
    *,
    skills: tuple[str, ...] = (),
    sensors: tuple[str, ...] = (),
    actuators: tuple[str, ...] = (),
) -> ECMContract:
    """Build a minimal ECMContract for testing."""
    return ECMContract(
        name=name,
        version=version,
        functional=FunctionalSignature(skills=skills),
        resources=ResourceRequirement(sensors=sensors, actuators=actuators),
    )


# ---------------------------------------------------------------------------
# Scenario 1: Normal execution + policy allow + complete audit trail
# ---------------------------------------------------------------------------


@pytest.mark.integration
@pytest.mark.asyncio
async def test_policy_allow_produces_audit_entry() -> None:
    """Policy ALLOW decision is recorded as an audit entry with correct fields."""
    policy_set = _make_policy_set(
        """
policies:
  - name: allow_navigate
    capability: "navigate.*"
    condition: "true"
    action: allow
    priority: 10
"""
    )
    evaluator = PolicyEvaluator(policy_set)
    store = AuditStore()
    audit = AuditLogger(store=store, buffer_size=1)

    context = EvalContext()
    decision = await evaluator.evaluate("navigate.go_to", context)

    assert decision.action == PolicyAction.ALLOW
    assert decision.capability == "navigate.go_to"

    entry = await audit.log_policy_decision(decision)
    # Buffer_size=1 means flush was triggered immediately; verify via store
    count = await store.count()
    assert count >= 1, "At least one audit entry should be persisted"
    assert entry.event_type == "policy_decision"
    assert entry.decision == "allow"

    store.close()


# ---------------------------------------------------------------------------
# Scenario 2: Policy deny + audit records deny reason
# ---------------------------------------------------------------------------


@pytest.mark.integration
@pytest.mark.asyncio
async def test_policy_deny_records_reason_in_audit() -> None:
    """DENY decision is recorded in the audit log with the deny reason captured."""
    policy_set = _make_policy_set(
        """
policies:
  - name: deny_high_risk_cut
    capability: "*.cut"
    condition: "risk_level == 'high'"
    action: deny
    priority: 20
"""
    )
    evaluator = PolicyEvaluator(policy_set)
    audit = AuditLogger(buffer_size=100)

    context = EvalContext(risk_level="high")
    decision = await evaluator.evaluate("unsafe.cut", context)

    assert decision.action == PolicyAction.DENY
    assert decision.capability == "unsafe.cut"

    entry = await audit.log_policy_decision(decision)

    assert entry.decision == "deny"
    assert entry.severity == Severity.WARNING
    # Reason field should reference the rule condition
    assert entry.context.get("reason") is not None


# ---------------------------------------------------------------------------
# Scenario 3: require_review policy with threshold condition
# ---------------------------------------------------------------------------


@pytest.mark.integration
@pytest.mark.asyncio
async def test_policy_require_review_for_heavy_payload() -> None:
    """Grasp with payload_kg > 5 triggers REQUIRE_REVIEW decision."""
    policy_set = _make_policy_set(
        """
policies:
  - name: review_heavy_grasp
    capability: "grasp.*"
    condition: "payload_kg > 5"
    action: require_review
    priority: 15
"""
    )
    evaluator = PolicyEvaluator(policy_set)

    context = EvalContext(payload_kg=8.0)
    decision = await evaluator.evaluate("grasp.pick", context)

    assert decision.action == PolicyAction.REQUIRE_REVIEW
    assert decision.rule_name == "review_heavy_grasp"


# ---------------------------------------------------------------------------
# Scenario 4: Execution failure → Recovery L1 succeeds
# ---------------------------------------------------------------------------


@pytest.mark.integration
@pytest.mark.asyncio
async def test_recovery_l1_retry_succeeds_on_first_attempt() -> None:
    """L1 RetryStrategy with attempt=1 returns success without escalation."""
    orchestrator = RecoveryOrchestrator(
        configs=[
            RecoveryConfig(
                level=RecoveryLevel.LOCAL_RETRY,
                strategy=RetryStrategy(max_retries=3, base_delay=0.0),
                max_retries=0,
                timeout_seconds=5.0,
            )
        ]
    )

    failure = FailureEvent(
        skill_name="navigate.go_to",
        ecm_id="ecm-nav-01",
        error="sensor timeout",
        attempt=1,
    )

    result = await orchestrator.handle_failure(failure)

    assert result.success is True
    assert result.level_reached == RecoveryLevel.LOCAL_RETRY
    assert len(result.actions_taken) >= 1
    assert result.actions_taken[0].strategy == "RetryStrategy"


# ---------------------------------------------------------------------------
# Scenario 5: Failure escalates L1 → L2
# ---------------------------------------------------------------------------


class _AlwaysFailStrategy(RecoveryStrategy):
    """Test strategy that always returns False (failure)."""

    async def execute(self, failure: FailureEvent, context: dict) -> bool:
        """Unconditionally return False to simulate irrecoverable L1 failure."""
        return False


class _AlwaysSucceedStrategy(RecoveryStrategy):
    """Test strategy that always returns True (success)."""

    async def execute(self, failure: FailureEvent, context: dict) -> bool:
        """Unconditionally return True to simulate successful L2 peer recovery."""
        return True


@pytest.mark.integration
@pytest.mark.asyncio
async def test_recovery_escalates_from_l1_to_l2() -> None:
    """When L1 fails, orchestrator escalates to L2 which succeeds."""
    orchestrator = RecoveryOrchestrator(
        configs=[
            RecoveryConfig(
                level=RecoveryLevel.LOCAL_RETRY,
                strategy=_AlwaysFailStrategy(),
                max_retries=0,
                timeout_seconds=5.0,
            ),
            RecoveryConfig(
                level=RecoveryLevel.PEER_RECOVERY,
                strategy=_AlwaysSucceedStrategy(),
                max_retries=0,
                timeout_seconds=5.0,
            ),
        ]
    )

    failure = FailureEvent(
        skill_name="grasp.pick",
        ecm_id="ecm-grasp-01",
        error="gripper jam",
        attempt=1,
    )

    result = await orchestrator.handle_failure(failure)

    assert result.success is True
    assert result.level_reached == RecoveryLevel.PEER_RECOVERY
    # Verify both L1 (failed) and L2 (succeeded) actions were taken
    levels = [action.level for action in result.actions_taken]
    assert RecoveryLevel.LOCAL_RETRY in levels
    assert RecoveryLevel.PEER_RECOVERY in levels


# ---------------------------------------------------------------------------
# Scenario 6: Watcher detects drift → WatcherAlert emitted
# ---------------------------------------------------------------------------


@pytest.mark.integration
@pytest.mark.asyncio
async def test_drift_detector_emits_alert_on_state_change() -> None:
    """DriftDetector emits WatcherAlert when world state deviates from expected."""
    handler = AlertHandler()
    engine = WatcherEngine(handler=handler)

    detector = DriftDetector(
        watcher_id="position_drift",
        expected_state={"x": 1.0},
        threshold=0.05,
    )
    await engine.register(detector)

    # State where x=2.0 differs from expected x=1.0 → 100% drift
    state = RuntimeState(world_state={"x": 2.0})
    alerts = await engine.run_once(state)

    assert len(alerts) == 1
    alert = alerts[0]
    assert alert.watcher_id == "position_drift"
    assert alert.severity == Severity.WARNING

    # AlertHandler should have stored the alert
    stored = handler.get_alerts()
    assert len(stored) == 1
    assert stored[0].alert_id == alert.alert_id


# ---------------------------------------------------------------------------
# Scenario 6b: Episode-boundary reset stops cross-episode false-trips
# ---------------------------------------------------------------------------


@pytest.mark.integration
@pytest.mark.asyncio
async def test_episode_boundary_reset_prevents_cross_episode_false_trip() -> None:
    """Drive two episodes through one engine; the boundary reset must clear the
    stateful watchers so episode N's leftover state cannot trip episode N+1.

    Covers both stateful builtin watchers: StuckActionWatcher's repeat counter
    and AnomalousForceWatcher's force history (rate path).
    """
    handler = AlertHandler()
    engine = WatcherEngine(handler=handler)

    stuck = StuckActionWatcher(watcher_id="stuck", max_repeats=5)
    force = AnomalousForceWatcher(watcher_id="force", max_force=1000.0, max_rate=10.0)
    await engine.register(stuck)
    await engine.register(force)

    base = datetime(2026, 1, 1, tzinfo=UTC)

    def _state(step: int, *, force_n: float) -> RuntimeState:
        return RuntimeState(
            world_state={
                "last_action": "grasp",
                "last_action_params": "cup",
                "force": force_n,
            },
            timestamp=(base + timedelta(seconds=step)).isoformat(),
        )

    # --- Episode N: end one step below every threshold (no alert yet). ---
    # 5 identical actions => repeat_count == 5 == max_repeats (strict >, no trip).
    # Force stays low; the last sample seeds force history at t=4s.
    for step in range(5):
        alerts = await engine.run_once(_state(step, force_n=5.0))
        assert alerts == [], f"unexpected alert during episode N at step {step}"

    assert stuck._repeat_count == 5  # primed right at the boundary
    assert len(force._history) > 0  # history carries the last reading

    # --- Episode boundary: reset every watcher. ---
    engine.reset_watchers()

    assert stuck._repeat_count == 0
    assert len(force._history) == 0

    # --- Episode N+1: first observation of the SAME action + a high force. ---
    # Without the reset, repeat_count would go 5 -> 6 and trip StuckAction, and
    # the seeded history (force 5N @ t=4s) vs 900N @ t=5s would be a 895 N/s
    # rate spike tripping AnomalousForce. With the reset, neither fires.
    alerts = await engine.run_once(_state(5, force_n=900.0))

    assert alerts == [], f"episode N+1 false-tripped on residual state: {alerts}"
    assert handler.get_alerts() == []


# ---------------------------------------------------------------------------
# Scenario 7: Contract install check passes (all hardware available)
# ---------------------------------------------------------------------------


@pytest.mark.integration
def test_install_check_passes_when_all_hardware_available() -> None:
    """install_check returns compatible=True when required sensors and actuators exist."""
    contract = _make_ecm(
        "nav-ecm",
        "1.0.0",
        sensors=("camera",),
        actuators=("arm",),
    )

    # Runtime exposes both camera and arm
    state = RuntimeState(
        world_state={
            "sensors": ["camera"],
            "actuators": ["arm"],
        }
    )

    checker = CompatibilityChecker()
    result = checker.install_check(contract, state)

    assert result.compatible is True
    assert result.check_type == "install"
    assert len(result.issues) == 0


# ---------------------------------------------------------------------------
# Scenario 8: Contract install check fails (missing required sensor)
# ---------------------------------------------------------------------------


@pytest.mark.integration
def test_install_check_fails_when_required_sensor_missing() -> None:
    """install_check returns compatible=False and reports missing lidar sensor."""
    contract = _make_ecm(
        "lidar-nav-ecm",
        "1.0.0",
        sensors=("lidar",),
        actuators=(),
    )

    # Runtime has camera but not lidar
    state = RuntimeState(
        world_state={
            "sensors": ["camera"],
            "actuators": [],
        }
    )

    checker = CompatibilityChecker()
    result = checker.install_check(contract, state)

    assert result.compatible is False
    assert any("lidar" in issue for issue in result.issues), (
        f"Expected 'lidar' to appear in issues, got: {result.issues}"
    )


# ---------------------------------------------------------------------------
# Scenario 9: ECM upgrade + breaking change detected (skill removed)
# ---------------------------------------------------------------------------


@pytest.mark.integration
def test_upgrade_check_detects_removed_skill_as_breaking_change() -> None:
    """upgrade_check reports CRITICAL incompatibility when a skill is removed."""
    old_contract = _make_ecm(
        "navigate-ecm",
        "1.0.0",
        skills=("navigate.go_to",),
    )
    new_contract = _make_ecm(
        "navigate-ecm",
        "2.0.0",
        skills=(),  # navigate.go_to removed
    )

    checker = CompatibilityChecker()
    result = checker.upgrade_check(old_contract, new_contract)

    assert result.compatible is False
    assert result.severity == Severity.CRITICAL
    assert any("navigate.go_to" in issue for issue in result.issues), (
        f"Expected removed skill in issues, got: {result.issues}"
    )


# ---------------------------------------------------------------------------
# Scenario 10: Full pipeline — policy → execution → failure → recovery → audit
# ---------------------------------------------------------------------------


@pytest.mark.integration
@pytest.mark.asyncio
async def test_full_pipeline_policy_execution_failure_recovery_audit() -> None:
    """Full governance pipeline: ALLOW → simulated failure → L1 recovery → dual audit entries."""
    # Set up components
    policy_set = _make_policy_set(
        """
policies:
  - name: allow_navigate
    capability: "navigate.*"
    condition: "true"
    action: allow
    priority: 10
"""
    )
    evaluator = PolicyEvaluator(policy_set)
    store = AuditStore()
    audit = AuditLogger(store=store, buffer_size=50)

    orchestrator = RecoveryOrchestrator(
        configs=[
            RecoveryConfig(
                level=RecoveryLevel.LOCAL_RETRY,
                strategy=RetryStrategy(max_retries=3, base_delay=0.0),
                max_retries=0,
                timeout_seconds=5.0,
            )
        ],
        audit_logger=audit,
    )

    # Step 1: Evaluate policy — should ALLOW
    context = EvalContext()
    decision = await evaluator.evaluate("navigate.go_to", context)
    assert decision.action == PolicyAction.ALLOW

    # Step 2: Log the policy decision
    await audit.log_policy_decision(decision)

    # Step 3: Simulate execution failure → trigger recovery
    failure = FailureEvent(
        skill_name="navigate.go_to",
        ecm_id="ecm-nav-01",
        error="obstacle detected",
        attempt=1,
    )
    result = await orchestrator.handle_failure(failure)
    assert result.success is True
    assert result.level_reached == RecoveryLevel.LOCAL_RETRY

    # Step 4: Flush remaining buffer entries to store
    await audit.flush()

    # Step 5: Verify that both policy decision and recovery action were audited
    total = await store.count()
    assert total >= 2, f"Expected at least 2 audit entries (policy + recovery), found {total}"

    policy_entries = await store.query(event_type="policy_decision")
    recovery_entries = await store.query(event_type="recovery_action")

    assert len(policy_entries) >= 1, "policy_decision audit entry missing"
    assert len(recovery_entries) >= 1, "recovery_action audit entry missing"

    store.close()

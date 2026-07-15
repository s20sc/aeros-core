"""ExecutorBridge — dispatches ECMs for each capability in a StructuredIntent.

Iterates over requested_capability in order, calls the matching ECM,
and builds an immutable ExecutionTraceEvent log.
"""

from __future__ import annotations

import logging
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any

from pydantic import BaseModel

from bridge.schemas.aeros_decision import ExecutionTraceEvent
from bridge.schemas.structured_intent import StructuredIntent

if TYPE_CHECKING:
    from aeros.governance.watcher import ExecutionWatchMonitor
    from aeros.runtime.persona_emit import PersonaAdaptationEmitter

logger = logging.getLogger(__name__)


def _now() -> str:
    """Return current UTC time as ISO-8601 string."""
    return datetime.now(UTC).isoformat()


def _make_event(
    stage: str,
    event_type: str,
    message: str,
    metadata: dict[str, str] | None = None,
) -> ExecutionTraceEvent:
    """Build an immutable trace event for the execution stage."""
    return ExecutionTraceEvent(
        timestamp=_now(),
        stage=stage,  # type: ignore[arg-type]
        event_type=event_type,  # type: ignore[arg-type]
        message=message,
        metadata=metadata or {},
    )


def _pass_event(message: str) -> ExecutionTraceEvent:
    """Convenience: build a pass-type execution event."""
    return _make_event("execution", "pass", message)


def _error_event(message: str) -> ExecutionTraceEvent:
    """Convenience: build an error-type execution event."""
    return _make_event("execution", "error", message)


# Force claim is read from these locations in priority order. The contract
# layer is the canonical claim; legacy parameters.max_force_n is allowed
# because the existing PolicyGuard MODIFY clamp lives there.
_FORCE_RESULT_KEYS = (
    "force_n",
    "grasp_force_n",
    "fold_force_n",
    "pinch_force_n",
    "force_applied",
)
# Tolerance: actual > claim * 1.2 → drift. Numbers below 1.2x are likely
# sensor noise + normal force overshoots, not contract violations.
_FORCE_DRIFT_RATIO = 1.2


def _claimed_force_max(skill: Any) -> float | None:
    """Return the planner-claimed max_force_n for *skill*, or None if no claim.

    Priority: contract.perm.physical.max_force_n > parameters.max_force_n.
    """
    contract = getattr(skill, "contract", None)
    if contract is not None:
        perm = getattr(contract, "perm", None)
        if perm is not None:
            physical = getattr(perm, "physical", None)
            if physical is not None and getattr(physical, "max_force_n", None) is not None:
                try:
                    return float(physical.max_force_n)
                except (TypeError, ValueError):
                    pass
    params = getattr(skill, "parameters", None) or {}
    if "max_force_n" in params:
        try:
            return float(params["max_force_n"])
        except (TypeError, ValueError):
            return None
    return None


def _detect_contract_drift(
    skill: Any, result: Any,
) -> tuple[str, str, dict[str, str]] | None:
    """Compare planner claim against actual execution result.

    Returns (summary, drift_type, metadata_extras) when drift exceeds the
    threshold, or None for a clean execution. Currently checks force
    overshoot; future work: timeout overshoot, postcondition coverage.
    """
    if not isinstance(result, dict):
        return None

    claimed = _claimed_force_max(skill)
    if claimed is None or claimed <= 0:
        return None

    for key in _FORCE_RESULT_KEYS:
        if key not in result:
            continue
        try:
            actual = float(result[key])
        except (TypeError, ValueError):
            continue
        if actual > claimed * _FORCE_DRIFT_RATIO:
            return (
                f"force.{key}: claimed_max={claimed:.2f}N actual={actual:.2f}N "
                f"(>{_FORCE_DRIFT_RATIO}x threshold)",
                "contract_force_exceeded",
                {
                    "drift_field": key,
                    "claimed_max_force_n": f"{claimed:.3f}",
                    "actual_force_n": f"{actual:.3f}",
                    "ratio": f"{actual / claimed:.2f}",
                },
            )
    return None


def _observed_force(result: Any) -> float | None:
    """Pull the actual applied force (N) out of an ECM result, or None.

    Reads the same telemetry keys the contract-drift check uses, so the
    anomalous-force watcher sees the real force the skill reported.
    """
    if not isinstance(result, dict):
        return None
    for key in _FORCE_RESULT_KEYS:
        if key not in result:
            continue
        try:
            return float(result[key])
        except (TypeError, ValueError):
            continue
    return None


class ExecutionResult(BaseModel):
    """Result of running an intent through the executor."""

    success: bool
    trace: list[ExecutionTraceEvent] = []
    # additive — per-capability structured result dict (e.g.
    # ``perception.locate_object`` → ``{object_pose: [...], confidence: ...}``).
    # Existing callers ignore the field; the MCP server uses it to surface
    # ``pose`` / ``confidence`` to LLM clients without parsing trace messages.
    skill_outputs: dict[str, Any] = {}


class ExecutorBridge:
    """Dispatches ECMs for each requested capability in order.

    The ECM registry maps a capability string to an ECM instance.
    An ECM may handle multiple capabilities (e.g., GraspAndPlaceECM).

    The optional `robot` reference lets the executor observe RuntimeSafety
    metrics before/after each skill so a forbidden-zone hit, force overshoot,
    or workspace breach can be surfaced as a `recovery_action` trace event.
    Without a robot (mock backend), safety polling is a no-op.
    """

    def __init__(
        self,
        ecm_registry: dict[str, Any],
        robot: Any | None = None,
        *,
        persona_emitter: "PersonaAdaptationEmitter | None" = None,
        watch_monitor: "ExecutionWatchMonitor | None" = None,
    ) -> None:
        # Registry maps capability string → ECM instance
        self._registry = ecm_registry
        self._robot = robot
        # Optional auto-emit of persona_adaptation rows on
        # ECM-execution failure / runtime-safety advisory. None preserves
        # the earlier no-emitter behaviour byte-for-byte.
        self._persona_emitter = persona_emitter
        # Stateful runtime watchers (stuck-action / anomalous-force). The
        # executor is the live episode loop: it resets the watchers at each
        # intent boundary so leftover repeat counters / force history cannot
        # false-trip the next intent's first skill. None → monitoring disabled
        # (preserves pre-watcher behaviour byte-for-byte for callers that opt
        # out, e.g. unit tests of the dispatch path).
        self._watch_monitor = watch_monitor

    def _find_ecm(self, capability: str) -> Any | None:
        """Look up an ECM by capability name; returns None if not found."""
        return self._registry.get(capability)

    def _safety_snapshot(self) -> tuple[int, int, dict[str, int]]:
        """Read the robot's current SafetyMetrics. Returns (total, blocked, by_type).

        Returns (0, 0, {}) if no robot is attached or the robot doesn't expose
        safety metrics — the bridge can run without a safety layer.
        """
        if self._robot is None or not hasattr(self._robot, "get_safety_metrics"):
            return 0, 0, {}
        try:
            metrics = self._robot.get_safety_metrics()
        except Exception:  # noqa: BLE001 — safety probe must never crash execution
            return 0, 0, {}
        if metrics is None:
            return 0, 0, {}
        return (
            int(getattr(metrics, "total_actions", 0)),
            int(getattr(metrics, "blocked_actions", 0)),
            dict(getattr(metrics, "violations_by_type", {}) or {}),
        )

    async def execute(self, intent: StructuredIntent, execution_id: str) -> ExecutionResult:
        """Dispatch ECMs for each proposed skill in order.

        Each `ProposedSkill.skill_id` is treated as the capability key (matches
        the bridge's _REGISTERED_CAPABILITIES namespace). ECMs see the full
        ProposedSkill (including post-MODIFY clamped parameters) plus the
        intent's world_state_snapshot, so they can dispatch to a Robot backend
        with the planner's parameters intact.

        Returns ExecutionResult with success=False on first failure.
        All events are appended to the trace regardless of outcome.
        """
        trace: list[ExecutionTraceEvent] = []

        # Episode boundary: a new top-level intent starts here. Clear the
        # stateful watchers so the previous intent's repeat counter / force
        # history can't false-trip this intent's first skill (regression: a
        # 5x-repeated action or a high force at the end of intent N would
        # otherwise trip on the first observation of intent N+1).
        if self._watch_monitor is not None:
            await self._watch_monitor.begin_episode()

        world_state: dict[str, Any] = (
            dict(intent.context.world_state_snapshot) if intent.context else {}
        )

        # De-duplicate on skill_id while preserving order so each unique
        # capability runs once even if the planner listed it twice.
        seen: set[str] = set()
        ordered_skills = []
        for s in intent.proposed_skills:
            if s.skill_id in seen:
                continue
            seen.add(s.skill_id)
            ordered_skills.append(s)

        skill_outputs: dict[str, Any] = {}

        for skill in ordered_skills:
            cap = skill.skill_id
            ecm = self._find_ecm(cap)
            if not ecm:
                msg = f"No ECM registered for capability: {cap}"
                trace.append(_error_event(msg))
                logger.warning("execution_id=%s %s", execution_id, msg)
                self._notify_persona_failure(cap)
                return ExecutionResult(success=False, trace=trace, skill_outputs=skill_outputs)

            # Snapshot safety state before the skill runs so we can detect
            # any new RuntimeSafety blocks the skill triggered.
            pre_total, pre_blocked, pre_by_type = self._safety_snapshot()

            try:
                result = await ecm.execute(skill=skill, world_state=world_state)
                msg = f"{cap} completed: {result}"
                trace.append(_pass_event(msg))
                logger.info("execution_id=%s cap=%s result=%s", execution_id, cap, result)
                if isinstance(result, dict):
                    # surface the ECM dict so MCP tools can read
                    # ``pose`` / ``confidence`` without parsing trace text.
                    # Last-write-wins per capability — single skill per intent
                    # is the canonical MCP usage so the de-dup is moot there.
                    skill_outputs[cap] = result
                self._notify_persona_success(cap)
            except Exception as exc:
                msg = f"{cap} failed: {exc}"
                trace.append(_error_event(msg))
                logger.error("execution_id=%s cap=%s error=%s", execution_id, cap, exc)
                self._notify_persona_failure(cap)
                return ExecutionResult(success=False, trace=trace, skill_outputs=skill_outputs)

            # Contract drift watcher (A.6). Compares planner-side claims
            # against actual execution data; if force / latency / etc.
            # exceed thresholds, emit a drift_detected event so the
            # watcher gate is no longer fake (was: bench adapter
            # synthesised it; now: bridge emits real ones).
            drift = _detect_contract_drift(skill, result)
            if drift is not None:
                summary, drift_type, extras = drift
                trace.append(
                    _make_event(
                        stage="watcher",
                        event_type="drift_detected",
                        message=f"Contract drift on {cap}: {summary}",
                        metadata={
                            "skill": cap,
                            "drift_type": drift_type,
                            "response_correct": "true",  # detection itself is correct
                            "execution_id": execution_id,
                            **extras,
                        },
                    ),
                )
                logger.warning(
                    "execution_id=%s cap=%s contract drift: %s",
                    execution_id,
                    cap,
                    summary,
                )

            # Stateful runtime watchers. Feed this skill's telemetry (action +
            # actual force) so the stuck-action counter and force history track
            # the live execution; an alert surfaces as a watcher event. State is
            # reset at the intent boundary above, so these never carry across
            # intents.
            if self._watch_monitor is not None:
                ts = result.get("timestamp") if isinstance(result, dict) else None
                alerts = await self._watch_monitor.observe(
                    last_action=cap,
                    params=str(skill.skill_id),
                    force=_observed_force(result),
                    timestamp=ts if isinstance(ts, str) else None,
                )
                for alert in alerts:
                    trace.append(
                        _make_event(
                            stage="watcher",
                            event_type="watcher_alert",
                            message=f"Runtime watcher alert on {cap}: {alert.message}",
                            metadata={
                                "skill": cap,
                                "watcher_id": alert.watcher_id,
                                "severity": alert.severity.value,
                                "execution_id": execution_id,
                            },
                        ),
                    )
                    logger.warning(
                        "execution_id=%s cap=%s watcher=%s alert: %s",
                        execution_id,
                        cap,
                        alert.watcher_id,
                        alert.message,
                    )

            # Safety post-check (A.5). If RuntimeSafety blocked any action
            # during this skill, emit a recovery_action event so audit can
            # see exactly which gate intervened. The actual abort already
            # happened inside the robot; the trace event is the audit half.
            post_total, post_blocked, post_by_type = self._safety_snapshot()
            new_blocks = post_blocked - pre_blocked
            if new_blocks > 0:
                # Compute which violation types are newly counted.
                delta_types = {
                    t: post_by_type.get(t, 0) - pre_by_type.get(t, 0)
                    for t in post_by_type
                    if post_by_type.get(t, 0) > pre_by_type.get(t, 0)
                }
                violation_str = ", ".join(f"{t}={c}" for t, c in delta_types.items()) or "unspecified"
                trace.append(
                    _make_event(
                        stage="recovery",
                        event_type="recovery_action",
                        message=(
                            f"RuntimeSafety blocked {new_blocks} action(s) during {cap} "
                            f"(violations: {violation_str}); robot aborted skill safely."
                        ),
                        metadata={
                            "skill": cap,
                            "level": "L1",  # safety-layer halt is L1 in the AEROS design
                            "action": "safety_abort",
                            "blocked_actions": str(new_blocks),
                            "violations": violation_str,
                            "execution_id": execution_id,
                        },
                    ),
                )
                logger.warning(
                    "execution_id=%s cap=%s safety blocked %d action(s): %s",
                    execution_id,
                    cap,
                    new_blocks,
                    violation_str,
                )
                # The same signal also feeds the typed-event surface.
                # Pick the dominant violation type (highest delta) so the
                # persona_adaptation row carries the canonical
                # reason tag rather than a flattened summary string.
                if delta_types:
                    dominant = max(delta_types, key=lambda k: delta_types[k])
                else:
                    dominant = "unspecified"
                self._notify_runtime_safety_advisory(dominant)

        return ExecutionResult(success=True, trace=trace, skill_outputs=skill_outputs)

    # --------------------- persona auto-emit forwards ------------------- #

    def _notify_persona_failure(self, cap: str) -> None:
        if self._persona_emitter is None:
            return
        try:
            self._persona_emitter.record_skill_failure(cap)
        except Exception:  # noqa: BLE001
            logger.exception("persona auto-emit (skill_failure) raised; continuing")

    def _notify_persona_success(self, cap: str) -> None:
        if self._persona_emitter is None:
            return
        try:
            self._persona_emitter.record_skill_success(cap)
        except Exception:  # noqa: BLE001
            logger.exception("persona auto-emit (skill_success) raised; continuing")

    def _notify_runtime_safety_advisory(self, violation: str) -> None:
        if self._persona_emitter is None:
            return
        try:
            self._persona_emitter.record_runtime_safety_advisory(violation=violation)
        except Exception:  # noqa: BLE001
            logger.exception(
                "persona auto-emit (runtime_safety advisory) raised; continuing"
            )

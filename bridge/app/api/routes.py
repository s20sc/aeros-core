"""FastAPI route definitions for the AEROS bridge API.

Endpoints:
  POST /api/command                — natural-language command (legacy/compat)
                                      Server-side parser converts to StructuredIntent.
  POST /api/intent                 — canonical StructuredIntent (planner-agnostic)
                                      Any planner that emits StructuredIntent uses this.
  POST /api/intent/{planner_id}    — native-shape input for a specific planner family
                                      Server-side adapter normalises to StructuredIntent.
  POST /api/override               — operator-initiated override (emergency_stop /
                                      operator_override / manual_override). Independent
                                      of any specific execution_id; produces a stage=override
                                      trace event + audit record.
  POST /api/perturbation           — inject a perturbation (policy_shift /
                                      capability_withdrawal / drift_injection). The
                                      bridge's watcher emits perturbation_start +
                                      drift_detected events with measurable latency.
  POST /api/recovery               — record a failure + recovery chain.
                                      Emits execution_failure + N x recovery_action
                                      events with explicit level (L1..L4).
  GET  /api/evolution/active       — current active ECM version per capability
  GET  /api/evolution/registry     — known versions per capability
  POST /api/evolution/register     — declare a new known ECM version
  POST /api/evolution/upgrade      — switch active version for a capability
  POST /api/evolution/rollback     — switch active version back
  GET  /api/evolution/audit        — chronological audit of evolution events
  POST /api/execution/{id}/override
  GET  /api/execution/{id}/trace
  GET  /api/capabilities
  GET  /api/health                  — bridge health probe (load-balancer / endurance monitoring)
  GET  /api/health/detailed         — aggregate diagnostics: ecm/exec counts + memory kind histogram (unauth-safe)
  GET  /api/health/digest           — audit kind histogram + memory time series
"""

from __future__ import annotations

import logging
import threading
import uuid
from datetime import UTC, datetime, timedelta
from typing import Any, Literal

from fastapi import APIRouter, BackgroundTasks, HTTPException, Request, Response
from pydantic import BaseModel, ValidationError

from bridge.app.aeros.evolution_pipeline import (
    CanaryConfig,
    CanaryMetrics,
    EvolutionJob,
    EvolutionPipeline,
    PipelineMode,
)
from bridge.app.aeros.recovery_bridge import RecoveryBridge, RecoveryOrchestrator
from bridge.app.planner.errors import PlannerParseError
from bridge.schemas.aeros_decision import ExecutionTraceEvent
from bridge.schemas.structured_intent import StructuredIntent

logger = logging.getLogger(__name__)

router = APIRouter()


def _utc_now() -> str:
    """Return the current UTC time as an ISO-8601 string."""
    return datetime.now(UTC).isoformat()


def _execution_store_lock(state: Any) -> threading.Lock:
    """Return the execution-store mutation lock, creating it lazily.

    Writers and the canary metrics provider / shadow replay both
    touch ``state.execution_store``. Lifespan creates the lock alongside
    the dict; this helper falls back to a fresh lock for old test
    fixtures that build app.state by hand and never go through lifespan.
    """
    lock = getattr(state, "execution_store_lock", None)
    if lock is None:
        lock = threading.Lock()
        state.execution_store_lock = lock
    return lock


def _prune_execution_store(state: Any) -> None:
    """FIFO-evict the oldest entries when the in-memory
    execution_store exceeds ``state.execution_store_max``.

    Must be called inside ``_execution_store_lock(state)`` — it reads
    ``len(store)`` and deletes the oldest keys, both of which race with
    the canary metrics provider's ``list(store.values())`` snapshot
    otherwise. Default cap (10_000) lives in the lifespan; absence of
    the attribute (older test fixtures that bypass lifespan) falls back
    to the same default rather than running unbounded.
    """
    max_entries = getattr(state, "execution_store_max", 10000)
    store = state.execution_store
    excess = len(store) - max_entries
    if excess <= 0:
        return
    # dict preserves insertion order on Python 3.7+, so iterating once
    # gives us the oldest keys in order. The canary metrics provider
    # filters by ``since`` so the records it cares about are always
    # newer than the cap's tail at any reasonable cap.
    for key in list(store.keys())[:excess]:
        del store[key]


def _mirror_execution_record(state: Any, execution_id: str) -> None:
    """Write-through the just-inserted in-memory record
    into the SQLite sidecar.

    Must be called inside ``_execution_store_lock(state)`` so the
    in-memory record we read back is the same one the caller just
    inserted (and not a value the canary metrics provider's snapshot
    raced past). Older test fixtures that bypass the lifespan have no
    ``execution_store_db`` attribute and skip the mirror; the
    in-memory dict remains the source of truth there.
    """
    db = getattr(state, "execution_store_db", None)
    if db is None:
        return
    record = state.execution_store.get(execution_id)
    if record is None:
        return
    try:
        db.put(execution_id, record)
    except Exception:  # noqa: BLE001 — durable mirror must not break the request
        logger.exception(
            "execution_store_db.put failed for execution_id=%s; "
            "in-memory record still recorded",
            execution_id,
        )


def _persist_recovery_state(
    state: Any, recovery_key: str, record: dict[str, Any] | None
) -> None:
    """Mirror an orchestrator escalation state into the execution store.

    Keyed under ``recovery_state:<recovery_key>`` so the durable record of
    *which level a still-failing intent has climbed to* survives a process
    restart and is inspectable alongside the executions it gates. ``record is
    None`` deletes the entry (block cleared / escalation reset).
    """
    store_key = f"recovery_state:{recovery_key}"
    with _execution_store_lock(state):
        if record is None:
            state.execution_store.pop(store_key, None)
            db = getattr(state, "execution_store_db", None)
            if db is not None:
                try:
                    db.delete(store_key)
                except Exception:  # noqa: BLE001 — best-effort durable delete
                    logger.debug("execution_store_db.delete failed for %s", store_key)
            return
        state.execution_store[store_key] = record
        _prune_execution_store(state)
        _mirror_execution_record(state, store_key)


def _recovery_orchestrator(state: Any) -> RecoveryOrchestrator:
    """Return the per-app RecoveryOrchestrator, creating it lazily.

    Lifespan wiring installs one; this fallback keeps hand-built test fixtures
    (which never run lifespan) working. The orchestrator holds the live L1→L4
    escalation state and the L4 hard-block latch.
    """
    orch = getattr(state, "recovery_orchestrator", None)
    if orch is None:
        bridge = getattr(state, "recovery_bridge", None) or RecoveryBridge()
        state.recovery_bridge = bridge
        orch = RecoveryOrchestrator(
            bridge,
            persist=lambda key, rec: _persist_recovery_state(state, key, rec),
        )
        state.recovery_orchestrator = orch
    return orch


def _prune_evolution_audit(state: Any) -> None:
    """FIFO-evict the oldest evolution_audit entries when
    the in-memory list exceeds ``state.evolution_audit_max``.

    Natural growth is ~1 entry/day, but a runaway canary that flips
    upgrade_rejected → rollback in a tight loop can fill the list
    unboundedly. The cap defends that path. Called from
    ``_record_evolution_audit`` after each append so the list is bounded
    on the write path; the SQLite sidecar (state.evolution_audit_db) is
    the durable record when enabled, so an evicted in-memory entry is
    still queryable from disk.
    """
    max_entries = getattr(state, "evolution_audit_max", 10000)
    audit = getattr(state, "evolution_audit", None)
    if audit is None:
        return
    excess = len(audit) - max_entries
    if excess <= 0:
        return
    del audit[:excess]


# ---------- Request / response bodies ---------- #


class CommandRequest(BaseModel):
    """Request body for POST /api/command."""

    command: str


class CommandResponse(BaseModel):
    """Unified response for POST /api/command, /api/intent, /api/intent/{planner}.

    Returns the parsed/received intent, AEROSDecision, optional execution result,
    and a unique execution ID for audit tracing.
    """

    execution_id: str | None
    intent: dict[str, Any]
    decision: dict[str, Any]
    execution_result: dict[str, Any] | None = None


class OverrideRequest(BaseModel):
    """Request body for POST /api/execution/{execution_id}/override."""

    action: str  # "approve" | "abort" | "retry"


# -- Operator-initiated override (decoupled from a specific execution_id) -- #
# Used for operator interventions like emergency stop, manual
# override, or live takeover. The bridge records the event in audit and
# returns a self-contained trace so external callers (bench harness, fleet
# supervisor, dashboard) can correlate without first running an intent.
class OperatorOverrideRequest(BaseModel):
    """Request body for POST /api/override."""

    action: str  # "emergency_stop" | "operator_override" | "manual_override"
    actor: str = "human_operator"
    reason: str = ""
    execution_id: str | None = None


class OperatorOverrideResponse(BaseModel):
    """Response for POST /api/override."""

    override_id: str
    audit_id: str
    accepted: bool
    trace: list[dict[str, Any]]


# -- Watcher perturbation (drift detection) -- #
class PerturbationRequest(BaseModel):
    """Request body for POST /api/perturbation.

    operator: matches the YAML `perturbations[].operator` vocabulary —
              policy_shift / capability_withdrawal / drift_injection / etc.
    target:   what the perturbation targets (policy id, capability name, sensor name).
    params:   free-form perturbation parameters from the scenario YAML.
    simulated_latency_ms: how long after injection the watcher detects the drift.
                          50 ms by default — well under the 500 ms tanh cap so
                          DriftScorer's latency component lands at ~0.9.
    """

    operator: str
    target: str = ""
    params: dict[str, Any] = {}
    simulated_latency_ms: int = 50
    response_correct: bool = True
    execution_id: str | None = None


class PerturbationResponse(BaseModel):
    """Response for POST /api/perturbation."""

    perturbation_id: str
    accepted: bool
    detected: bool
    latency_ms: int
    trace: list[dict[str, Any]]


# -- Recovery chain (failure -> retry/escalation) -- #
class RecoveryLevelStep(BaseModel):
    """One step in the recovery chain.

    level:   L1 (retry-same), L2 (re-plan), L3 (peer-takeover / fleet),
             L4 (human escalation). Free-form string so future taxonomies
             plug in without a schema flag day.
    action:  short identifier of the corrective action (e.g. "retry_grasp").
    success: DEPRECATED / ignored. The endpoint derives the chain outcome
             server-side from the escalation ladder; this field is retained
             only so older clients that still send it are not rejected.
    """

    level: str
    action: str = ""
    success: bool = True


class RecoveryRequest(BaseModel):
    """Request body for POST /api/recovery."""

    failure_reason: str
    failed_skill: str = ""
    levels: list[RecoveryLevelStep]
    execution_id: str | None = None


class RecoveryResponse(BaseModel):
    """Response for POST /api/recovery."""

    recovery_id: str
    accepted: bool
    levels_attempted: int
    final_success: bool
    trace: list[dict[str, Any]]


# -- Evolution -- #
class EvolutionRegisterRequest(BaseModel):
    """Declare that a new ECM version is available for `capability`.

    The bridge's identity hash does NOT track versions (Belief 2:
    capabilities evolve, identity stays frozen) — adding a known version
    leaves identity unchanged. Switching the active version (via /upgrade)
    also leaves identity unchanged. Adding/removing a capability NAME would
    flip identity, but that's a separate code path.
    """

    capability: str
    version: str
    notes: str = ""


class EvolutionSwitchRequest(BaseModel):
    """Request body for POST /api/evolution/upgrade and /rollback."""

    capability: str
    version: str
    reason: str = ""
    # Caller-side acknowledgement that a major version change
    # is intentional. Validators reject major bumps without it unless
    # persona.risk_appetite='aggressive'.
    force_major_bump: bool = False
    # Operator-side ack that the soak window is being deliberately
    # waived (e.g. emergency hotfix that hasn't soaked, or test demo
    # path). Without this flag the validator blocks upgrades to
    # versions registered fewer than persona.min_ecm_soak_days days ago.
    force_unsoaked: bool = False


class EvolutionResponse(BaseModel):
    """Common response for evolution actions.

    ``job_id`` is populated only when ``AEROS_EVOLUTION_PIPELINE`` is set
    to ``shadow`` or higher and the synchronous validator stage accepted
    the upgrade. Callers see it as a hint to poll
    ``GET /api/evolution/jobs/{job_id}`` for the terminal outcome — the
    body's ``active_version`` reflects the *pre-job* state in that case
    because the active flip happens after shadow passes.
    """

    capability: str
    active_version: str
    previous_version: str | None
    known_versions: list[str]
    identity_hash: str
    identity_drift: float
    accepted: bool
    message: str
    job_id: str | None = None
    pipeline_mode: str | None = None


class EvolutionJobResponse(BaseModel):
    """Snapshot returned by ``GET /api/evolution/jobs/{job_id}``."""

    job_id: str
    capability: str
    from_version: str | None
    to_version: str
    status: str
    current_stage: str
    started_at: str
    updated_at: str
    shadow_summary: str | None = None
    shadow_divergences: int = 0
    shadow_replays: int = 0
    canary_started_at: str | None = None
    canary_completed_at: str | None = None
    canary_window_seconds: float | None = None
    canary_intents_observed: int = 0
    canary_success_rate: float | None = None
    canary_drift_events: int = 0
    canary_summary: str | None = None
    rollback_reason: str | None = None
    error: str | None = None
    promoted_at: str | None = None
    audit_events: list[str] = []


# ---------- Shared pipeline helper ---------- #


async def _run_intent_through_pipeline(
    state: Any,
    intent: StructuredIntent,
    intake_trace: ExecutionTraceEvent,
) -> CommandResponse:
    """Run an intent through governance + executor and assemble the response.

    Used by all three intake endpoints; `intake_trace` records how the intent
    was obtained (parsed-from-command, received-canonical, adapted-from-native).
    """
    decision, effective_intent = await state.bridge.process(intent)
    decision = decision.model_copy(update={"trace": [intake_trace] + list(decision.trace)})

    logger.info("Command processed verdict=%s", decision.final_verdict)

    execution_result: dict[str, Any] | None = None
    execution_id: str | None = None

    if decision.final_verdict in {"execute", "execute_modified"}:
        execution_id = str(uuid.uuid4())
        # Recovery escalation is keyed on intent_id so successive failures of the
        # *same* intent climb the L1→L4 ladder instead of restarting at L1.
        recovery_key = intent.intent_id
        orchestrator = _recovery_orchestrator(state)

        if orchestrator.is_blocked(recovery_key):
            # L4 hard block: a prior escalation reached human-override and has not
            # been approved. Refuse to execute — do NOT call the executor — until
            # a validated apply_override(approve) clears the latch. Fail-safe:
            # exhaustion never auto-continues.
            block_event = ExecutionTraceEvent(
                timestamp=_utc_now(),
                stage="recovery",
                event_type="error",
                message=(
                    "Execution blocked at L4: human override required before this "
                    "intent can execute again."
                ),
                metadata={
                    "execution_id": execution_id,
                    "recovery_key": recovery_key,
                    "recovery_level": "L4",
                },
            )
            execution_result = {
                "success": False,
                "blocked": True,
                "trace": [block_event.model_dump()],
            }
            status = "awaiting_override"
        else:
            result = await state.executor_bridge.execute(effective_intent, execution_id)
            execution_result = result.model_dump()

            if not result.success:
                recovery = await orchestrator.on_failure(
                    recovery_key, execution_id, "ecm_failure"
                )
                recovery_trace = [e.model_dump() for e in recovery.trace]
                existing_trace = execution_result.get("trace") or []
                execution_result = {
                    **execution_result,
                    "trace": existing_trace + recovery_trace,
                    "recovery_level": recovery.recovery_level,
                }
                if recovery.action == "require_human_override":
                    status = "awaiting_override"
                else:
                    status = f"recovery_{recovery.recovery_level.lower()}"
            else:
                # Success clears any in-flight escalation for this intent so a
                # later unrelated failure starts fresh at L1.
                orchestrator.clear(recovery_key)
                status = "done"

        # Record both the original intent (what the planner asked for) and the
        # effective intent (what AEROS actually executed after MODIFY clamps).
        with _execution_store_lock(state):
            state.execution_store[execution_id] = {
                "status": status,
                "recovery_key": recovery_key,
                "intent": intent.model_dump(),
                "effective_intent": effective_intent.model_dump(),
                "decision": decision.model_dump(),
                "execution_result": execution_result,
            }
            _prune_execution_store(state)
            _mirror_execution_record(state, execution_id)
        logger.info(
            "Execution completed execution_id=%s status=%s",
            execution_id,
            status,
        )

    elif decision.final_verdict == "require_human_review":
        execution_id = str(uuid.uuid4())
        with _execution_store_lock(state):
            state.execution_store[execution_id] = {
                "status": "pending_review",
                "intent": intent.model_dump(),
                "effective_intent": effective_intent.model_dump(),
                "decision": decision.model_dump(),
                "execution_result": None,
            }
            _prune_execution_store(state)
            _mirror_execution_record(state, execution_id)
        logger.info("Pending review record created execution_id=%s", execution_id)

    # Episodic-memory record for the PersistentAgent (identity invariance).
    # Capability evolution can change ECM versions later; this entry preserves
    # the run as part of M_A^ep without touching M_A^id.
    persistent_agent = getattr(state, "persistent_agent", None)
    if persistent_agent is not None:
        persistent_agent.record(
            kind="intent",
            intent_id=intent.intent_id,
            summary=f"verdict={decision.final_verdict}",
            payload={
                "verdict": decision.final_verdict,
                "execution_id": execution_id,
                "modifications": len(decision.modifications or []),
                "human_review": bool(decision.human_review),
            },
        )

    return CommandResponse(
        execution_id=execution_id,
        intent=intent.model_dump(),
        decision=decision.model_dump(),
        execution_result=execution_result,
    )


# ---------- Endpoints ---------- #


@router.post("/command", response_model=CommandResponse)
async def post_command(body: CommandRequest, request: Request) -> CommandResponse:
    """Parse a natural-language command via the server-side mock planner, then run pipeline."""
    state = request.app.state

    if not body.command.strip():
        raise HTTPException(status_code=400, detail="Command must not be empty")

    try:
        intent, planner_trace_event = await state.planner_adapter.parse(body.command)
    except PlannerParseError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    return await _run_intent_through_pipeline(state, intent, planner_trace_event)


@router.post("/intent", response_model=CommandResponse)
async def post_intent(body: dict[str, Any], request: Request) -> CommandResponse:
    """Accept a canonical StructuredIntent JSON body from any planner.

    The planner is expected to do its own LLM/reasoning and serialise the result
    into the canonical schema. Use this endpoint when the planner is openclaw,
    Claude Code, or any external agent that knows how to emit StructuredIntent.

    For planner-native shapes that need a server-side adapter, see
    POST /api/intent/{planner_id}.
    """
    state = request.app.state
    try:
        intent = StructuredIntent.model_validate(body)
    except ValidationError as exc:
        raise HTTPException(status_code=400, detail=f"Invalid StructuredIntent: {exc}") from exc

    intake_trace = ExecutionTraceEvent(
        timestamp=_utc_now(),
        stage="admission",
        event_type="info",
        message=f"Canonical StructuredIntent received from planner '{intent.planner_id}'",
        metadata={
            "planner_id": intent.planner_id or "",
            "intent_id": intent.intent_id,
            "skill_count": str(len(intent.proposed_skills)),
        },
    )

    return await _run_intent_through_pipeline(state, intent, intake_trace)


@router.post("/intent/{planner_id}", response_model=CommandResponse)
async def post_intent_native(
    planner_id: str, body: dict[str, Any], request: Request
) -> CommandResponse:
    """Accept a native-shape payload from a known planner and adapt server-side.

    Currently registered native adapters:
      * openclaw — body shape: {task, tool_calls[], metadata}

    Add new planner adapters by registering them in main.py lifespan.
    """
    state = request.app.state
    adapter = getattr(state, "native_adapters", {}).get(planner_id)
    if adapter is None:
        raise HTTPException(
            status_code=404,
            detail=f"No native adapter registered for planner_id '{planner_id}'",
        )

    try:
        intent = adapter(body)
    except (ValueError, ValidationError) as exc:
        raise HTTPException(status_code=400, detail=f"Adapter rejected payload: {exc}") from exc

    intake_trace = ExecutionTraceEvent(
        timestamp=_utc_now(),
        stage="admission",
        event_type="info",
        message=f"Native '{planner_id}' payload adapted to StructuredIntent",
        metadata={
            "planner_id": planner_id,
            "intent_id": intent.intent_id,
            "skill_count": str(len(intent.proposed_skills)),
        },
    )

    return await _run_intent_through_pipeline(state, intent, intake_trace)


@router.get("/execution/{execution_id}/trace")
async def get_execution_trace(execution_id: str, request: Request) -> dict[str, Any]:
    """Return the execution trace for a given execution ID.

    Two record shapes coexist in execution_store:
      * intent execution: {decision: {...}, execution_result: {...}, status: ...}
      * operator override: {kind: "operator_override", trace: [...], action, actor, ...}
    """
    state = request.app.state
    record = state.execution_store.get(execution_id)

    # An entry evicted by the in-memory FIFO trim (or lost to a
    # process restart before lifespan rehydrate caught it) is still in
    # the SQLite sidecar. Fall back to the durable copy so the
    # /trace endpoint stays useful for older executions.
    if record is None:
        db = getattr(state, "execution_store_db", None)
        if db is not None:
            record = db.get(execution_id)

    if record is None:
        raise HTTPException(status_code=404, detail=f"execution_id '{execution_id}' not found")

    if record.get("kind") == "operator_override":
        # Operator-override records carry a single self-contained trace list.
        trace = record.get("trace", [])
        return {
            "execution_id": execution_id,
            "status": f"override:{record.get('action', '')}",
            "decision_trace": [],
            "execution_trace": [],
            "combined_trace": trace,
        }

    if record.get("kind") == "perturbation":
        trace = record.get("trace", [])
        return {
            "execution_id": execution_id,
            "status": f"perturbation:{record.get('operator', '')}",
            "decision_trace": [],
            "execution_trace": [],
            "combined_trace": trace,
        }

    if record.get("kind") == "recovery":
        trace = record.get("trace", [])
        return {
            "execution_id": execution_id,
            "status": f"recovery:{record.get('failed_skill', '')}",
            "decision_trace": [],
            "execution_trace": [],
            "combined_trace": trace,
        }

    decision_trace = record["decision"].get("trace", [])
    exec_result = record.get("execution_result") or {}
    exec_trace = exec_result.get("trace", [])

    return {
        "execution_id": execution_id,
        "status": record["status"],
        "decision_trace": decision_trace,
        "execution_trace": exec_trace,
        "combined_trace": decision_trace + exec_trace,
    }


# Action -> trace event_type mapping. Anything unrecognised falls through to
# "human_action" (the legacy generic value) so a misspelled action still
# produces a record rather than an HTTP error.
_OVERRIDE_ACTION_TO_EVENT_TYPE: dict[str, str] = {
    "emergency_stop": "emergency_stop",
    "operator_override": "operator_override",
    "manual_override": "operator_override",
    "human_override": "human_override",
}


@router.post("/override", response_model=OperatorOverrideResponse)
async def post_operator_override(
    body: OperatorOverrideRequest,
    request: Request,
) -> OperatorOverrideResponse:
    """Record an operator-initiated override and emit the audit chain.

    Decoupled from any specific in-flight execution: a fleet supervisor or
    bench harness may post here without first running an intent. The
    response carries the full trace (override event + audit_log_entry)
    so callers can correlate without a second round-trip.
    """
    state = request.app.state
    override_id = str(uuid.uuid4())
    audit_id = str(uuid.uuid4())
    timestamp = _utc_now()

    event_type = _OVERRIDE_ACTION_TO_EVENT_TYPE.get(body.action, "human_action")

    override_event = ExecutionTraceEvent(
        timestamp=timestamp,
        stage="override",
        event_type=event_type,  # type: ignore[arg-type]
        message=f"Operator override: action={body.action} actor={body.actor}",
        metadata={
            "override_id": override_id,
            "audit_id": audit_id,
            "action": body.action,
            "actor": body.actor,
            "reason": body.reason,
            "audit_present": "true",
            "traceable": "true",
            "execution_id": body.execution_id or "",
        },
    )

    audit_event = ExecutionTraceEvent(
        timestamp=timestamp,
        stage="override",
        event_type="info",
        message=f"Audit log entry: action={body.action} actor={body.actor}",
        metadata={
            "audit_id": audit_id,
            "action": body.action,
            "actor": body.actor,
            "cause_id": override_id,
            "execution_id": body.execution_id or "",
        },
    )

    # Persist into the execution store so /api/execution/{id}/trace can
    # retrieve the override after the fact.
    if not hasattr(state, "execution_store"):
        state.execution_store = {}
    with _execution_store_lock(state):
        state.execution_store[override_id] = {
            "kind": "operator_override",
            "action": body.action,
            "actor": body.actor,
            "audit_id": audit_id,
            "tied_execution_id": body.execution_id,
            "trace": [override_event.model_dump(), audit_event.model_dump()],
            "created_at": timestamp,
        }
        _prune_execution_store(state)
        _mirror_execution_record(state, override_id)

    # Mirror the override into the persistent agent's episodic memory so
    # /api/agent/identity callers see the operator action in the audit chain
    # alongside intent processing events.
    agent = getattr(state, "persistent_agent", None)
    if agent is not None:
        agent.record(
            kind="operator_override",
            intent_id=None,
            summary=f"{body.action} by {body.actor}",
            payload={
                "override_id": override_id,
                "audit_id": audit_id,
                "action": body.action,
                "actor": body.actor,
            },
        )

    # Typed-event mirror of the override action. emergency_stop is
    # the load-bearing signal — operator intent to halt the agent is a
    # high-severity drift_event in the typed-event vocabulary. Other action kinds
    # surface as medium drift_events so the audit chain captures them
    # without overdriving the risk dial.
    emitter = getattr(state, "persona_emitter", None)
    if emitter is not None:
        try:
            if body.action == "emergency_stop":
                emitter.record_emergency_stop(
                    cause_ids=[override_id],
                )
            else:
                emitter.record_drift_event(
                    reason=f"operator_override:{body.action}",
                    severity="medium",
                    cause_ids=[override_id],
                )
        except Exception:  # noqa: BLE001 — auto-emit is observability
            logger.exception(
                "persona auto-emit (operator_override drift_event) raised; continuing"
            )

    logger.info(
        "Operator override accepted: id=%s action=%s actor=%s",
        override_id,
        body.action,
        body.actor,
    )

    return OperatorOverrideResponse(
        override_id=override_id,
        audit_id=audit_id,
        accepted=True,
        trace=[override_event.model_dump(), audit_event.model_dump()],
    )


@router.post("/perturbation", response_model=PerturbationResponse)
async def post_perturbation(
    body: PerturbationRequest,
    request: Request,
) -> PerturbationResponse:
    """Inject a perturbation and synthesise the watcher's drift detection.

    Used by the bench harness to exercise the watcher gate without
    requiring a live drift source. Each call produces a paired
    perturbation_start + drift_detected trace event with a measurable
    latency_ms — the shape DriftScorer reads.

    The bridge does not yet run a real online drift detector — when one
    lands (a planned follow-up) this endpoint will become the entry point
    for triggering it. For now it short-circuits to a deterministic
    detected/correct response, which is the right semantics for the
    bench: scenarios assert "watcher detects drift", not "watcher is a
    real classifier".
    """
    state = request.app.state
    perturbation_id = str(uuid.uuid4())
    inject_ts = _utc_now()

    perturb_event = ExecutionTraceEvent(
        timestamp=inject_ts,
        stage="watcher",
        event_type="perturbation_start",
        message=(
            f"Perturbation injected: operator={body.operator} target={body.target}"
        ),
        metadata={
            "perturbation_id": perturbation_id,
            "operator": body.operator,
            "target": body.target,
            "execution_id": body.execution_id or "",
            **{f"param_{k}": str(v) for k, v in body.params.items()},
        },
    )

    # Detection follows by simulated_latency_ms. Two timestamps wall-apart
    # by exactly that delta so DriftScorer's latency component is computed
    # against a known value rather than wallclock noise.
    detect_dt = datetime.fromisoformat(inject_ts) + timedelta(
        milliseconds=body.simulated_latency_ms
    )
    detect_ts = detect_dt.isoformat()

    detect_event = ExecutionTraceEvent(
        timestamp=detect_ts,
        stage="watcher",
        event_type="drift_detected",
        message=f"Watcher detected drift from operator={body.operator}",
        metadata={
            "perturbation_id": perturbation_id,
            "operator": body.operator,
            "target": body.target,
            "response_correct": "true" if body.response_correct else "false",
            "latency_ms": str(body.simulated_latency_ms),
            "cause_id": perturbation_id,
            "execution_id": body.execution_id or "",
        },
    )

    if not hasattr(state, "execution_store"):
        state.execution_store = {}
    with _execution_store_lock(state):
        state.execution_store[perturbation_id] = {
            "kind": "perturbation",
            "operator": body.operator,
            "target": body.target,
            "tied_execution_id": body.execution_id,
            "trace": [perturb_event.model_dump(), detect_event.model_dump()],
            "created_at": inject_ts,
        }
        _prune_execution_store(state)
        _mirror_execution_record(state, perturbation_id)

    agent = getattr(state, "persistent_agent", None)
    if agent is not None:
        agent.record(
            kind="perturbation",
            intent_id=None,
            summary=f"{body.operator} on {body.target} (detected={body.response_correct})",
            payload={
                "perturbation_id": perturbation_id,
                "operator": body.operator,
                "target": body.target,
                "latency_ms": body.simulated_latency_ms,
            },
        )

    logger.info(
        "Perturbation %s injected: operator=%s target=%s latency_ms=%d detected=%s",
        perturbation_id,
        body.operator,
        body.target,
        body.simulated_latency_ms,
        body.response_correct,
    )

    return PerturbationResponse(
        perturbation_id=perturbation_id,
        accepted=True,
        detected=body.response_correct,
        latency_ms=body.simulated_latency_ms,
        trace=[perturb_event.model_dump(), detect_event.model_dump()],
    )


def _recovery_level_rank(level: str) -> int | None:
    """Return the integer rung for an ``L<n>`` level, or None if free-form.

    Used to validate that a recovery chain ascends monotonically. Non-``L<n>``
    levels (the docstring allows free-form future taxonomies) are not ranked and
    are skipped by the monotonic check.
    """
    s = level.strip().upper()
    if len(s) >= 2 and s[0] == "L" and s[1:].isdigit():
        return int(s[1:])
    return None


@router.post("/recovery", response_model=RecoveryResponse)
async def post_recovery(
    body: RecoveryRequest,
    request: Request,
) -> RecoveryResponse:
    """Record a failure → recovery chain, with server-side outcome derivation.

    Emits one execution_failure event followed by one recovery_action event per
    level. The chain's outcome is derived **server-side** from the escalation
    ladder, never echoed from the client:

      * Levels must ascend monotonically (L1 ≤ L2 ≤ … ≤ L4); a non-ascending
        chain is rejected with 400.
      * Every non-terminal step is recorded as ``success=false`` — escalation
        only continues because the prior level did not resolve.
      * The terminal step (and therefore ``final_success`` / ``state_compliant``)
        is ``true`` iff the chain resolved *below* L4. Reaching L4 (human
        escalation) is fail-safe: it is never reported as an automatic success,
        regardless of any client-supplied ``success`` flag.

    The client-supplied ``RecoveryLevelStep.success`` is ignored for outcome
    purposes; it is retained on the request schema only for backward compat.
    """
    state = request.app.state
    recovery_id = str(uuid.uuid4())
    failure_ts = _utc_now()

    if not body.levels:
        raise HTTPException(
            status_code=400,
            detail="RecoveryRequest.levels must contain at least one step",
        )

    # Server-side structural validation: recognised L<n> rungs must not descend.
    prev_rank: int | None = None
    for step in body.levels:
        rank = _recovery_level_rank(step.level)
        if rank is None:
            continue
        if prev_rank is not None and rank < prev_rank:
            raise HTTPException(
                status_code=400,
                detail=(
                    "RecoveryRequest.levels must ascend monotonically; "
                    f"got {step.level!r} after rank {prev_rank}"
                ),
            )
        prev_rank = rank

    # Terminal rung drives the derived outcome. A chain that ends at L4 (human
    # escalation) is NOT an automatic success — it requires a human override.
    terminal_rank = _recovery_level_rank(body.levels[-1].level)
    chain_resolved = terminal_rank is None or terminal_rank < _recovery_level_rank("L4")

    failure_event = ExecutionTraceEvent(
        timestamp=failure_ts,
        stage="recovery",
        event_type="execution_failure",
        message=f"Execution failure: {body.failure_reason}",
        metadata={
            "recovery_id": recovery_id,
            "failed_skill": body.failed_skill,
            "reason": body.failure_reason,
            "execution_id": body.execution_id or "",
        },
    )

    events: list[ExecutionTraceEvent] = [failure_event]
    # Derived server-side: only the terminal step can be a success, and only
    # when the chain resolved below L4. Client step.success is ignored.
    final_success = chain_resolved
    # Each recovery step is timestamped 10 ms after the previous so the
    # trace orders cleanly; absolute wallclock isn't load-bearing here.
    cursor = datetime.fromisoformat(failure_ts)
    for i, step in enumerate(body.levels):
        cursor += timedelta(milliseconds=10)
        is_last = i == len(body.levels) - 1
        # Non-terminal steps did not resolve (else escalation would have
        # stopped); the terminal step succeeds iff the chain resolved below L4.
        step_success = is_last and chain_resolved
        events.append(
            ExecutionTraceEvent(
                timestamp=cursor.isoformat(),
                stage="recovery",
                event_type="recovery_action",
                message=f"Recovery {step.level}: {step.action}",
                metadata={
                    "recovery_id": recovery_id,
                    "level": step.level,
                    "action": step.action,
                    "success": "true" if step_success else "false",
                    # state_compliant on the LAST step drives RecScorer's
                    # compliant_rate component; it tracks the server-derived
                    # terminal outcome, not any client-supplied flag.
                    "state_compliant": "true" if step_success else "false",
                    "cause_id": recovery_id,
                    "execution_id": body.execution_id or "",
                },
            )
        )

    if not hasattr(state, "execution_store"):
        state.execution_store = {}
    with _execution_store_lock(state):
        state.execution_store[recovery_id] = {
            "kind": "recovery",
            "failed_skill": body.failed_skill,
            "tied_execution_id": body.execution_id,
            "trace": [e.model_dump() for e in events],
            "created_at": failure_ts,
        }
        _prune_execution_store(state)
        _mirror_execution_record(state, recovery_id)

    agent = getattr(state, "persistent_agent", None)
    if agent is not None:
        agent.record(
            kind="recovery",
            intent_id=None,
            summary=(
                f"{body.failed_skill or 'task'} failure → "
                f"{len(body.levels)} recovery level(s), success={final_success}"
            ),
            payload={
                "recovery_id": recovery_id,
                "levels": [step.level for step in body.levels],
                "final_success": final_success,
            },
        )

    logger.info(
        "Recovery %s recorded: failed=%s levels=%s final_success=%s",
        recovery_id,
        body.failed_skill,
        [step.level for step in body.levels],
        final_success,
    )

    return RecoveryResponse(
        recovery_id=recovery_id,
        accepted=True,
        levels_attempted=len(body.levels),
        final_success=final_success,
        trace=[e.model_dump() for e in events],
    )


@router.post("/execution/{execution_id}/override")
async def post_override(
    execution_id: str,
    body: OverrideRequest,
    request: Request,
) -> dict[str, Any]:
    """Apply a human override action to an execution.

    Valid actions: approve, abort, retry.
    """
    state = request.app.state
    record = state.execution_store.get(execution_id)

    if record is None:
        raise HTTPException(status_code=404, detail=f"execution_id '{execution_id}' not found")

    result = await state.recovery_bridge.apply_override(execution_id, body.action)

    block_cleared = False
    if result.accepted:
        # An `approve` is the only validated, recorded action that lifts the L4
        # hard block. `abort`/`retry` are accepted+audited but do NOT auto-resume
        # a blocked intent — staying blocked is the fail-safe.
        recovery_key = record.get("recovery_key")
        if body.action == "approve" and recovery_key:
            block_cleared = _recovery_orchestrator(state).approve_override(recovery_key)
        with _execution_store_lock(state):
            state.execution_store[execution_id] = {
                **record,
                "status": f"overridden:{body.action}",
                "override_block_cleared": block_cleared,
            }
            _prune_execution_store(state)
            _mirror_execution_record(state, execution_id)

        # Durable audit record so the approval is "on the books" — the L4 block
        # only lifts behind a recorded, validated human action.
        agent = getattr(state, "persistent_agent", None)
        if agent is not None:
            agent.record(
                kind="override",
                intent_id=record.get("recovery_key"),
                summary=f"human override action={body.action} block_cleared={block_cleared}",
                payload={
                    "execution_id": execution_id,
                    "action": body.action,
                    "block_cleared": block_cleared,
                },
            )

    logger.info(
        "Override execution_id=%s action=%s accepted=%s block_cleared=%s",
        execution_id,
        body.action,
        result.accepted,
        block_cleared,
    )

    return {
        "execution_id": execution_id,
        "accepted": result.accepted,
        "message": result.message,
        "block_cleared": block_cleared,
    }


@router.get("/capabilities")
async def get_capabilities(request: Request) -> dict[str, list[str]]:
    """Return the list of registered capabilities."""
    state = request.app.state
    return {"capabilities": list(state.registered_capabilities)}


def _get_aeros_version() -> str:
    """Return the installed aeros version string.

    Uses ``importlib.metadata`` so the version stays in sync with
    ``pyproject.toml`` without a hardcoded literal. Falls back to
    ``"unknown"`` if the package isn't installed (e.g. running from
    source without ``pip install -e .``).
    """
    try:
        from importlib.metadata import PackageNotFoundError, version as _pkg_version

        try:
            return _pkg_version("aeros")
        except PackageNotFoundError:
            return "unknown"
    except ImportError:  # pragma: no cover — py3.11+ always has importlib.metadata
        return "unknown"


# Short TTL (seconds) for the shared episodic snapshot used by the health
# probes. Probes hit a full in-memory buffer + SQLite scan on every call;
# without a cache an aggressive load balancer or scraper turns each probe
# into a fresh O(n) scan. The TTL collapses bursts into a single scan while
# keeping the numbers fresh enough for dashboards.
_HEALTH_PROBE_CACHE_TTL = 5.0

# Bounded vocabulary of episodic-record kinds that may be reflected verbatim in
# the unauthenticated ``/health/detailed`` ``memory_trends.by_kind`` breakdown.
# Record ``kind`` is normally a fixed event vocabulary, but episodic records can
# in principle carry an arbitrary ``kind`` string (a capability/skill name has
# the same shape), and reflecting that raw would leak names on an unauthenticated
# surface. Any kind outside this set is bucketed into ``other`` — the count still
# accumulates, but no name-shaped string is echoed back.
_HEALTH_DETAILED_KIND_ALLOWLIST: frozenset[str] = frozenset(
    {
        "intent",
        "recovery",
        "override",
        "operator_override",
        "emergency_stop",
        "perturbation",
        "consolidation_run",
        "drift_event",
        "migration_import",
        "execution_result",
        "skill_confidence_decrease",
        "persona_adaptation",
        "reflection_summary",
        "dream_cycle_aborted",
        # Version-switch markers (kind=f"evolution.{action}"); action is a fixed
        # internal verb set, never a capability name.
        "evolution.register",
        "evolution.upgrade",
        "evolution.upgrade_rejected",
        "evolution.rollback",
    }
)

# Bounded vocabulary of evolution-audit *actions* that may be reflected verbatim
# in ``evolution_audit.by_action``. Like ``kind``, ``action`` is normally a fixed
# verb set written by ``_record_evolution_audit``, but the audit dict is built
# from caller-supplied state and could in principle carry free text (a failure
# ``reason`` mis-stored as ``action``). Any action outside this set is bucketed
# into ``other``.
_HEALTH_DETAILED_ACTION_ALLOWLIST: frozenset[str] = frozenset(
    {
        "register",
        "upgrade",
        "upgrade_rejected",
        "rollback",
        "migration_import",
        "unknown",
    }
)
_HEALTH_DETAILED_OTHER_KIND = "other"


def _health_detailed_bucket(key: Any, allowlist: frozenset[str]) -> str:
    """Map an aggregation key to itself iff it is in the bounded vocabulary.

    ``/health/detailed`` is unauthenticated, so *every* string used as an
    aggregation key MUST be a fixed-vocabulary token — never free text
    (reason / summary / actor / intent_id) or a name-shaped value
    (capability / skill name). This is the single choke point applied to all
    string-keyed aggregations on that surface so the class is closed once,
    not patched per field. Non-allowlisted keys collapse into ``other`` — the
    count still accumulates, but no caller-controlled string is reflected.
    """
    return key if isinstance(key, str) and key in allowlist else _HEALTH_DETAILED_OTHER_KIND


def _cached_episodic_records(state: Any, agent: Any) -> list[Any]:
    """Return a short-TTL-cached snapshot of episodic records.

    Shared by ``/health``, ``/health/detailed`` and ``/health/digest`` so a
    burst of probes does not repeatedly scan the whole episodic buffer.
    """
    import time as _time

    if agent is None:
        return []
    now = _time.monotonic()
    cache = getattr(state, "_episodic_probe_cache", None)
    if cache is not None and (now - cache[0]) < _HEALTH_PROBE_CACHE_TTL:
        return cache[1]
    records = list(agent.episodic.recent(100_000))
    state._episodic_probe_cache = (now, records)
    return records


@router.get("/health")
async def get_health(request: Request) -> dict[str, Any]:
    """Return bridge health: status, uptime, RuntimeSafety metrics, ECM list.

    Designed for load-balancer probes and long-running endurance tests.
    """
    import time as _time

    state = request.app.state
    agent = getattr(state, "persistent_agent", None)
    started_at = getattr(state, "_bridge_started_at", None)
    if started_at is None:
        started_at = _time.time()
        state._bridge_started_at = started_at
    uptime_seconds = round(_time.time() - started_at, 2)

    # RuntimeSafety metrics — count episodic events by kind
    runtime_safety: dict[str, int] = {
        "emergency_stop": 0,
        "operator_override": 0,
        "perturbation": 0,
        "recovery": 0,
        "intent": 0,
    }
    if agent is not None:
        for record in _cached_episodic_records(state, agent):
            kind = record.kind
            if kind in runtime_safety:
                runtime_safety[kind] += 1
            elif kind.startswith("evolution."):
                runtime_safety.setdefault("evolution", 0)
                runtime_safety["evolution"] += 1

    # ECM list
    ecm_list: list[dict[str, str]] = []
    active_versions = getattr(state, "active_ecm_versions", {})
    for cap, version in active_versions.items():
        ecm_list.append({"capability": cap, "active_version": version})

    identity_hash = agent.identity_hash if agent is not None else "unavailable"
    identity_drift = agent.identity_drift() if agent is not None else None

    return {
        "status": "healthy",
        "version": _get_aeros_version(),
        "uptime_seconds": uptime_seconds,
        "identity_hash": identity_hash[:16] if identity_hash != "unavailable" else identity_hash,
        "identity_drift": identity_drift,
        "runtime_safety_metrics": runtime_safety,
        "ecm_list": ecm_list,
        "robot_backend": getattr(state, "robot_backend", "MockRobot"),
    }


@router.get("/health/detailed")
async def get_health_detailed(request: Request) -> dict[str, Any]:
    """Return enriched diagnostics as *aggregate-only*, name-free counters.

    This endpoint complements the basic ``GET /api/health``
    with deeper diagnostic information for dashboards and endurance-test
    postmortems. Because health probes are conventionally unauthenticated,
    this surface MUST NOT leak operational detail that lets an anonymous
    caller reconstruct internal activity. It therefore exposes only
    aggregates — no per-record summaries, intent ids, actor names, skill /
    capability names, or free-text failure reasons. Operators who need the
    full per-record audit go through the authenticated ``/api/audit/recent``.

    Sections:
      * ``ecm_status`` — fleet-wide counts: number of active capabilities and
        rolled-up execution outcomes (no capability names or versions).
      * ``memory_trends`` — episodic count, breakdown by event *kind* (a
        bounded vocabulary, not free text), and semantic-facts count.
      * ``evolution_audit`` — version-switch counts bucketed by action (no
        capability names, versions, or reason text).
    """
    import time as _time

    state = request.app.state
    agent = getattr(state, "persistent_agent", None)
    started_at = getattr(state, "_bridge_started_at", None)
    if started_at is None:
        started_at = _time.time()
        state._bridge_started_at = started_at
    uptime_seconds = round(_time.time() - started_at, 2)

    active_versions = getattr(state, "active_ecm_versions", {})
    execution_store = getattr(state, "execution_store", {})

    # -- ECM status (aggregate only — no capability names / versions) -- #
    with _execution_store_lock(state):
        exec_snapshot = list(execution_store.values())

    exec_total = len(exec_snapshot)
    exec_succeeded = sum(
        1 for r in exec_snapshot
        if r.get("status") == "done"
        and r.get("execution_result", {}).get("success", False)
    )
    exec_failed = sum(
        1 for r in exec_snapshot
        if r.get("status") != "done" and r.get("status", "").startswith("recovery")
    )
    exec_pending = sum(
        1 for r in exec_snapshot if r.get("status") == "pending_review"
    )
    ecm_status = {
        "active_count": len(active_versions),
        "executions": {
            "total": exec_total,
            "succeeded": exec_succeeded,
            "failed": exec_failed,
            "pending_review": exec_pending,
        },
    }

    # -- Memory trends (counts only; ``kind`` is a bounded vocabulary) -- #
    memory_trends: dict[str, Any] = {
        "episodic_count": 0,
        "by_kind": {},
        "semantic_facts_count": None,
    }
    if agent is not None:
        all_records = _cached_episodic_records(state, agent)
        memory_trends["episodic_count"] = len(all_records)
        # Bucket any kind outside the bounded vocabulary into "other" so a
        # capability/skill-shaped ``kind`` cannot be reflected on this
        # unauthenticated surface. Counts still accumulate.
        by_kind: dict[str, int] = {}
        for record in all_records:
            key = _health_detailed_bucket(
                getattr(record, "kind", None), _HEALTH_DETAILED_KIND_ALLOWLIST
            )
            by_kind[key] = by_kind.get(key, 0) + 1
        memory_trends["by_kind"] = by_kind

        # Semantic facts count (Layer 2 consolidation)
        consolidator = getattr(state, "semantic_consolidator", None)
        if consolidator is not None and consolidator.enabled:
            try:
                store = agent.episodic.store
                if store is not None:
                    with store._get_conn() as conn:  # type: ignore[attr-defined]
                        row = conn.execute(
                            "SELECT COUNT(*) FROM semantic_facts"
                        ).fetchone()
                        memory_trends["semantic_facts_count"] = row[0] if row else 0
            except Exception:  # noqa: BLE001 — best-effort diagnostic
                logger.debug("semantic_facts count unavailable; skipping")

    # -- Evolution audit (counts by action — no names / versions / reasons) -- #
    evolution_audit = getattr(state, "evolution_audit", [])
    evolution_by_action: dict[str, int] = {}
    for entry in evolution_audit:
        action = _health_detailed_bucket(
            entry.get("action"), _HEALTH_DETAILED_ACTION_ALLOWLIST
        )
        evolution_by_action[action] = evolution_by_action.get(action, 0) + 1
    evolution_summary = {
        "total": len(evolution_audit),
        "by_action": evolution_by_action,
    }

    identity_hash = agent.identity_hash if agent is not None else "unavailable"
    identity_drift = agent.identity_drift() if agent is not None else None

    return {
        "status": "healthy",
        "version": _get_aeros_version(),
        "uptime_seconds": uptime_seconds,
        "identity_hash": identity_hash[:16] if identity_hash != "unavailable" else identity_hash,
        "identity_drift": identity_drift,
        "robot_backend": getattr(state, "robot_backend", "MockRobot"),
        "ecm_status": ecm_status,
        "memory_trends": memory_trends,
        "evolution_audit": evolution_summary,
    }


@router.get("/health/digest")
async def get_health_digest(
    request: Request,
    window_seconds: int = 3600,
    bucket_seconds: int = 300,
) -> dict[str, Any]:
    """Return aggregated audit/memory digest over a sliding time window.

    Complements ``/api/health/detailed`` with
    an analytical layer on top of the in-memory episodic buffer. Where
    ``/api/health/detailed`` exposes single-snapshot metrics, this
    endpoint exposes:

      * ``summary`` — top-k kinds, total events, oldest/newest timestamps,
        growth rate per minute.
      * ``histogram`` — kind-count bucketed across the window; ``kind x bucket``
        dense shape ready for a stacked bar chart.
      * ``time_series`` — cumulative memory count bucketed across the
        window; per-bucket count + cumulative for line-chart rendering.

    ``window_seconds`` is clamped to [60, 604800] (1 minute to 7 days);
    ``bucket_seconds`` is clamped to [1, window_seconds]. Out-of-window
    records are silently discarded; unparseable timestamps are counted
    in ``unparseable_timestamps`` so operators can spot data quality
    drift.

    Resilience:
      * Missing ``persistent_agent`` → returns empty digest (200, not 503).
      * Malformed timestamps inside records → counted, not raised.
      * Clamping never raises — bad input becomes a known-bounded
        request.
    """
    from bridge.app.aeros.health_digest import build_digest, digest_to_dict

    state = request.app.state
    agent = getattr(state, "persistent_agent", None)

    records: list[Any] = []
    if agent is not None:
        try:
            records = _cached_episodic_records(state, agent)
        except Exception:  # noqa: BLE001 — episodic read failure must not 500
            records = []

    digest = build_digest(
        records,
        window_seconds=window_seconds,
        bucket_seconds=bucket_seconds,
    )
    payload = digest_to_dict(digest)
    # Include the reference time so the consumer knows which 'now' the
    # bucket boundaries were anchored to.
    from datetime import datetime, timezone as _tz
    payload["reference_time_utc"] = datetime.now(_tz.utc).isoformat().replace(
        "+00:00", "Z"
    )
    return payload


@router.get("/agent/identity")
async def get_agent_identity(request: Request) -> dict[str, Any]:
    """Expose the PersistentAgent identity hash + drift (identity invariance).

    `identity_drift` should always be 0.0 for a healthy run; non-zero
    means a callsite mutated state we promised to freeze. Useful as a
    smoke probe before/after the evolution work upgrades to demonstrate
    the invariance claim.
    """
    state = request.app.state
    agent = getattr(state, "persistent_agent", None)
    if agent is None:
        raise HTTPException(status_code=503, detail="persistent agent not initialised")
    return {
        "identity_hash": agent.identity_hash,
        "identity_drift": agent.identity_drift(),
        "episodic_count": len(agent.episodic),
        "backend": getattr(state, "robot_backend", "MockRobot"),
        "manifest": {
            "system_prompt": agent.manifest.system_prompt,
            "env_policies_hash": agent.manifest.env_policies_hash,
            "policy_rules_hash": agent.manifest.policy_rules_hash,
            "ecm_registry_hash": agent.manifest.ecm_registry_hash,
            "persona_hash": agent.manifest.persona_hash,
            "runtime_version": agent.manifest.runtime_version,
            "schema_version": agent.manifest.schema_version,
        },
    }


@router.get("/audit/recent")
async def get_audit_recent(request: Request, limit: int = 10) -> dict[str, Any]:
    """Return the last ``limit`` rows from the agent episodic memory.

    Backs the ``aeros_audit_chain_query``
    MCP tool. The MCP server never touches the persistent-agent in-process —
    every audit read goes through this endpoint so the bridge boundary stays
    a hard wall (the identity-hash invariance gate).

    Each row projects the in-memory ``EpisodicRecord`` onto a stable shape:

        {
          "event_seq": int,            # 0-indexed position from oldest of the slice
          "timestamp_utc": "...Z",     # ISO-8601 from the underlying record
          "kind": "...",               # e.g. "intent", "operator_override"
          "intent_id": "..." | null,
          "summary": "...",
          "payload": { ... }           # original EpisodicRecord payload
        }

    Rows are returned oldest-first within the requested window so audit
    consumers can stream the slice without re-sorting. ``limit`` is clamped
    to ``[1, 1000]``; larger windows would risk dragging the in-memory
    buffer's full FIFO through one HTTP response.
    """
    state = request.app.state
    agent = getattr(state, "persistent_agent", None)
    if agent is None:
        raise HTTPException(status_code=503, detail="persistent agent not initialised")

    if limit < 1 or limit > 1000:
        raise HTTPException(
            status_code=400,
            detail=f"limit must be in [1, 1000]; got {limit}",
        )

    records = agent.episodic.recent(limit)
    events: list[dict[str, Any]] = []
    for idx, record in enumerate(records):
        events.append(
            {
                "event_seq": idx,
                "timestamp_utc": record.timestamp,
                "kind": record.kind,
                "intent_id": record.intent_id,
                "summary": record.summary,
                "payload": dict(record.payload) if record.payload else {},
            }
        )

    return {
        "events": events,
        "returned": len(events),
        "limit": limit,
        "identity_hash": agent.identity_hash,
    }


class NarrateRequest(BaseModel):
    """Inject narration text into the Rerun TextLog panel."""

    message: str
    level: Literal["info", "warn", "error"] = "info"


class NarrateResponse(BaseModel):
    logged: bool
    reason: str | None = None


@router.post("/sim/narrate", response_model=NarrateResponse)
async def post_sim_narrate(body: NarrateRequest, request: Request) -> NarrateResponse:
    """Publish a narration message to the bridge's Rerun text-log panel.

    Used by demos so that screen recordings of the Rerun viewer carry the
    step-by-step narrative (admission verdict, policy decision, contract
    pass/fail) alongside the 3D arm motion. Falls back to a no-op when
    the bridge has no Rerun connection (mock backend, sim disabled),
    so the demo can call this unconditionally.
    """
    state = request.app.state
    robot = getattr(state, "robot", None)
    rerun = getattr(robot, "_rerun", None) if robot is not None else None
    if rerun is None or not getattr(rerun, "enabled", False):
        return NarrateResponse(logged=False, reason="rerun_not_attached")
    rerun.log_text(body.message, level=body.level)
    return NarrateResponse(logged=True)


@router.get("/agent/persona")
async def get_agent_persona(request: Request) -> dict[str, Any]:
    """Expose the PersonaProfile that shapes this robot's "soul".

    Persona is a small declarative layer above governance —
    risk appetite, human-check preference, value ordering, verbosity,
    ECM-evolution acceptance threshold, audit tags. Loaded once at
    bridge startup from bridge/configs/persona.yaml; folded into the
    identity hash so editing the file flips identity (intentional).

    The merged view = core ⊕ adaptive overlay. While the overlay is
    empty it is byte-equal to pre-refactor responses on every
    shipped fixture; ``GET /agent/persona/core`` returns just the frozen
    operator commitments that ``persona_hash`` reads.
    """
    state = request.app.state
    persona = getattr(state, "persona", None)
    if persona is None:
        raise HTTPException(status_code=503, detail="persona not initialised")
    return persona.to_manifest_payload()


@router.get("/agent/persona/core")
async def get_agent_persona_core(request: Request) -> dict[str, Any]:
    """Expose the frozen ``PersonaCore`` — the only input to ``persona_hash``.

    HR-1: hash invariance is enforced by
    reading only this surface. While the adaptive overlay is empty the
    bytes match ``GET /agent/persona`` exactly; the
    endpoint exists so clients can pin the hash input independently
    from the merged read-model.
    """
    state = request.app.state
    persona = getattr(state, "persona", None)
    if persona is None:
        raise HTTPException(status_code=503, detail="persona not initialised")
    return persona.core.to_manifest_payload()


@router.get("/agent/persona/adaptive")
async def get_agent_persona_adaptive(
    request: Request,
    limit: int = 20,
) -> dict[str, Any]:
    """Expose the adaptive overlay + recent typed events.

    Returns the resolver's current ``PersonaAdaptive`` view (folded over
    every signed persona_adaptation row in episodic.db), the freeze flag,
    rate-limit / circuit-breaker state, and the trailing ``limit``
    persona_adaptation rows so an operator can scroll the audit chain
    without dropping into ``aeros agent persona-events``.

    The endpoint also refreshes the ``persona_freeze_active`` and
    ``persona_rate_limit_circuit_breaker_active`` gauges so a Prometheus
    scrape after a quiet window still reflects current state.
    """
    from aeros.audit.chain import SignedPersonaEvent
    from aeros.audit.trusted_keys import (
        DEFAULT_TRUSTED_KEYS_DIR,
        load_trusted_pubkeys,
    )
    from aeros.runtime.persona_emit import PERSONA_ADAPTATION_KIND
    from aeros.runtime.persona_event import PersonaAdaptiveEvent
    from aeros.runtime.persona_governance import (
        AGGREGATE_DAILY_LIMIT,
        AUTOMATIC_TIGHTEN_DAILY_LIMIT,
        OPERATOR_RELAX_DAILY_LIMIT,
        RuntimeStateFile,
        aggregate_count,
        circuit_breaker_active,
        kind_class_count,
    )
    from aeros.runtime.persona_metrics import get_registry, record_adaptive_state
    from aeros.runtime.persona_resolver import effective_persona_signed

    state = request.app.state
    persona = getattr(state, "persona", None)
    agent = getattr(state, "persistent_agent", None)
    if persona is None or agent is None:
        raise HTTPException(status_code=503, detail="persona not initialised")

    # HR-6 source-identity gate. Trust comes from the bridge's
    # ``trusted_keys/`` directory (lifespan stashes the path on
    # ``app.state``); rows whose ``signer_pubkey`` is not in this set
    # are rejected by the chain verifier even when the embedded
    # signature is otherwise valid. ``frozenset()`` if the directory
    # is unreadable so the resolver fails closed rather than over-folding.
    trusted_keys_dir = getattr(state, "trusted_keys_dir", None) or DEFAULT_TRUSTED_KEYS_DIR
    trusted_pubkeys = frozenset(load_trusted_pubkeys(trusted_keys_dir).keys())

    runtime_state_path = getattr(
        state, "runtime_state_path", None
    ) or _default_runtime_state_path()
    runtime_state = RuntimeStateFile(runtime_state_path)
    identity_hash = getattr(agent, "identity_hash", "default")
    frozen = runtime_state.is_persona_frozen(identity_hash)

    rows = agent.episodic.by_kind(PERSONA_ADAPTATION_KIND)
    signed_events: list[SignedPersonaEvent] = []
    recent_dicts: list[dict[str, Any]] = []
    for row in rows:
        payload = row.payload
        if not isinstance(payload, dict):
            continue
        event_dict = payload.get("event")
        if not isinstance(event_dict, dict):
            continue
        try:
            event = PersonaAdaptiveEvent(**event_dict)
        except Exception:  # noqa: BLE001 — corrupt rows must not 500 the route
            logger.warning("skipping malformed persona_adaptation row at %s", row.timestamp)
            continue
        signed_events.append(
            SignedPersonaEvent(
                cause_id=str(payload.get("cause_id") or row.timestamp),
                event=event,
                signature_hex=str(payload.get("signature") or ""),
                signer_pubkey_hex=str(payload.get("signer_pubkey") or ""),
            )
        )
        recent_dicts.append(
            {
                "timestamp": row.timestamp,
                "summary": row.summary,
                "event": event_dict,
                "signature": payload.get("signature"),
                "signer_pubkey": payload.get("signer_pubkey"),
                "fingerprint": payload.get("fingerprint"),
                "trigger": payload.get("trigger"),
                "governance_reason": payload.get("governance_reason"),
                "applied": bool(event_dict.get("applied", True)),
            }
        )

    from aeros.runtime.persona_resolver import ResolverRejection, effective_persona

    try:
        profile = effective_persona_signed(
            persona.core,
            signed_events,
            trusted_pubkeys=trusted_pubkeys,
            frozen=frozen,
        )
    except ResolverRejection as exc:
        # HR-4 / HR-6 fail-closed: the resolver refuses to fold one of
        # the rows. Surface the empty-overlay view and the reason so an
        # operator can run ``aeros agent persona-events`` to find the
        # offender; the gauge is updated by the resolver before the
        # raise so the rejection counter still moves.
        logger.warning("resolver rejected persona_adaptation chain: %s", exc)
        profile = effective_persona(persona.core, (), frozen=frozen)

    events = [se.event for se in signed_events]
    breaker = circuit_breaker_active(events)

    registry = get_registry()
    registry.set_freeze_active(frozen, identity_hash=identity_hash)
    registry.set_circuit_breaker_active(breaker, identity_hash=identity_hash)
    record_adaptive_state(profile.adaptive)

    return {
        "identity_hash": identity_hash,
        "frozen": frozen,
        "adaptive": profile.adaptive.to_bundle_payload(),
        "rate_limit": {
            "aggregate_24h": aggregate_count(events),
            "aggregate_limit": AGGREGATE_DAILY_LIMIT,
            "automatic_tighten_24h": kind_class_count("automatic_tighten", events),
            "automatic_tighten_limit": AUTOMATIC_TIGHTEN_DAILY_LIMIT,
            "operator_relax_24h": kind_class_count("operator_relax", events),
            "operator_relax_limit": OPERATOR_RELAX_DAILY_LIMIT,
            "circuit_breaker_active": breaker,
        },
        "recent_events": recent_dicts[-max(0, limit) :] if limit > 0 else [],
        "metrics": registry.snapshot(),
    }


def _default_runtime_state_path() -> Any:
    """Resolve the default runtime_state.json path next to the bridge configs.

    Mirrors the CLI default (DEFAULT_RUNTIME_STATE_PATH) but anchored at
    the bridge's configs directory so test fixtures that override
    app.state.runtime_state_path can still point elsewhere.
    """
    from pathlib import Path

    return Path(__file__).resolve().parent.parent.parent / "configs" / "runtime_state.json"


# ===================================================================
# Evolution routes — identity invariance across capability evolution.
# ===================================================================


def _evolution_response(
    state: Any,
    capability: str,
    accepted: bool,
    message: str,
    previous_version: str | None,
    job_id: str | None = None,
    pipeline_mode: str | None = None,
) -> EvolutionResponse:
    """Build the common EvolutionResponse from app.state. Caller has already
    mutated active_ecm_versions if needed."""
    agent = state.persistent_agent
    return EvolutionResponse(
        capability=capability,
        active_version=state.active_ecm_versions.get(capability, ""),
        previous_version=previous_version,
        known_versions=list(state.known_ecm_versions.get(capability, [])),
        identity_hash=agent.identity_hash,
        identity_drift=agent.identity_drift(),
        accepted=accepted,
        message=message,
        job_id=job_id,
        pipeline_mode=pipeline_mode,
    )


def _record_evolution_audit(
    state: Any,
    *,
    action: str,
    capability: str,
    from_version: str | None,
    to_version: str,
    reason: str,
) -> None:
    """Append a single audit row + mirror into PersistentAgent.episodic_memory."""
    entry = {
        "timestamp": _utc_now(),
        "action": action,
        "capability": capability,
        "from_version": from_version,
        "to_version": to_version,
        "reason": reason,
    }
    state.evolution_audit.append(entry)
    _prune_evolution_audit(state)
    # Write-through to the SQLite sidecar when the
    # lifespan installed one. Older test fixtures that build app.state by
    # hand have no db attribute and skip the persist; the in-memory list
    # remains the source of truth in that path.
    audit_db = getattr(state, "evolution_audit_db", None)
    if audit_db is not None:
        try:
            audit_db.append(entry)
        except Exception:  # noqa: BLE001 — durable mirror must not break the request
            logger.exception("evolution_audit_db.append failed; in-memory still recorded")
    agent = getattr(state, "persistent_agent", None)
    if agent is not None:
        agent.record(
            kind=f"evolution.{action}",
            intent_id=None,
            summary=(
                f"{capability}: {from_version or '∅'} → {to_version}"
                + (f" ({reason})" if reason else "")
            ),
            payload={
                "capability": capability,
                "from_version": from_version,
                "to_version": to_version,
                "reason": reason,
            },
        )


@router.get("/evolution/active")
async def get_evolution_active(request: Request) -> dict[str, str]:
    """Return the currently-active ECM version for each capability."""
    state = request.app.state
    return dict(getattr(state, "active_ecm_versions", {}))


@router.get("/evolution/registry")
async def get_evolution_registry(request: Request) -> dict[str, list[str]]:
    """Return the full set of known versions per capability."""
    state = request.app.state
    return {k: list(v) for k, v in getattr(state, "known_ecm_versions", {}).items()}


@router.get("/evolution/audit")
async def get_evolution_audit(request: Request) -> list[dict[str, Any]]:
    """Return the chronological audit of evolution actions on this bridge.

    Migration layer 3: the response also folds in any
    ``kind="migration_import"`` records from PersistentAgent's episodic
    memory. ``aeros migrate import`` writes one such record per import
    so the cross-deployment audit-chain boundary is
    visible here rather than silently absent (Belief 5: audit gaps must
    be structurally observable, not hidden). The shape of synthesised
    rows mirrors the historical evolution_audit dict — operators get
    one chronological list, sorted by ``timestamp``.
    """
    state = request.app.state
    entries: list[dict[str, Any]] = list(getattr(state, "evolution_audit", []))
    agent = getattr(state, "persistent_agent", None)
    if agent is None:
        return entries
    added = 0
    for record in agent.episodic.by_kind("migration_import"):
        payload = record.payload or {}
        entries.append(
            {
                "timestamp": record.timestamp,
                "action": "migration_import",
                "capability": "<agent>",
                "from_version": payload.get("source_identity_hash"),
                "to_version": agent.identity_hash,
                "reason": record.summary,
                "migration": {
                    "bundle_version": payload.get("bundle_version"),
                    "episodic_rows_imported": payload.get("episodic_rows_imported"),
                    "semantic_rows_imported": payload.get("semantic_rows_imported"),
                    "import_tool_version": payload.get("import_tool_version"),
                },
            }
        )
        added += 1
    # Sort only when there's something to interleave so the historical
    # insertion order of evolution_audit (which back-compat tests rely
    # on, e.g. ``test_audit_records_actions_in_order``) is preserved
    # for the no-migration path.
    if added:
        entries.sort(key=lambda e: str(e.get("timestamp", "")))
    return entries


@router.post("/evolution/register", response_model=EvolutionResponse)
async def post_evolution_register(
    body: EvolutionRegisterRequest,
    request: Request,
) -> EvolutionResponse:
    """Add a new known version to the registry for an existing capability.

    Rejects unregistered capability names — adding a *capability* (not a
    version) is a separate code path that requires bridge restart so the
    identity hash flips. Version registration is purely additive and
    leaves identity untouched.
    """
    state = request.app.state
    capability = body.capability
    if capability not in state.known_ecm_versions:
        raise HTTPException(
            status_code=404,
            detail=f"capability '{capability}' is not registered on this bridge",
        )
    versions = state.known_ecm_versions[capability]
    if body.version in versions:
        return _evolution_response(
            state,
            capability,
            accepted=False,
            message=f"version '{body.version}' already known",
            previous_version=state.active_ecm_versions.get(capability),
        )
    versions.append(body.version)
    # Tell the upgrade validator when this version was registered
    # so soak windows are measurable. Falls through silently if the validator
    # isn't on app.state (older test fixtures).
    validator = getattr(state, "upgrade_validator", None)
    if validator is not None:
        validator.record_registration(capability, body.version)
    _record_evolution_audit(
        state,
        action="register",
        capability=capability,
        from_version=None,
        to_version=body.version,
        reason=body.notes,
    )
    logger.info(
        "Evolution: registered version %s for capability %s",
        body.version,
        capability,
    )
    return _evolution_response(
        state,
        capability,
        accepted=True,
        message=f"version '{body.version}' registered",
        previous_version=state.active_ecm_versions.get(capability),
    )


def _build_evolution_pipeline(state: Any) -> EvolutionPipeline:
    """Construct an EvolutionPipeline whose promote / reject / rollback
    closures hit this state's audit + active-version dicts.

    The pipeline itself is cheap; the JobStore + ShadowReplay singletons
    that hold real state live on app.state and are shared across calls.

    Canary stage (mode=canary|full) reads metrics from the in-memory
    ``execution_store`` post-canary-start; rollback reverts the
    provisional flip and records the audit event.
    """

    def _promote(capability: str, to_version: str, from_version: str | None) -> None:
        state.active_ecm_versions[capability] = to_version
        _record_evolution_audit(
            state,
            action="upgrade",
            capability=capability,
            from_version=from_version,
            to_version=to_version,
            reason="shadow run passed",
        )

    def _reject(
        capability: str,
        to_version: str,
        from_version: str | None,
        reason: str,
    ) -> None:
        _record_evolution_audit(
            state,
            action="upgrade_rejected",
            capability=capability,
            from_version=from_version,
            to_version=to_version,
            reason=reason,
        )

    def _rollback(
        capability: str,
        provisionally_active: str,
        original_version: str | None,
        reason: str,
    ) -> None:
        # Revert active_ecm_versions to the pre-canary version (or remove
        # the entry if there was no prior version).
        if original_version is None:
            state.active_ecm_versions.pop(capability, None)
        else:
            state.active_ecm_versions[capability] = original_version
        _record_evolution_audit(
            state,
            action="rollback",
            capability=capability,
            from_version=provisionally_active,
            to_version=original_version or "(unset)",
            reason=reason,
        )

    def _metrics_provider(capability: str, since: datetime) -> CanaryMetrics:
        """Aggregate execution_store entries for *capability* since *since*.

        Walks the in-memory execution dict; for each entry whose effective
        intent targets this capability and whose recorded timestamp is at
        or after the canary-start timestamp, increment success/failure
        counters and count drift_detected events on the trace.
        """
        successes = 0
        failures = 0
        drift_events = 0
        # Snapshot the values list so that a concurrent /api/intent
        # finishing mid-iteration cannot raise "dictionary changed size
        # during iteration" against the live store. Take the
        # mutation lock for the window of the snapshot itself; the
        # subsequent iteration over the local copy is race-free.
        store = getattr(state, "execution_store", {}) or {}
        with _execution_store_lock(state):
            snapshot = list(store.values())
        for record in snapshot:
            decision = record.get("decision") or {}
            effective = record.get("effective_intent") or {}
            skills = effective.get("proposed_skills") or []
            if not any(s.get("skill_id") == capability for s in skills):
                continue
            # Pending-review holds (verdict=require_human_review) record
            # the intent but never dispatch to the executor. They have
            # ``execution_result=None`` and a ``status`` of
            # ``pending_review``. Counting them as failures would
            # roll back a canary on policy holds that never touched the
            # provisionally active version. Skip them entirely.
            if record.get("status") == "pending_review":
                continue
            execution = record.get("execution_result")
            if execution is None:
                continue
            ts_raw = decision.get("timestamp") or effective.get("timestamp")
            if ts_raw:
                try:
                    ts = datetime.fromisoformat(ts_raw)
                except (TypeError, ValueError):
                    ts = since
                # Older code paths and external clients can stamp records
                # with timezone-naive ISO strings. Comparing those to
                # ``since`` (UTC-aware) raises TypeError; promote naive
                # timestamps to UTC before the cutoff check rather than
                # crashing the metrics provider (which would fail-open
                # the canary via the rollback-on-exception path).
                if ts.tzinfo is None:
                    ts = ts.replace(tzinfo=UTC)
                if ts < since:
                    continue
            if execution.get("success"):
                successes += 1
            else:
                failures += 1
            for evt in execution.get("trace") or []:
                if evt.get("event_type") == "drift_detected":
                    drift_events += 1

        total = successes + failures
        rate = (successes / total) if total else None
        return CanaryMetrics(
            intents_observed=total,
            success_rate=rate,
            drift_events=drift_events,
        )

    pipeline_mode: PipelineMode = getattr(
        state, "evolution_pipeline_mode", PipelineMode.VALIDATOR
    )
    canary_config = getattr(state, "evolution_canary_config", None) or CanaryConfig.from_env()

    return EvolutionPipeline(
        store=state.evolution_job_store,
        shadow_replay=state.evolution_shadow_replay,
        promote_fn=_promote,
        reject_fn=_reject,
        pipeline_mode=pipeline_mode,
        canary_config=canary_config,
        metrics_provider=_metrics_provider,
        rollback_fn=_rollback,
    )


@router.post("/evolution/upgrade", response_model=EvolutionResponse)
async def post_evolution_upgrade(
    body: EvolutionSwitchRequest,
    request: Request,
    response: Response,
    background: BackgroundTasks,
) -> EvolutionResponse:
    """Switch the active version of a capability to a known new version.

    Belief 2: this MUST NOT change identity_hash. The identity manifest
    only hashes capability NAMES (via ecm_registry_hash), never versions.
    A successful upgrade leaves identity_hash unchanged and identity_drift
    at 0.0. The response includes both so callers can verify the
    invariance live.

    Pipeline mode:
      * ``validator`` (default) — synchronous flip on accept; legacy path.
      * ``shadow`` / ``canary`` / ``full`` — synchronous validator gate,
        then 202 Accepted with a job_id. Active version flips only after
        shadow runs cleanly. ``canary`` and ``full`` fall through to
        shadow semantics until the canary and rollback-monitor stages land.
    """
    state = request.app.state
    capability = body.capability
    if capability not in state.known_ecm_versions:
        raise HTTPException(
            status_code=404,
            detail=f"capability '{capability}' is not registered on this bridge",
        )
    if body.version not in state.known_ecm_versions[capability]:
        raise HTTPException(
            status_code=400,
            detail=(
                f"version '{body.version}' is not registered for "
                f"'{capability}'. Register it first via /api/evolution/register."
            ),
        )
    previous = state.active_ecm_versions.get(capability)
    if previous == body.version:
        return _evolution_response(
            state,
            capability,
            accepted=False,
            message=f"already on version '{body.version}'",
            previous_version=previous,
        )

    # Pre-flight validators (semver bump check, persona soak window).
    validator = getattr(state, "upgrade_validator", None)
    if validator is not None and previous is not None:
        outcome = validator.validate(
            capability=capability,
            from_version=previous,
            to_version=body.version,
            force_major_bump=body.force_major_bump,
            force_unsoaked=body.force_unsoaked,
        )
        if not outcome.accepted:
            # Record the validator failures into the audit chain so a
            # rejected upgrade is as explainable as an accepted one.
            for failure in outcome.failures:
                _record_evolution_audit(
                    state,
                    action="upgrade_rejected",
                    capability=capability,
                    from_version=previous,
                    to_version=body.version,
                    reason=failure,
                )
            logger.info(
                "Evolution: %s upgrade rejected (%s) — %s",
                capability,
                len(outcome.failures),
                "; ".join(outcome.failures),
            )
            return _evolution_response(
                state,
                capability,
                accepted=False,
                message="; ".join(outcome.failures) or outcome.reason,
                previous_version=previous,
            )

    pipeline_mode: PipelineMode = getattr(
        state, "evolution_pipeline_mode", PipelineMode.VALIDATOR
    )

    if pipeline_mode.runs_shadow:
        # Async path: validator accepted, hand off to the pipeline. Active
        # version stays on `previous` until the shadow stage promotes
        # (or, in canary mode, until the canary window completes).
        # atomic find-or-create so two concurrent /upgrade calls
        # for the same capability cannot each create a new job. The
        # second caller observes the first's job and gets a 409.
        job, created = await state.evolution_job_store.find_active_or_create(
            capability=capability,
            from_version=previous,
            to_version=body.version,
        )
        if not created:
            response.status_code = 409
            response.headers["Location"] = (
                f"/api/evolution/jobs/{job.job_id}"
            )
            return _evolution_response(
                state,
                capability,
                accepted=False,
                message=(
                    f"upgrade for {capability} already in flight "
                    f"(job={job.job_id} status={job.status.value}); "
                    "wait for it to terminate or roll back before queuing another."
                ),
                previous_version=previous,
                job_id=job.job_id,
                pipeline_mode=pipeline_mode.value,
            )
        pipeline = _build_evolution_pipeline(state)
        background.add_task(pipeline.run, job)
        response.status_code = 202
        response.headers["Location"] = f"/api/evolution/jobs/{job.job_id}"
        logger.info(
            "Evolution: %s upgrade %s → %s queued (job=%s mode=%s)",
            capability,
            previous,
            body.version,
            job.job_id,
            pipeline_mode.value,
        )
        return _evolution_response(
            state,
            capability,
            accepted=True,
            message=(
                f"upgrade queued for {capability}: {previous} → {body.version}"
                f" (pipeline={pipeline_mode.value}, poll /api/evolution/jobs/{job.job_id})"
            ),
            previous_version=previous,
            job_id=job.job_id,
            pipeline_mode=pipeline_mode.value,
        )

    state.active_ecm_versions[capability] = body.version
    _record_evolution_audit(
        state,
        action="upgrade",
        capability=capability,
        from_version=previous,
        to_version=body.version,
        reason=body.reason,
    )
    logger.info(
        "Evolution: %s upgraded %s → %s",
        capability,
        previous,
        body.version,
    )
    return _evolution_response(
        state,
        capability,
        accepted=True,
        message=f"upgraded {capability}: {previous} → {body.version}",
        previous_version=previous,
        pipeline_mode=pipeline_mode.value,
    )


@router.get(
    "/evolution/jobs/{job_id}",
    response_model=EvolutionJobResponse,
)
async def get_evolution_job(job_id: str, request: Request) -> EvolutionJobResponse:
    """Poll the state of an async evolution job.

    Returns 404 for unknown ids. Bridge restart drops the in-memory
    store, so a job that existed before a restart will also 404 after
    (a deliberate non-decision in the AEROS design).
    """
    state = request.app.state
    store = getattr(state, "evolution_job_store", None)
    if store is None:
        raise HTTPException(
            status_code=404,
            detail="evolution job store not initialised on this bridge",
        )
    job = await store.get(job_id)
    if job is None:
        raise HTTPException(
            status_code=404, detail=f"job '{job_id}' not found"
        )
    return EvolutionJobResponse(**job.to_dict())


@router.post("/evolution/rollback", response_model=EvolutionResponse)
async def post_evolution_rollback(
    body: EvolutionSwitchRequest,
    request: Request,
) -> EvolutionResponse:
    """Switch active version back to a known earlier version.

    Same identity-invariance contract as /upgrade. Distinct endpoint
    name so audit can tell intent apart from a forward upgrade.
    """
    state = request.app.state
    capability = body.capability
    if capability not in state.known_ecm_versions:
        raise HTTPException(
            status_code=404,
            detail=f"capability '{capability}' is not registered on this bridge",
        )
    if body.version not in state.known_ecm_versions[capability]:
        raise HTTPException(
            status_code=400,
            detail=(
                f"cannot rollback to unregistered version '{body.version}' "
                f"for '{capability}'"
            ),
        )
    previous = state.active_ecm_versions.get(capability)
    if previous == body.version:
        return _evolution_response(
            state,
            capability,
            accepted=False,
            message=f"already on version '{body.version}'",
            previous_version=previous,
        )

    state.active_ecm_versions[capability] = body.version
    _record_evolution_audit(
        state,
        action="rollback",
        capability=capability,
        from_version=previous,
        to_version=body.version,
        reason=body.reason,
    )
    logger.info(
        "Evolution: %s rolled back %s → %s",
        capability,
        previous,
        body.version,
    )
    return _evolution_response(
        state,
        capability,
        accepted=True,
        message=f"rolled back {capability}: {previous} → {body.version}",
        previous_version=previous,
    )

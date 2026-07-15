"""FastAPI application entry point for the AEROS bridge demo."""

from __future__ import annotations

import asyncio
import logging
import os
import threading
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from datetime import UTC, datetime, timedelta
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import TYPE_CHECKING, Any

from fastapi import FastAPI

from aeros.audit.signer import AuditSigner
from aeros.audit.trusted_keys import (
    DEFAULT_RESIDENT_KEY_PATH,
    DEFAULT_TRUSTED_KEYS_DIR,
    ensure_resident_keypair,
)
from aeros.governance.watcher import ExecutionWatchMonitor
from aeros.providers.adapters.openclaw import OpenClawAdapter
from aeros.runtime.active_dreamer import (
    ActiveDreamer,
    PromptTemplate,
    ReflectionProvider,
)
from aeros.runtime.persistent_agent import (
    IdentityManifest,
    PersistentAgent,
    hash_ecm_registry,
    hash_env_policies,
    hash_persona,
    hash_policy_rules,
)
from aeros.runtime.persona import load_persona
from aeros.runtime.persona_emit import PersonaAdaptationEmitter
from aeros.runtime.reflection_providers import construct_reflection_provider
from aeros.runtime.semantic_consolidator import SemanticConsolidator
from bridge.app.aeros.admission import AdmissionEngine
from bridge.app.aeros.bridge import AEROSBridge
from bridge.app.aeros.contract import ContractChecker
from bridge.app.aeros.env_policy import EnvPolicyRegistry
from bridge.app.aeros.evolution_pipeline import (
    EvolutionJobStore,
    pipeline_mode_from_env,
)
from bridge.app.aeros.evolution_validator import UpgradeValidator
from bridge.app.aeros.executor_bridge import ExecutorBridge
from bridge.app.aeros.policy import PolicyEngine
from bridge.app.aeros.recovery_bridge import RecoveryBridge, RecoveryOrchestrator
from bridge.app.aeros.shadow_replay import ShadowReplay
from bridge.app.aeros.watcher_bridge import WatcherBridge
from bridge.app.api.routes import _persist_recovery_state, router
from bridge.app.ecm.grasp_and_place import GraspAndPlaceECM
from bridge.app.ecm.locate_object import LocateObjectECM
from bridge.app.ecm.manipulation_fold_and_pinch import DumplingECM
from bridge.app.ecm.navigate import NavigateECM
from bridge.app.ecm.vla_pick import VLAPickECM
from bridge.app.ecm.vla_place_bowl import VLAPlaceBowlECM
from bridge.app.ecm.vla_place_plate import VLAPlacePlateECM
from bridge.app.ecm.vla_pour_water import VLAPourWaterECM
from bridge.app.planner.adapter import PlannerAdapter
from bridge.app.planner.mock_openclaw import MockOpenClawPlanner
from bridge.app.store import EvolutionAuditStore, ExecutionStore

if TYPE_CHECKING:
    from aeros.interfaces import Robot

BRIDGE_LOG_FILE = Path(os.environ.get("AEROS_BRIDGE_LOG_FILE", "/tmp/aeros-bridge.log"))
BRIDGE_LOG_MAX_BYTES = 10 * 1024 * 1024
BRIDGE_LOG_BACKUP_COUNT = 3


def _configure_logging() -> None:
    """Send bridge logs to a bounded local file for long-lived workstations.

    When ``AEROS_LOG_FORMAT`` is set to ``json`` (the default), each log line
    is a JSON object with ``timestamp``, ``level``, ``logger``, and ``message``
    fields — plus any structured ``extra`` fields the caller passes. This makes
    downstream log aggregation (OpenShell, Loki, Elasticsearch) trivial.
    """
    root = logging.getLogger()
    root.setLevel(logging.INFO)

    log_path = BRIDGE_LOG_FILE
    log_path.parent.mkdir(parents=True, exist_ok=True)
    target = str(log_path.resolve())

    use_json = os.environ.get("AEROS_LOG_FORMAT", "json").lower() == "json"

    if not any(
        isinstance(handler, RotatingFileHandler) and handler.baseFilename == target
        for handler in root.handlers
    ):
        handler = RotatingFileHandler(
            log_path,
            maxBytes=BRIDGE_LOG_MAX_BYTES,
            backupCount=BRIDGE_LOG_BACKUP_COUNT,
            encoding="utf-8",
        )
        handler.setLevel(logging.INFO)
        if use_json:
            handler.setFormatter(_JsonFormatter())
        else:
            handler.setFormatter(
                logging.Formatter("%(asctime)s %(levelname)s [%(name)s] %(message)s")
            )
        root.addHandler(handler)

    # Uvicorn installs its own loggers before importing the app. Let those
    # records also reach the rotating bridge file while stdout/stderr go to
    # journald under systemd.
    for name in ("uvicorn", "uvicorn.error", "uvicorn.access"):
        logging.getLogger(name).propagate = True


class _JsonFormatter(logging.Formatter):
    """Minimal JSON log formatter — no external dependency required.

    Output shape::

        {"timestamp": "2026-06-12T07:00:00.123Z", "level": "INFO",
         "logger": "bridge.app.main", "message": "bridge ready"}

    Any ``extra`` keys passed to the logger call are merged into the top-level
    object so structured fields (e.g. ``execution_id``) propagate automatically.
    """

    def format(self, record: logging.LogRecord) -> str:
        import json as _json
        from datetime import UTC as _UTC
        from datetime import datetime as _dt

        obj: dict[str, object] = {
            "timestamp": _dt.fromtimestamp(record.created, tz=_UTC).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        # Merge any ``extra`` keys the caller supplied, excluding the
        # standard LogRecord attributes that would clutter the output.
        _RESERVED = set(logging.LogRecord("", 0, "", 0, "", (), None).__dict__)
        for k, v in record.__dict__.items():
            if k not in _RESERVED and k not in obj:
                obj[k] = v
        if record.exc_info and record.exc_info[1] is not None:
            obj["exception"] = self.formatException(record.exc_info)
        return _json.dumps(obj, default=str, ensure_ascii=False)


_configure_logging()
logger = logging.getLogger(__name__)

# Capabilities that AEROS currently supports — must use namespace format to
# match StructuredIntent.requested_capability and ECM capability attributes.
_REGISTERED_CAPABILITIES: list[str] = [
    "perception.locate_object",
    "manipulation.grasp",
    "manipulation.place",
    "manipulation.vla_pick",
    "manipulation.vla_pour_water",
    "manipulation.vla_place_plate",
    "manipulation.vla_place_bowl",
    "navigation.move_to",
    "manipulation.fold_and_pinch",
]


def _build_robot() -> Robot | None:
    """Construct a Robot backend per environment configuration, or None.

    Backend matrix:
      AEROS_ENABLE_SIM=1 + AEROS_ROBOT_BACKEND=franka (default) — sim Franka
      AEROS_ENABLE_SIM=1 + AEROS_ROBOT_BACKEND=go2              — sim Unitree Go2
      AEROS_ENABLE_SIM=1 + AEROS_ROBOT_BACKEND=g1 (alias g1_sim) — sim Unitree G1
        (floating-base locomotion). AEROS_G1_FIXED_BASE=1, or the g1_manip
        alias, instead pins the pelvis and exposes the bimanual low-level
        observe()/apply() manipulation channel.
      AEROS_ROBOT_BACKEND=real_franka                            — real Franka
        via panda-py / libfranka.
      AEROS_ROBOT_BACKEND=franka_real                            — real Franka
        via the upstream ``franka_panda`` ROS 2 driver. AEROS_ENABLE_SIM is
        ignored. AEROS_REAL_FRANKA_NAMESPACE overrides the driver namespace
        (default ``panda``). Operators flipping this switch must have ROS 2
        sourced and the franka_panda driver running.
      AEROS_ROBOT_BACKEND=g1_real                                — real Unitree G1
        via Unitree SDK 2 (unitree_webrtc_connect). AEROS_ENABLE_SIM is
        ignored. AEROS_REAL_G1_IP overrides the on-robot IP (default
        192.168.123.161). Operators flipping this switch must have the
        SDK installed (`pip install aeros[hardware]`) and a G1 reachable.

    For the real_* backends AEROS_ENABLE_SIM is ignored; the constructor
    raises a clear error when the SDK is missing rather than silently
    falling back.

    Other knobs:
      AEROS_SIM_VIEWER_MODE=web|spawn|connect|none — Rerun viewer mode
        for sim backends; ignored on real hardware.

    Returning None keeps the historical mock-ECM behaviour so existing
    tests and headless deploys are unaffected by this code path.
    """
    backend = os.environ.get("AEROS_ROBOT_BACKEND", "").lower()

    if backend == "real_franka":
        return _build_real_franka()
    if backend == "franka_real":
        return _build_franka_real()
    if backend == "g1_real":
        return _build_real_g1()

    if os.environ.get("AEROS_ENABLE_SIM", "").lower() not in ("1", "true", "yes"):
        return None

    try:
        # Lazy-import the heavy MuJoCo / Rerun stack so the bridge process
        # stays cheap when sim is disabled.
        from aeros.sim import (
            SimulatedFrankaRobot,
            SimulatedUnitreeG1Robot,
            SimulatedUnitreeGo2Robot,
        )
    except Exception as exc:  # noqa: BLE001 — surface any import error to the operator
        logger.warning(
            "AEROS_ENABLE_SIM set but aeros.sim could not import (%s); "
            "falling back to mock ECM behavior.",
            exc,
        )
        return None

    mode = os.environ.get("AEROS_SIM_VIEWER_MODE", "web")
    backend = backend or "franka"
    if backend == "go2":
        logger.info("Constructing SimulatedUnitreeGo2Robot (viewer_mode=%s)", mode)
        return SimulatedUnitreeGo2Robot(  # type: ignore[arg-type]
            viewer_mode=mode,
            application_id="aeros-bridge-sim-go2",
        )
    if backend in ("g1", "g1_sim", "g1_manip"):
        # g1 / g1_sim — floating-base locomotion backend (move_to / apply_twist).
        # g1_manip (or g1 + AEROS_G1_FIXED_BASE=1) — fixed-base bimanual
        # manipulation backend exposing the low-level observe()/apply() channel
        # the governed VLA loop drives; the pelvis is pinned so the two arms can
        # work the tabletop without the humanoid toppling.
        fixed_base = backend == "g1_manip" or os.environ.get("AEROS_G1_FIXED_BASE", "").lower() in (
            "1",
            "true",
            "yes",
        )
        logger.info(
            "Constructing SimulatedUnitreeG1Robot (viewer_mode=%s, fixed_base=%s)",
            mode,
            fixed_base,
        )
        return SimulatedUnitreeG1Robot(  # type: ignore[arg-type]
            viewer_mode=mode,
            application_id="aeros-bridge-sim-g1",
            fixed_base=fixed_base,
        )
    if backend not in ("franka", "panda"):
        logger.warning(
            "AEROS_ROBOT_BACKEND='%s' is unrecognised; falling back to franka. "
            "Supported values: franka, go2, g1 (alias g1_sim), g1_manip, "
            "real_franka, g1_real.",
            backend,
        )
    logger.info("Constructing SimulatedFrankaRobot (viewer_mode=%s)", mode)
    return SimulatedFrankaRobot(viewer_mode=mode, application_id="aeros-bridge-sim")  # type: ignore[arg-type]


def _build_real_franka() -> Robot | None:
    """Construct a RealFrankaRobot from env config; None on failure.

    Failure modes (all logged at WARNING and degrade to mock-ECM):
      * SDK missing — operator forgot to install panda-python.
      * Controller unreachable — bad IP or network.

    The bridge's lifespan calls await robot.connect() right after this
    function returns, which is where the connection is actually
    attempted. We construct the wrapper unconditionally so the bridge
    can surface a structured error in the audit chain rather than
    crashing at startup.
    """
    try:
        from aeros.runtime.real_franka import (
            RealFrankaConfig,
            RealFrankaRobot,
        )
    except Exception as exc:  # noqa: BLE001
        logger.warning(
            "AEROS_ROBOT_BACKEND=real_franka but real_franka module import "
            "failed (%s); falling back to mock ECM behaviour.",
            exc,
        )
        return None

    cfg = RealFrankaConfig(
        ip_address=os.environ.get("AEROS_REAL_FRANKA_IP", "172.16.0.2"),
        joint_speed_factor=float(os.environ.get("AEROS_REAL_FRANKA_JOINT_SPEED", "0.1")),
        cartesian_speed_factor=float(os.environ.get("AEROS_REAL_FRANKA_CART_SPEED", "0.1")),
        max_grasp_force_n=float(os.environ.get("AEROS_REAL_FRANKA_MAX_FORCE_N", "50")),
    )
    robot = RealFrankaRobot(config=cfg)
    if not robot.is_sdk_available():
        logger.warning(
            "AEROS_ROBOT_BACKEND=real_franka but panda-py not installed; "
            "falling back to mock ECM behaviour. Install with "
            "`pip install panda-python`."
        )
        return None
    logger.info(
        "Constructing RealFrankaRobot (ip=%s, joint_speed=%.2f, cart_speed=%.2f)",
        cfg.ip_address,
        cfg.joint_speed_factor,
        cfg.cartesian_speed_factor,
    )
    return robot


def _build_franka_real() -> Robot | None:
    """Construct a RealFrankaRobot (ROS 2) from env config; None on failure.

    Failure modes (logged at WARNING and degrade to mock-ECM):
      * ROS 2 missing — operator forgot to source the ROS 2 distro setup.
      * Driver unreachable — namespace wrong or franka_panda driver down.

    The bridge's lifespan calls await robot.connect() right after this
    function returns. Construction itself does not hit ROS 2; network
    failures surface only at connect() time so the bridge can log a
    structured error in the audit chain rather than crashing.
    """
    try:
        from aeros.hardware import RealFrankaConfig, RealFrankaRobot
    except Exception as exc:  # noqa: BLE001
        logger.warning(
            "AEROS_ROBOT_BACKEND=franka_real but aeros.hardware module import "
            "failed (%s); falling back to mock ECM behaviour.",
            exc,
        )
        return None

    cfg = RealFrankaConfig(
        namespace=os.environ.get("AEROS_REAL_FRANKA_NAMESPACE", "panda"),
        joint_speed_factor=float(os.environ.get("AEROS_REAL_FRANKA_JOINT_SPEED", "0.1")),
        cartesian_speed_factor=float(os.environ.get("AEROS_REAL_FRANKA_CART_SPEED", "0.1")),
        max_grasp_force_n=float(os.environ.get("AEROS_REAL_FRANKA_MAX_FORCE_N", "50")),
    )
    logger.info(
        "Constructing RealFrankaRobot via ROS 2 (namespace=%s, joint_speed=%.2f, "
        "cart_speed=%.2f, force_cap=%.0fN)",
        cfg.namespace,
        cfg.joint_speed_factor,
        cfg.cartesian_speed_factor,
        cfg.max_grasp_force_n,
    )
    return RealFrankaRobot(config=cfg)


def _build_real_g1() -> Robot | None:
    """Construct a RealUnitreeG1Robot from env config; None on failure.

    Failure modes (logged at WARNING and degrade to mock-ECM):
      * SDK missing — operator forgot to install ``aeros[hardware]``.
      * Robot unreachable — bad IP or network.

    The bridge's lifespan calls await robot.connect() right after this
    function returns. Construction itself is cheap (no RPC opened);
    network failures surface only at connect() time so the bridge can
    log a structured error in the audit chain rather than crashing.
    """
    try:
        from aeros.hardware import RealUnitreeG1Config, RealUnitreeG1Robot
    except Exception as exc:  # noqa: BLE001
        logger.warning(
            "AEROS_ROBOT_BACKEND=g1_real but aeros.hardware module import "
            "failed (%s); falling back to mock ECM behaviour.",
            exc,
        )
        return None

    cfg = RealUnitreeG1Config(
        ip_address=os.environ.get("AEROS_REAL_G1_IP", "192.168.123.161"),
        connection_mode=os.environ.get("AEROS_REAL_G1_MODE", "ai"),
        max_linear_velocity=float(os.environ.get("AEROS_REAL_G1_MAX_LINEAR", "0.6")),
        max_angular_velocity=float(os.environ.get("AEROS_REAL_G1_MAX_ANGULAR", "0.6")),
        # Deploy-time identity gate: operator pins the validated agent's
        # identity_hash here; the lifespan verifies the live bridge identity
        # against it before any manipulation command can be dispatched. Unset
        # leaves the gate disabled (logged) — fine for sim/bring-up, required
        # for a real deployment.
        expected_identity_hash=os.environ.get("AEROS_REAL_G1_EXPECTED_IDENTITY") or None,
    )
    logger.info(
        "Constructing RealUnitreeG1Robot (ip=%s, mode=%s, max_linear=%.2f, max_angular=%.2f)",
        cfg.ip_address,
        cfg.connection_mode,
        cfg.max_linear_velocity,
        cfg.max_angular_velocity,
    )
    return RealUnitreeG1Robot(config=cfg)


def _build_ecm_registry(
    robot: Robot | None,
    *,
    active_versions: dict[str, str] | None = None,
) -> dict:
    """Build the ECM registry, threading the (optional) robot into each ECM.

    Uses each ECM's own capability attribute(s) as the registry key so that
    the admission engine and executor bridge share the same namespace.

    ``active_versions`` is the live ``state.active_ecm_versions`` dict;
    version-aware ECMs (e.g. ``LocateObjectECM`` with its v1/v2 split)
    read it on every call so a canary's mid-window flip lands
    immediately. Mock backends pass ``None`` to keep the historical
    single-version behaviour.
    """
    registry: dict = {}

    locate_provider = (
        (lambda: active_versions.get(LocateObjectECM.capability, "1.0.0"))
        if active_versions is not None
        else None
    )
    locate = LocateObjectECM(robot=robot, active_version_provider=locate_provider)
    registry[locate.capability] = locate

    place_provider = (
        (lambda: active_versions.get("manipulation.place", "1.0.0"))
        if active_versions is not None
        else None
    )
    grasp = GraspAndPlaceECM(robot=robot, active_version_provider=place_provider)
    for cap in grasp.capabilities:
        registry[cap] = grasp

    nav_provider = (
        (lambda: active_versions.get(NavigateECM.capability, "1.0.0"))
        if active_versions is not None
        else None
    )
    nav = NavigateECM(robot=robot, active_version_provider=nav_provider)
    registry[nav.capability] = nav

    dumpling = DumplingECM(robot=robot)
    for cap in dumpling.capabilities:
        registry[cap] = dumpling

    # Governed VLA-ECMs. The backend (stub / smolvla) is selected via
    # AEROS_VLA_BACKEND, which must be set consistently on BOTH the bridge
    # process (it decides whether RGB frames are captured and sent) and the
    # sidecar process (it runs the selected policy). Swapping the backend
    # leaves the capability name (and thus the agent's identity hash)
    # unchanged.
    vla_backend = os.environ.get("AEROS_VLA_BACKEND", "stub")
    vla_pick = VLAPickECM(robot=robot, backend=vla_backend)
    for cap in vla_pick.capabilities:
        registry[cap] = vla_pick

    # Additional governed VLA-ECMs on the same Franka — each declares its own
    # physical envelope (pouring is the most conservative) but reuses the shared
    # sidecar/loop/robot channel. Backend is shared and, like vla_pick, does not
    # enter the capability identity.
    for vla_ecm in (
        VLAPourWaterECM(robot=robot, backend=vla_backend),
        VLAPlacePlateECM(robot=robot, backend=vla_backend),
        VLAPlaceBowlECM(robot=robot, backend=vla_backend),
    ):
        for cap in vla_ecm.capabilities:
            registry[cap] = vla_ecm

    return registry


# --------------------------------------------------------------------- #
# Active Dreaming background loop + provider boot
# --------------------------------------------------------------------- #


def _construct_dream_provider() -> ReflectionProvider:
    """Build the LLM provider for Active Dreaming based on env.

    Reads ``AEROS_DREAM_PROVIDER`` (default ``noop``):

    * ``noop`` / ``mock`` / empty — deterministic mock provider
      returning an empty events list. Safe default that keeps the
      audit chain warm without LLM traffic.
    * ``openai-compat`` / ``openai`` — calls any OpenAI-compatible
      ``/chat/completions`` endpoint. Reads ``AEROS_LLM_API_KEY``,
      ``AEROS_LLM_BASE_URL`` (default https://api.openai.com/v1),
      ``AEROS_DREAM_MODEL`` (default ``gpt-4o-mini``).
    * ``anthropic`` / ``claude`` — calls Anthropic's
      ``/v1/messages``. Reads ``AEROS_LLM_API_KEY`` +
      ``AEROS_DREAM_ANTHROPIC_MODEL`` (default
      ``claude-haiku-4-5-20251001``).

    Unknown names log a warning and fall back to ``noop`` — a
    misconfigured dreaming env var must not block bridge startup.
    """
    return construct_reflection_provider(os.environ.get("AEROS_DREAM_PROVIDER", "noop"))


async def _active_dream_loop(
    *,
    dreamer: ActiveDreamer,
    identity_hash: str,
    interval_seconds: int,
) -> None:
    """Background sleep+cycle loop for Active Dreaming.

    Sleeps first so the bridge isn't slammed with an LLM call during
    startup. On asyncio.CancelledError (lifespan shutdown), writes the
    shutdown-abort ``dream_cycle_aborted`` cursor row through the dreamer's
    abort path so the audit log records the shutdown-mid-cycle event.
    Re-raises CancelledError after the abort row write so the lifespan
    teardown can finish.
    """
    try:
        while True:
            await asyncio.sleep(interval_seconds)
            try:
                await dreamer.run_cycle(identity_hash)
            except Exception:  # noqa: BLE001 — one cycle failure must not kill the loop
                logger.exception("active dream cycle errored; continuing loop")
    except asyncio.CancelledError:
        try:
            await dreamer.run_cycle_with_abort(identity_hash)
        except Exception:  # noqa: BLE001 — abort write is best-effort
            logger.exception("dream_cycle_aborted write failed during shutdown")
        raise


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    """Initialize all components at startup; clean up on shutdown."""
    logger.info("Initializing AEROS bridge components...")

    import time as _time

    app.state._bridge_started_at = _time.time()

    # In-memory store for execution state: execution_id → state dict.
    # Paired with a threading.Lock so concurrent writers (route
    # handlers) and readers (canary metrics provider, shadow replay) can
    # snapshot atomically without "dictionary changed size during iteration".
    execution_store: dict = {}
    app.state.execution_store = execution_store
    execution_store_lock = threading.Lock()
    app.state.execution_store_lock = execution_store_lock
    # Cap execution_store by FIFO eviction so
    # a long-running bridge does not OOM. Operators tune via env; the
    # SQLite sidecar (below) layers cross-restart durability on top.
    app.state.execution_store_max = int(
        os.environ.get("AEROS_EXECUTION_STORE_MAX_ENTRIES", "10000")
    )
    # Same FIFO discipline for evolution_audit. Natural
    # growth is ~1/day so the cap effectively never trips, but a misbehaving
    # canary that loops upgrade_rejected → rollback could otherwise bloat
    # the in-memory list unboundedly. 10_000 keeps ~27 years of normal
    # traffic; the SQLite sidecar (initialised below) holds the durable
    # record once enabled.
    app.state.evolution_audit_max = int(
        os.environ.get("AEROS_EVOLUTION_AUDIT_MAX_ENTRIES", "10000")
    )
    # Disk retention for the SQLite sidecars is governed by its
    # OWN cap, separate from the in-memory FIFO. Earlier behaviour pruned
    # the durable file to the in-memory cap on every startup, which
    # silently deleted entries already evicted from the dict — i.e. the
    # exact records the trace fallback was meant to preserve. Disk cap
    # defaults to 1_000_000 rows so the file stays bounded and auditable
    # without amputating the durable history.
    app.state.execution_store_db_max = int(
        os.environ.get("AEROS_EXECUTION_STORE_DB_MAX", "1000000")
    )
    app.state.evolution_audit_db_max = int(
        os.environ.get("AEROS_EVOLUTION_AUDIT_DB_MAX", "1000000")
    )

    # SQLite sidecars give the two
    # in-memory stores cross-restart durability. The in-memory FIFO trim
    # bounds memory at ``state.execution_store_max``; the sidecar ensures an
    # entry evicted from the dict (or lost to a process restart) is
    # still queryable from disk via ``state.execution_store_db.get(...)``.
    #
    # Default: ~/.aeros/{executions,evolution_audit}.db. Override the
    # paths individually with AEROS_EXECUTION_STORE_DB /
    # AEROS_EVOLUTION_AUDIT_DB. Set either env var to an explicit empty
    # string to disable that sidecar (used by integration tests that
    # don't want disk I/O); the in-memory store keeps working unchanged.
    exec_db_env = os.environ.get("AEROS_EXECUTION_STORE_DB")
    if exec_db_env is None:
        exec_db_path: Path | None = Path.home() / ".aeros" / "executions.db"
    elif exec_db_env.strip() == "":
        exec_db_path = None
    else:
        exec_db_path = Path(exec_db_env)

    audit_db_env = os.environ.get("AEROS_EVOLUTION_AUDIT_DB")
    if audit_db_env is None:
        audit_db_path: Path | None = Path.home() / ".aeros" / "evolution_audit.db"
    elif audit_db_env.strip() == "":
        audit_db_path = None
    else:
        audit_db_path = Path(audit_db_env)

    if exec_db_path is not None:
        try:
            execution_store_db = ExecutionStore(exec_db_path)
            app.state.execution_store_db = execution_store_db
            # Rehydrate the hot dict from the most-recent rows so trace
            # lookups, canary metrics, and shadow_replay see prior
            # traffic across the restart. Cap the rehydrate at the
            # in-memory FIFO ceiling so the re-warmed dict is at-cap
            # and the next write triggers a clean eviction. :
            # disk retention is governed separately so the older rows
            # that don't fit in the hot dict stay queryable via
            # /trace's SQLite fallback.
            recent_pairs = execution_store_db.recent(app.state.execution_store_max)
            for execution_id, record in recent_pairs:
                execution_store[execution_id] = record
            # prune to the *disk* cap, not the in-memory cap.
            # Pruning to the memory cap silently deletes entries that
            # the trace fallback path is meant to keep visible.
            execution_store_db.prune_to_capacity(app.state.execution_store_db_max)
        except Exception:  # noqa: BLE001 — durable mirror is best-effort
            logger.exception(
                "ExecutionStore init at %s failed; falling back to in-memory only",
                exec_db_path,
            )
            app.state.execution_store_db = None
    else:
        app.state.execution_store_db = None

    if audit_db_path is not None:
        try:
            evolution_audit_db = EvolutionAuditStore(audit_db_path)
            app.state.evolution_audit_db = evolution_audit_db
            # Rehydrate the audit list. evolution_audit grows ~1/day so
            # rehydrating recent(max) is effectively the full chain
            # under the cap; the SQL sidecar holds the unbounded record.
            app.state.evolution_audit = list(
                evolution_audit_db.recent(app.state.evolution_audit_max)
            )
            # same fix as ExecutionStore — disk retention is its
            # own knob so an entry that has aged out of the in-memory
            # list still appears in the durable audit chain.
            evolution_audit_db.prune_to_capacity(app.state.evolution_audit_db_max)
        except Exception:  # noqa: BLE001
            logger.exception(
                "EvolutionAuditStore init at %s failed; falling back to in-memory only",
                audit_db_path,
            )
            app.state.evolution_audit_db = None
    else:
        app.state.evolution_audit_db = None

    planner = MockOpenClawPlanner()
    app.state.planner_adapter = PlannerAdapter(planner)
    app.state.registered_capabilities = _REGISTERED_CAPABILITIES

    env_policies = EnvPolicyRegistry.from_yaml()
    app.state.env_policies = env_policies

    admission = AdmissionEngine(registered_capabilities=_REGISTERED_CAPABILITIES)
    # --demo-rules opts in to the
    # demo_only governance rules under bridge/configs/governance/. The
    # bridge's identity_hash is invariant under this flag (the demo
    # rules live in PolicyEngine._demo_rules, which is not one of the
    # inputs to hash_policy_rules below).
    demo_rules_enabled = os.environ.get("AEROS_DEMO_RULES", "").lower() in (
        "1",
        "true",
        "yes",
    )
    policy = PolicyEngine(env_policies=env_policies, demo_rules=demo_rules_enabled)
    contract = ContractChecker()

    app.state.bridge = AEROSBridge(
        admission=admission,
        policy=policy,
        contract=contract,
    )

    # ECM evolution registry. A simple per-capability map of
    # known + active versions. Each shipped contract JSON declares its
    # contract_version; the registry seeds with that as the active version.
    # /api/evolution/* exposes upgrade / rollback / list. Switching active
    # version does NOT change identity_hash (Belief 2: versions evolve,
    # identity stays frozen — only capability NAME add/remove flips it).
    #
    # Built before _build_ecm_registry so version-aware ECMs (
    # locate_object v1/v2 dispatcher) can capture this dict and resolve
    # the live active version on every execute() call.
    active_versions: dict[str, str] = {}
    known_versions: dict[str, list[str]] = {}
    for cap_name in _REGISTERED_CAPABILITIES:
        # Pull the ContractView for each capability via the ContractChecker
        # The checker has already loaded the JSON manifests, so we don't re-read them.
        view = contract.view(cap_name)
        if view is None:
            continue
        active_versions[cap_name] = view.contract_version
        known_versions[cap_name] = [view.contract_version]

    # Register v1.0.0 as a known fallback for perception.locate_object.
    # The contract JSON ships at 1.1.0 (the v2 superset schema is the
    # default active version). v1.0.0 stays addressable so
    # /api/evolution/upgrade can flip back as a governed rollback when
    # the v2 detector misbehaves outside the in-process PerceptionFallback
    # path.
    _LOCATE_CAP = LocateObjectECM.capability
    if _LOCATE_CAP in known_versions and "1.0.0" not in known_versions[_LOCATE_CAP]:
        known_versions[_LOCATE_CAP].append("1.0.0")

    # Same pattern for manipulation.place. The contract ships at 1.1.0
    # (RRT-Connect superset schema active by default); 1.0.0 (hardcoded
    # carry trajectory) stays addressable as the governed rollback
    # target for the in-process ManipulationPlannerFallback path AND
    # for /api/evolution/rollback.
    _PLACE_CAP = "manipulation.place"
    if _PLACE_CAP in known_versions and "1.0.0" not in known_versions[_PLACE_CAP]:
        known_versions[_PLACE_CAP].append("1.0.0")

    # Same pattern for navigation.move_to. The contract ships at 1.1.0
    # (costmap + A* superset schema active by default); 1.0.0
    # (straight-line translate) stays addressable as the governed
    # rollback target for the in-process NavigationFallback path AND
    # for /api/evolution/rollback.
    _NAV_CAP = NavigateECM.capability
    if _NAV_CAP in known_versions and "1.0.0" not in known_versions[_NAV_CAP]:
        known_versions[_NAV_CAP].append("1.0.0")

    app.state.active_ecm_versions = active_versions
    app.state.known_ecm_versions = known_versions
    # When the SQLite sidecar is enabled (default), the
    # evolution_audit list was already rehydrated upstream; honour that
    # rehydration here rather than blanking it out. Without the sidecar
    # this is a fresh empty list per process — the historical behaviour.
    if not hasattr(app.state, "evolution_audit"):
        app.state.evolution_audit = []

    robot = _build_robot()
    app.state.robot = robot
    # RealFrankaRobot needs an explicit connect() before any move/grasp
    # call. SimulatedFrankaRobot / SimulatedUnitreeGo2Robot don't have
    # this method (mock backends don't either), so the hasattr probe
    # keeps existing backends working unchanged.
    if robot is not None and hasattr(robot, "connect"):
        try:
            await robot.connect()
        except Exception as exc:  # noqa: BLE001 — surface the failure but stay up
            logger.warning(
                "Robot.connect() failed at lifespan start (%s); the bridge "
                "will run with the backend disabled until a successful reconnect.",
                exc,
            )

    ecm_registry = _build_ecm_registry(
        robot=robot,
        active_versions=active_versions,
    )
    # ExecutorBridge constructed below after the persona emitter is built so
    # we can pass it in. Save the registry for that downstream wiring.
    app.state.ecm_registry = ecm_registry
    app.state.watcher_bridge = WatcherBridge(execution_store=execution_store)
    app.state.recovery_bridge = RecoveryBridge()
    # Holds the live L1→L4 escalation state + L4 hard-block latch, keyed on
    # intent_id, and mirrors that state durably into the execution store.
    app.state.recovery_orchestrator = RecoveryOrchestrator(
        app.state.recovery_bridge,
        persist=lambda key, rec: _persist_recovery_state(app.state, key, rec),
    )

    # Native-shape planner adapters for POST /api/intent/{planner_id}.
    # Each entry maps a planner_id to a callable: dict -> StructuredIntent.
    # Add new planners here as their adapters land in src/aeros/providers/adapters/.
    app.state.native_adapters = {
        "openclaw": OpenClawAdapter().from_openclaw_plan,
    }

    # Persona. The "soul" layer above governance: risk appetite,
    # human-check preference, value ordering, verbosity, ECM-evolution
    # acceptance threshold. Loaded from bridge/configs/persona.yaml; absent
    # file → neutral default (PersonaProfile()) which yields a stable hash
    # that distinguishes "no persona" from any explicit persona.
    persona_path = Path(__file__).parent.parent / "configs" / "persona.yaml"
    persona = load_persona(persona_path)
    app.state.persona = persona

    # Pre-flight validator for /api/evolution/upgrade. Reads the
    # persona to decide whether major bumps and unsoaked versions are
    # allowed. The bridge calls .record_registration() on every
    # /api/evolution/register so soak windows are measurable.
    upgrade_validator = UpgradeValidator(persona=persona)
    app.state.upgrade_validator = upgrade_validator

    # Seed soak records for both perception.locate_object versions.
    # 1.1.0 (active default) is recorded "now" — a downgrade to 1.0.0
    # never needs a soak (it's the well-trodden baseline). 1.0.0 is
    # backdated by 2x the persona's min_ecm_soak_days so it's
    # immediately re-promotable without `force_unsoaked=true`.
    _now = datetime.now(UTC)
    upgrade_validator.record_registration(_LOCATE_CAP, "1.1.0", at=_now)
    upgrade_validator.record_registration(
        _LOCATE_CAP,
        "1.0.0",
        at=_now - timedelta(days=max(persona.min_ecm_soak_days, 1) * 2),
    )

    # Same pattern for manipulation.place. v1.1.0 (RRT-Connect active
    # default) is recorded "now"; v1.0.0 (hardcoded carry trajectory) is
    # backdated so a rollback can flip back without `force_unsoaked=true`.
    upgrade_validator.record_registration(_PLACE_CAP, "1.1.0", at=_now)
    upgrade_validator.record_registration(
        _PLACE_CAP,
        "1.0.0",
        at=_now - timedelta(days=max(persona.min_ecm_soak_days, 1) * 2),
    )

    # Same pattern for navigation.move_to. v1.1.0 (costmap + A* active
    # default) is recorded "now"; v1.0.0 (straight-line translate) is
    # backdated so a rollback can flip back without `force_unsoaked=true`.
    upgrade_validator.record_registration(_NAV_CAP, "1.1.0", at=_now)
    upgrade_validator.record_registration(
        _NAV_CAP,
        "1.0.0",
        at=_now - timedelta(days=max(persona.min_ecm_soak_days, 1) * 2),
    )

    # Evolution pipeline mode + job store. Default mode
    # ("validator") preserves the historical sync upgrade path; "shadow"
    # and above route through EvolutionPipeline (validator → shadow →
    # promote). The job store is in-memory; bridge restart drops in-flight
    # jobs (a deliberate non-decision in the AEROS design).
    pipeline_mode = pipeline_mode_from_env()
    app.state.evolution_pipeline_mode = pipeline_mode
    app.state.evolution_job_store = EvolutionJobStore()
    app.state.evolution_shadow_replay = ShadowReplay(
        execution_store=execution_store,
        n_runs=int(os.environ.get("AEROS_EVOLUTION_SHADOW_RUNS", "5")),
        execution_store_lock=execution_store_lock,
    )

    # Persistent agent: freeze a manifest of system_prompt +
    # config hashes at startup so the evolution work can be measured to
    # have Δπ == 0 across runs. ECM *version* changes preserve identity
    # (registry shape unchanged); add/remove of a capability flips it.
    # Persona changes flip identity by design — the robot's
    # "soul" is part of who it is.
    manifest = IdentityManifest(
        system_prompt="aeros-bridge governance v0.5",
        env_policies_hash=hash_env_policies(
            {
                name: {
                    "max_speed_mult": env_policies.get(name).max_speed_mult,
                    "max_force_mult": env_policies.get(name).max_force_mult,
                    "approval_required": env_policies.get(name).approval_required,
                    "max_retries": env_policies.get(name).max_retries,
                    "watcher_sensitivity": env_policies.get(name).watcher_sensitivity,
                    "forbidden_zones": list(env_policies.get(name).forbidden_zones),
                }
                for name in env_policies.names()
            },
        ),
        policy_rules_hash=hash_policy_rules(policy._rules),  # noqa: SLF001 — same package, intentional read
        ecm_registry_hash=hash_ecm_registry(_REGISTERED_CAPABILITIES),
        # HR-1: hash reads only the frozen
        # PersonaCore, never the adaptive overlay. While the overlay
        # is empty the byte sequence is unchanged from the pre-split
        # persona.to_manifest_payload(); the explicit .core access here
        # pins the invariant for when the overlay starts populating.
        persona_hash=hash_persona(persona.core.to_manifest_payload()),
    )
    # Layer 1 episodic persistence. Default to a bridge-
    # local SQLite file under ~/.aeros/; AEROS_EPISODIC_DB overrides the
    # path; an explicit empty value falls back to the historical
    # in-memory list (used by integration tests that don't want disk I/O).
    db_env = os.environ.get("AEROS_EPISODIC_DB")
    if db_env is None:
        episodic_db: Path | None = Path.home() / ".aeros" / "episodic.db"
    elif db_env.strip() == "":
        episodic_db = None
    else:
        episodic_db = Path(db_env)
    app.state.persistent_agent = PersistentAgent(
        manifest,
        episodic_capacity=100_000,
        episodic_db=episodic_db,
    )
    app.state.robot_backend = type(robot).__name__ if robot is not None else "MockRobot"

    # Deploy-time identity gate for real hardware. The manifest is now frozen,
    # so we can confirm the agent being put onto physical metal is the one the
    # operator validated, BEFORE any manipulation command is dispatched. Only
    # the real-G1 backend carries this gate (verify_deploy_identity); sim / mock
    # backends skip it. A latched mismatch is fatal for actuation — we disable
    # the backend so the bridge stays up read-only rather than driving a robot
    # whose identity drifted.
    if robot is not None and hasattr(robot, "verify_deploy_identity"):
        try:
            robot.verify_deploy_identity(app.state.persistent_agent.identity_hash)
        except Exception as exc:  # noqa: BLE001 — surface + degrade, never crash boot
            logger.error(
                "Deploy-time identity verification failed (%s); disabling the robot "
                "backend. The bridge stays up but will not actuate hardware until a "
                "matching identity is deployed.",
                exc,
            )
            if hasattr(robot, "shutdown"):
                try:
                    robot.shutdown()
                except Exception:  # noqa: BLE001
                    logger.debug("robot.shutdown() after identity failure raised", exc_info=True)
            robot = None
            app.state.robot = None
            app.state.robot_backend = "MockRobot"

    # Layer 2 semantic consolidation. Lifespan-
    # driven trigger: one consolidate_if_needed pass at startup, gated on
    # the in-process 6h interval so most restarts are no-ops. The threshold
    # check inside needs_consolidation also fires here when the bridge
    # comes back up after enough activity has piled up.
    # AEROS_CONSOLIDATION_ENABLED=false (or schema-less in-memory episodic)
    # makes this a no-op without creating the semantic_facts table.
    consolidator: SemanticConsolidator | None = None
    layer2_store = app.state.persistent_agent.episodic.store
    if layer2_store is not None:
        consolidator = SemanticConsolidator.from_env(layer2_store)
        if consolidator.enabled:
            agent = app.state.persistent_agent
            identity_hash = agent.identity_hash
            try:
                outcome = consolidator.consolidate_if_needed(identity_hash)
                if outcome is not None:
                    logger.info(
                        "Layer 2 consolidation at startup: %s upserts, %s deletes, %s events (%s)",
                        outcome.facts_upserted,
                        outcome.facts_deleted,
                        outcome.events_emitted,
                        outcome.status,
                    )
            except Exception:  # noqa: BLE001 — must never block startup
                logger.exception("Layer 2 consolidation at startup raised; continuing")
            # Wire the threshold trigger to runtime writes.
            # Each PersistentAgent.record() now invokes the cheap
            # `needs_consolidation()` predicate; when it returns True
            # (≥ threshold unconsolidated rows OR ≥ 6h since last run)
            # the consolidator runs synchronously inside the hook. The
            # closure binds identity_hash by value so a future manifest
            # swap would not retarget the hook silently.
            consolidator_local = consolidator

            def _post_record_hook(ih: str = identity_hash) -> None:
                consolidator_local.consolidate_if_needed(ih)

            agent.attach_post_record_hook(_post_record_hook)
    app.state.semantic_consolidator = consolidator

    # Persona auto-emit hooks. Construct the
    # PersonaAdaptationEmitter so the live skill-failure / emergency_stop /
    # runtime_safety advisory paths produce signed persona_adaptation rows
    # without operator intervention. Disabled when AEROS_PERSONA_EMIT=0 (the
    # bench harness flips this off if it interferes; the failing path stays
    # in the trace either way). Resident key path defaults to
    # ~/.aeros/keys/export_signing.key (same key Layer 3 export signs with);
    # tests override via AEROS_AUDIT_KEY_PATH + AEROS_TRUSTED_KEYS_DIR so a
    # test run never touches the host's persistent key.
    app.state.persona_emitter = None
    # Trusted-keys dir is published on app.state regardless of whether
    # auto-emit is enabled, so the /api/agent/persona/adaptive route can
    # gate the chain verifier on signer trust (HR-6) even when this
    # bridge isn't itself emitting (e.g. read-only replicas).
    trusted_dir_env = os.environ.get("AEROS_TRUSTED_KEYS_DIR")
    app.state.trusted_keys_dir = (
        Path(trusted_dir_env).expanduser() if trusted_dir_env else DEFAULT_TRUSTED_KEYS_DIR
    )
    if os.environ.get("AEROS_PERSONA_EMIT", "1") != "0":
        try:
            key_path_env = os.environ.get("AEROS_AUDIT_KEY_PATH")
            signing_key_path = (
                Path(key_path_env).expanduser() if key_path_env else DEFAULT_RESIDENT_KEY_PATH
            )
            priv_bytes, pub_bytes = ensure_resident_keypair(
                signing_key_path,
                trusted_keys_dir=app.state.trusted_keys_dir,
                auto_generate=True,
            )
            app.state.persona_emitter = PersonaAdaptationEmitter(
                app.state.persistent_agent,
                AuditSigner(
                    private_key_bytes=priv_bytes,
                    public_key_bytes=pub_bytes,
                ),
                persona_core=persona.core,
            )
            logger.info(
                "Persona auto-emit wired (key=%s fingerprint=%s)",
                signing_key_path,
                app.state.persona_emitter.signer.fingerprint,
            )
        except Exception:  # noqa: BLE001 — auto-emit is observability, not control
            logger.exception("Persona auto-emit setup failed; continuing without auto-emit")
            app.state.persona_emitter = None

    # ExecutorBridge depends on the emitter for skill failure / runtime safety
    # advisory wiring. Construct it last so the registry is wired with both
    # the robot reference and the (possibly None) emitter.
    # Stateful runtime watchers (stuck-action / anomalous-force). One monitor
    # lives for the process; the executor resets it at every intent boundary so
    # per-episode state never leaks across intents. Thresholds are conservative
    # backstops — the boundary reset, not aggressive detection, is the point.
    app.state.execution_watch_monitor = ExecutionWatchMonitor()
    app.state.executor_bridge = ExecutorBridge(
        ecm_registry=app.state.ecm_registry,
        robot=robot,
        persona_emitter=app.state.persona_emitter,
        watch_monitor=app.state.execution_watch_monitor,
    )

    # Active Dreaming. Periodic offline LLM
    # reflection that proposes tighten-direction adaptation events from
    # recent failures + semantic facts + adaptive state. Disabled by
    # default (v0.14.0 ships behind a flag); operators enable by setting
    # AEROS_ACTIVE_DREAM=1. The dreamer's read+write set excludes every
    # IdentityManifest input by design, so toggling it on/off cannot
    # flip identity_hash (RFC v1 §6, tests/runtime/test_active_dreamer.py
    # ::test_identity_hash_invariant_across_100_cycles).
    app.state.active_dreamer = None
    app.state.active_dreamer_task = None
    if (
        os.environ.get("AEROS_ACTIVE_DREAM", "0") == "1"
        and app.state.persona_emitter is not None
        and app.state.persistent_agent.episodic.store is not None
    ):
        try:
            prompt_path = (
                Path(__file__).resolve().parent.parent
                / "configs"
                / "prompts"
                / "active_dreaming.txt"
            )
            provider = _construct_dream_provider()
            # Closure-wired current_state_fn: snapshot the persona-
            # adaptive view the resolver would produce right now. The
            # dreamer reads this dict (gets serialised into the LLM
            # prompt) but never writes to it — identity_hash is safe
            # because nothing under PersonaAdaptive enters the manifest
            # (HR-1: only PersonaCore is hashed).
            emitter_for_state = app.state.persona_emitter
            persona_core_for_state = persona.core

            def _dream_current_state_fn(_ih: str) -> dict[str, Any]:
                from aeros.runtime.persona_resolver import effective_persona

                prior_events = emitter_for_state._load_prior_events()
                profile = effective_persona(persona_core_for_state, prior_events)
                return {
                    "risk_appetite": str(profile.core.risk_appetite),
                    "risk_appetite_actual": profile.adaptive.risk_appetite_actual,
                    "skill_confidence": dict(profile.adaptive.skill_confidence),
                    "human_check_threshold": dict(profile.adaptive.human_check_threshold),
                    "applied_event_count": sum(1 for e in prior_events if e.applied),
                }

            app.state.active_dreamer = ActiveDreamer(
                episodic_store=app.state.persistent_agent.episodic.store,
                provider=provider,
                prompt_template=PromptTemplate.load(prompt_path),
                emitter=app.state.persona_emitter,
                current_state_fn=_dream_current_state_fn,
            )
            interval_seconds = int(os.environ.get("AEROS_DREAM_INTERVAL_SECONDS", "86400"))
            app.state.active_dreamer_task = asyncio.create_task(
                _active_dream_loop(
                    dreamer=app.state.active_dreamer,
                    identity_hash=app.state.persistent_agent.identity_hash,
                    interval_seconds=interval_seconds,
                ),
                name="active_dream_loop",
            )
            logger.info(
                "Active dreaming wired (interval=%ds provider=%s prompt_hash=%s)",
                interval_seconds,
                type(provider).__name__,
                app.state.active_dreamer.prompt_content_hash[:12],
            )
        except Exception:  # noqa: BLE001 — active dreaming is observability, not control
            logger.exception("Active dreaming setup failed; continuing without it")
            app.state.active_dreamer = None
            app.state.active_dreamer_task = None

    logger.info("AEROS bridge ready. Registered capabilities: %s", _REGISTERED_CAPABILITIES)
    logger.info("ECM registry: %s", list(ecm_registry.keys()))
    logger.info("Native adapters: %s", list(app.state.native_adapters.keys()))
    logger.info(
        "Environments: %s (default=%s)",
        env_policies.names(),
        env_policies.default_environment,
    )
    logger.info(
        "Robot backend: %s",
        app.state.robot_backend
        if robot is not None
        else "mock (set AEROS_ENABLE_SIM=1 to enable sim)",
    )
    logger.info("Identity hash: %s", app.state.persistent_agent.identity_hash[:16])

    # Health self-probe — exercise the three /api/health* endpoints
    # in-process at startup and stash the result on app.state. Failures
    # here must never block startup: a misbehaving health handler would
    # otherwise take the bridge down on boot.
    from bridge.app.aeros.health_self_probe import (
        log_probe_summary,
        run_health_self_probe,
    )

    try:
        probe_report = await run_health_self_probe(app)
        log_probe_summary(probe_report)
    except Exception:  # noqa: BLE001 — startup must continue past probe failure
        logger.exception("Health self-probe raised unexpectedly; continuing startup")

    yield
    # Cancel the dream loop FIRST so its abort path gets
    # to write the dream_cycle_aborted cursor row through a still-open
    # episodic store. Cancelling after agent.close would race with the
    # SQLite teardown and lose the abort marker.
    dream_task = getattr(app.state, "active_dreamer_task", None)
    if dream_task is not None and not dream_task.done():
        dream_task.cancel()
        try:
            await dream_task
        except asyncio.CancelledError:
            pass
        except Exception:  # noqa: BLE001 — never let dream teardown block shutdown
            logger.exception("active_dreamer_task teardown raised; continuing")

    # Emergency-stop trace event — captures the moment the bridge
    # shuts down, regardless of whether the cause was SIGTERM (systemd
    # restart), Ctrl-C, or `make bridge-down`. The audit chain extends
    # past the last intent so a postmortem can see "what was the bridge
    # doing when it went away".
    agent = getattr(app.state, "persistent_agent", None)
    episode_count = len(agent.episodic) if agent is not None else 0
    backend_name = type(robot).__name__ if robot is not None else "mock"
    if agent is not None:
        try:
            agent.record(
                kind="emergency_stop",
                intent_id=None,
                summary="bridge shutdown",
                payload={
                    "trigger": "lifespan_exit",
                    "active_backend": backend_name,
                    "episodic_count_at_stop": episode_count,
                },
            )
        except Exception:  # noqa: BLE001 — never let audit emission block shutdown
            logger.exception("failed to record shutdown emergency_stop event")

    # The same shutdown signal feeds the typed-event surface so an
    # operator scrolling persona_adaptation rows sees the bridge exit as a
    # high-severity drift_event. Failure here must not block
    # teardown either.
    persona_emitter = getattr(app.state, "persona_emitter", None)
    if persona_emitter is not None:
        try:
            persona_emitter.record_emergency_stop(reason="lifespan_exit")
        except Exception:  # noqa: BLE001
            logger.exception("failed to auto-emit persona_adaptation drift_event on shutdown")
    # Structured log line so the audit shows up in /tmp/aeros-bridge.log even
    # though the in-memory episodic_memory is gc'd with the process. Operators
    # grep this with: grep 'emergency_stop' /tmp/aeros-bridge.log
    logger.warning(
        "emergency_stop trigger=lifespan_exit backend=%s episodic_count=%d",
        backend_name,
        episode_count,
    )

    if agent is not None:
        try:
            agent.close()
        except Exception:  # noqa: BLE001 — never let the SQLite close block teardown
            logger.exception("PersistentAgent.close() raised; continuing teardown")

    # Close the bridge-private SQLite sidecars so the
    # process exits without dangling write-ahead-log handles.
    for db_attr in ("execution_store_db", "evolution_audit_db"):
        db = getattr(app.state, db_attr, None)
        if db is None:
            continue
        try:
            db.close()
        except Exception:  # noqa: BLE001
            logger.exception("%s.close() raised; continuing teardown", db_attr)

    if robot is not None and hasattr(robot, "shutdown"):
        try:
            robot.shutdown()
        except Exception:  # noqa: BLE001
            logger.exception("robot.shutdown() raised; continuing teardown")
    logger.info("AEROS bridge shutting down.")


app = FastAPI(
    title="AEROS Bridge API",
    version="0.1.0",
    description="Bridge between external planners and the AEROS robot execution layer.",
    lifespan=lifespan,
)

app.include_router(router, prefix="/api")

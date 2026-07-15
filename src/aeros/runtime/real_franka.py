"""Real Franka manipulator backend via panda-py / libfranka.

Mirrors :class:`SimulatedFrankaRobot`'s public surface so the bridge
swaps between sim and real arms by changing one env var
(``AEROS_ROBOT_BACKEND=real_franka``) without touching governance code.

What this module *does*:

* Exposes a :class:`RealFrankaRobot` implementing the :class:`Robot` ABC.
  Each ``move_to`` / ``grasp`` / ``release`` call dispatches to a
  panda-py handle (high-level Python wrapper around libfranka).
* Lazy-imports ``panda_py`` so the module loads cleanly on workstations
  without the SDK or without a real arm attached. The constructor
  raises a clear :class:`HardwareSDKMissingError` when an operator
  asks for the real backend without the SDK present.
* Injects a configurable safety envelope (force limit, velocity
  scaling, EE workspace bounds) so a poorly tuned planner cannot
  command motions outside the safety contract the bridge enforced
  upstream. The envelope is enforced *here* even if the upstream
  policy missed something — defense in depth.
* Surfaces SDK errors as :class:`MoveResult(success=False)` /
  :class:`GraspResult(success=False)` rather than raising — the
  bridge's audit chain expects structured outcomes.

What this module *does not* do (yet):

* Calibrate the EE pose offset between flange and a real gripper /
  tool. A real deployment overrides ``ee_offset_xyz`` in
  :class:`RealFrankaConfig`.
* Run the realtime control loop itself. ``panda_py.MotionGenerator``
  schedules trajectories; we hand it Cartesian targets and wait. Real
  customers will likely want to plug their own planner here.
* Implement object-name → grasp-pose lookup. ``grasp(target)`` only
  closes the gripper; perception → pose resolution lives upstream
  (the bridge's ``perception.locate_object`` skill).
* Coordinate with safety controllers (force-torque feedback, collision
  detection) beyond what panda-py exposes. A real deployment composes
  this backend with `aeros.governance.runtime_safety` for that.

Activation:

::

    AEROS_ROBOT_BACKEND=real_franka  AEROS_REAL_FRANKA_IP=10.0.0.2
    systemctl --user restart aeros-bridge.service

The bridge calls :meth:`connect` once at lifespan start, :meth:`stop`
at shutdown.
"""

from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass, field
from typing import Any

from aeros.interfaces import (
    GraspResult,
    JointStates,
    MoveResult,
    Position,
    ReleaseResult,
    Robot,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Lazy panda-py import — kept in module-level try/except so the class is
# always importable even without panda_py / libfranka installed. Tests
# inject a mock module via ``aeros.runtime.real_franka._panda_py = mock``
# without needing the real SDK.
# ---------------------------------------------------------------------------

_panda_py: Any = None
_libfranka: Any = None
_PANDA_PY_AVAILABLE = False
try:  # pragma: no cover — exercised only on real-hardware boxes
    import panda_py as _panda_py_imported
    from panda_py import libfranka as _libfranka_imported

    _panda_py = _panda_py_imported
    _libfranka = _libfranka_imported
    _PANDA_PY_AVAILABLE = True
except ImportError:
    pass


# ---------------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------------


class HardwareSDKMissingError(RuntimeError):
    """Raised when an operator asks for the real backend without panda-py."""


class HardwareConnectionError(RuntimeError):
    """Raised when ``connect`` cannot reach the arm at the configured IP."""


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class WorkspaceBounds:
    """Cartesian envelope the manipulator is allowed to enter.

    Defaults match a standard Franka tabletop workspace; deployments
    override per-robot.
    """

    x_min: float = 0.20
    x_max: float = 0.85
    y_min: float = -0.50
    y_max: float = 0.50
    z_min: float = 0.05
    z_max: float = 0.85

    def contains(self, pos: Position) -> bool:
        return (
            self.x_min <= pos.x <= self.x_max
            and self.y_min <= pos.y <= self.y_max
            and self.z_min <= pos.z <= self.z_max
        )


@dataclass(frozen=True)
class RealFrankaConfig:
    """Operator-facing settings for the real Franka backend.

    All fields are read once at constructor time; mutating the bridge
    config requires a service restart.
    """

    ip_address: str = "172.16.0.2"
    joint_speed_factor: float = 0.1  # 10% of nominal — conservative default
    cartesian_speed_factor: float = 0.1
    max_grasp_force_n: float = 50.0  # mirrors PolicyEngine sim_relaxed cap
    grasp_target_width_m: float = 0.04
    grasp_speed_m_s: float = 0.1
    move_timeout_s: float = 8.0
    workspace: WorkspaceBounds = field(default_factory=WorkspaceBounds)
    ee_offset_xyz: tuple[float, float, float] = (0.0, 0.0, 0.0)


# ---------------------------------------------------------------------------
# RealFrankaRobot
# ---------------------------------------------------------------------------


class RealFrankaRobot(Robot):
    """Real Franka Panda backend driven by panda-py / libfranka.

    The class is structured as an async wrapper around blocking SDK
    calls. Each public method runs the SDK action on a thread (so the
    asyncio event loop keeps spinning) and assembles a structured
    result for the bridge.

    The ``_panda`` / ``_gripper`` handles are typed as ``Any`` because
    panda_py's stub coverage is partial and we don't want type-import
    churn in production code.
    """

    def __init__(
        self,
        *,
        config: RealFrankaConfig | None = None,
        panda_py_module: Any = None,
        libfranka_module: Any = None,
    ) -> None:
        """Construct the backend.

        ``panda_py_module`` / ``libfranka_module`` exist as test seams —
        production callers rely on the lazy module-level imports. When
        either parameter is supplied the corresponding global is
        bypassed entirely so a mock SDK can drive the unit tests.
        """
        self._config = config or RealFrankaConfig()
        self._panda_py_mod = panda_py_module if panda_py_module is not None else _panda_py
        self._libfranka_mod = libfranka_module if libfranka_module is not None else _libfranka
        self._panda: Any = None
        self._gripper: Any = None
        self._held_object: str | None = None
        self._healthy: bool = False
        self._last_error: str | None = None

    # ----- lifecycle ----- #

    def is_sdk_available(self) -> bool:
        """Return True when both panda-py and libfranka are importable."""
        return self._panda_py_mod is not None and self._libfranka_mod is not None

    async def connect(self) -> None:
        """Open the panda-py handle + gripper. Idempotent across retries.

        Failures raise :class:`HardwareConnectionError` rather than
        leaving the backend in a half-connected state; the bridge's
        lifespan code is expected to surface the failure as an audit
        event and refuse to enter ``execute`` mode.
        """
        if not self.is_sdk_available():
            raise HardwareSDKMissingError(
                "panda_py / libfranka not installed; cannot drive a real Franka. "
                "Install with `pip install panda-python` plus a libfranka build "
                "matching your controller firmware."
            )

        if self._panda is not None:
            return  # already connected

        cfg = self._config

        def _open() -> tuple[Any, Any]:
            panda = self._panda_py_mod.Panda(cfg.ip_address)
            gripper = self._libfranka_mod.Gripper(cfg.ip_address)
            return panda, gripper

        try:
            self._panda, self._gripper = await asyncio.to_thread(_open)
        except Exception as exc:  # noqa: BLE001 — surface any SDK error
            self._healthy = False
            self._last_error = str(exc)
            raise HardwareConnectionError(
                f"panda-py could not reach {cfg.ip_address}: {exc}"
            ) from exc

        self._healthy = True
        logger.info(
            "RealFrankaRobot connected to %s (joint_speed=%.2f, force_cap=%.0fN)",
            cfg.ip_address,
            cfg.joint_speed_factor,
            cfg.max_grasp_force_n,
        )

    # ----- Robot ABC ----- #

    async def move_to(self, position: Position) -> MoveResult:
        """Cartesian move to *position*, capped by the workspace envelope."""
        cfg = self._config

        if not self._ensure_connected():
            return MoveResult(
                success=False,
                actual_position=Position(),
                duration=0.0,
            )

        if not cfg.workspace.contains(position):
            self._last_error = f"target {position} outside workspace bounds {cfg.workspace}"
            logger.warning("RealFrankaRobot move_to refused: %s", self._last_error)
            return MoveResult(
                success=False,
                actual_position=await self.get_position(),
                duration=0.0,
            )

        target_xyz = (
            position.x + cfg.ee_offset_xyz[0],
            position.y + cfg.ee_offset_xyz[1],
            position.z + cfg.ee_offset_xyz[2],
        )

        def _go() -> tuple[bool, float]:
            wall_start = time.monotonic()
            self._panda.move_to_pose(
                position=target_xyz,
                speed_factor=cfg.cartesian_speed_factor,
            )
            return True, time.monotonic() - wall_start

        try:
            ok, duration = await asyncio.to_thread(_go)
        except Exception as exc:  # noqa: BLE001 — bound to SDK error surface
            self._last_error = str(exc)
            self._healthy = False
            logger.exception("RealFrankaRobot move_to crashed")
            return MoveResult(
                success=False,
                actual_position=await self.get_position(),
                duration=0.0,
            )

        actual = await self.get_position()
        return MoveResult(success=ok, actual_position=actual, duration=duration)

    async def grasp(self, target: str) -> GraspResult:
        """Close the gripper at the configured target width + force cap."""
        cfg = self._config

        if not self._ensure_connected():
            return GraspResult(success=False, force_applied=0.0, object_id=None)

        def _close() -> bool:
            return bool(
                self._gripper.grasp(
                    width=cfg.grasp_target_width_m,
                    speed=cfg.grasp_speed_m_s,
                    force=cfg.max_grasp_force_n,
                )
            )

        try:
            ok = await asyncio.to_thread(_close)
        except Exception as exc:  # noqa: BLE001
            self._last_error = str(exc)
            self._healthy = False
            logger.exception("RealFrankaRobot grasp crashed")
            return GraspResult(success=False, force_applied=0.0, object_id=None)

        if ok:
            self._held_object = target
        return GraspResult(
            success=ok,
            force_applied=cfg.max_grasp_force_n if ok else 0.0,
            object_id=target if ok else None,
        )

    async def release(self) -> ReleaseResult:
        """Open the gripper to its homing width."""
        if not self._ensure_connected():
            return ReleaseResult(success=False)

        def _open() -> bool:
            self._gripper.move(width=0.08, speed=self._config.grasp_speed_m_s)
            return True

        try:
            ok = await asyncio.to_thread(_open)
        except Exception as exc:  # noqa: BLE001
            self._last_error = str(exc)
            self._healthy = False
            logger.exception("RealFrankaRobot release crashed")
            return ReleaseResult(success=False)

        self._held_object = None
        return ReleaseResult(success=ok)

    async def get_joint_states(self) -> JointStates:
        if not self._ensure_connected():
            return JointStates(names=(), positions=())

        def _read() -> tuple[tuple[str, ...], tuple[float, ...]]:
            joints = self._panda.get_state().q
            names = tuple(f"joint{i + 1}" for i in range(len(joints)))
            return names, tuple(float(q) for q in joints)

        try:
            names, positions = await asyncio.to_thread(_read)
        except Exception as exc:  # noqa: BLE001
            self._last_error = str(exc)
            return JointStates(names=(), positions=())

        return JointStates(names=names, positions=positions)

    async def get_position(self) -> Position:
        if not self._ensure_connected():
            return Position()

        def _read() -> tuple[float, float, float]:
            xyz = self._panda.get_position()
            return float(xyz[0]), float(xyz[1]), float(xyz[2])

        try:
            x, y, z = await asyncio.to_thread(_read)
        except Exception as exc:  # noqa: BLE001
            self._last_error = str(exc)
            return Position()

        return Position(x=x, y=y, z=z)

    async def stop(self) -> None:
        """Halt motion immediately. Best-effort — surfaces errors via log."""
        if self._panda is None:
            return

        def _stop() -> None:
            try:
                self._panda.stop()
            except Exception as exc:  # noqa: BLE001
                logger.warning("panda.stop() raised: %s", exc)

        await asyncio.to_thread(_stop)

    async def is_healthy(self) -> bool:
        if not self._ensure_connected():
            return False

        def _check() -> bool:
            try:
                state = self._panda.get_state()
            except Exception:  # noqa: BLE001
                return False
            return not bool(getattr(state, "current_errors", None))

        try:
            return await asyncio.to_thread(_check)
        except Exception:  # noqa: BLE001
            return False

    # ----- diagnostics ----- #

    @property
    def last_error(self) -> str | None:
        return self._last_error

    def _ensure_connected(self) -> bool:
        if self._panda is None:
            self._last_error = "RealFrankaRobot not connected; call await robot.connect() first"
            return False
        return True

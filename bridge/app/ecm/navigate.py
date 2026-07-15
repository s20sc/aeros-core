"""ECM for the navigation.move_to capability — v1 + v2.

The bridge dispatches a single ``NavigateECM`` instance per capability,
but two versions live behind it:

* **v1** (``_NavigateV1``) — the historical placeholder that translates
  the robot in a straight line via ``robot.move_to(Position(x, y, z))``.
  Always loaded; serves as the governed fallback when v2 raises
  :class:`aeros.navigation.NavigationFallback`.

* **v2** (``_NavigateV2``) — costmap + A* obstacle-aware path planning
  via :mod:`aeros.navigation`. Lazy-initialised on the first request
  that arrives while v2 is active so a sim deploy that never flips
  the active version pays no startup cost.

The active version is read on every call from a callable supplied at
construction (typically ``lambda: state.active_ecm_versions["navigation.move_to"]``).
v2 dispatch is gated by a strict semver check — any ``>= 1.1.0``
parses as v2; ``1.0.x`` and unparseable strings keep the v1 path.
v2 failures downgrade to v1 and stamp ``fallback=true`` + a stable
``fallback_reason`` on the response.

Different morphologies handle navigation differently:

  Manipulator (Franka): EE moves to the given pose
  Locomotor (Go2):      base walks to the given xy (z is informational)
  Mock:                 returns the historical fixture so governance tests
                        keep working without a backend
"""

from __future__ import annotations

import asyncio
import logging
import threading
import time
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

from packaging.version import InvalidVersion, Version

from aeros.navigation import NavigationFallback

if TYPE_CHECKING:
    from aeros.interfaces import Robot
    from aeros.providers.types import ProposedSkill

logger = logging.getLogger(__name__)


# v2 introduction is the 1.0.0 → 1.1.0 minor bump (balanced
# persona admits a soaked minor bump without force_*). Any version
# >= 1.1.0 routes to v2; 1.0.x stays on the placeholder. Unparseable
# versions fail closed to v1 — better to keep the working straight-line
# walk than to crash a real-planner path on a typo.
_V2_MIN_VERSION = Version("1.1.0")

# Per-call planning budget. Design target: hot < 200 ms; the 1 s ceiling
# below is a 5× safety margin so cold-load on first call still fits
# under contract `timeout_seconds=60`.
_PLAN_TIMEOUT_S = 1.0
_PLAN_MAX_ITERATIONS = 20000

# Default costmap resolution (5 cm/cell) and bounds (10 m × 10 m
# centred on origin) — covers the Go2 sim workshop with ample margin
# at 40 000 cells, A* runs in ~10 ms. Callers can override
# via world_state["map_bounds"] / world_state["map_resolution_m"].
_DEFAULT_BOUNDS_XY = (-5.0, -5.0, 5.0, 5.0)
_DEFAULT_RESOLUTION_M = 0.05
# Inflation radius — Go2 rotation diameter ~0.4 m, half = 0.2 m. Keeps
# the planned path that distance from any obstacle.
_DEFAULT_INFLATION_M = 0.20


def _is_v2(active: str) -> bool:
    try:
        return Version(active) >= _V2_MIN_VERSION
    except InvalidVersion:
        logger.warning(
            "navigation.move_to: active version %r is not a valid semver — "
            "falling back to v1",
            active,
        )
        return False


def _v1_default_version() -> str:
    """Default active-version provider when the bridge wires none."""
    return "1.0.0"


class NavigateECM:
    """Version-aware dispatcher for ``navigation.move_to``.

    Parameters:
      robot: optional Robot ABC backend. ``None`` keeps the historical
        mock-ECM behaviour for governance-only tests.
      active_version_provider: callable returning the currently-active
        ECM version string (e.g. ``lambda: state.active_ecm_versions[
        'navigation.move_to']``). Resolved on each ``execute`` call so
        canary mid-window flips take effect immediately. Defaults to
        ``"1.0.0"`` (v1 only).
    """

    capability = "navigation.move_to"

    def __init__(
        self,
        robot: "Robot | None" = None,
        *,
        active_version_provider: Callable[[], str] | None = None,
    ) -> None:
        self._robot = robot
        self._active_version: Callable[[], str] = (
            active_version_provider or _v1_default_version
        )
        self._v1 = _NavigateV1(robot=robot)
        self._v2: _NavigateV2 | None = None  # lazy
        self._g1_policy: _NavigateG1Policy | None = None  # lazy

    async def execute(
        self,
        *,
        skill: "ProposedSkill",
        world_state: dict[str, Any],
    ) -> dict[str, Any]:
        """Dispatch to v1 or v2 per the active version.

        v2 failures (``NavigationFallback``) downgrade to v1 and stamp
        ``fallback=true`` plus ``fallback_reason`` on the result.

        The G1 humanoid backend with a learned ONNX locomotion policy
        takes a dedicated path that bypasses both v1
        (kinematic teleport, no leg motion) and v2 (costmap + A*,
        which assumes ``robot.move_to`` is the fundamental step). The
        G1 path translates the requested target into a Twist command
        and steps the policy under MuJoCo's control callback for the
        bounded duration. The result schema is a strict superset of
        v1 / v2 so downstream skills that already parse v1 output
        keep working.
        """
        if world_state.get("inject_failure"):
            raise RuntimeError("Navigation failure injected")

        if self._robot is None:
            # Mock path — historical behavior, governance-only tests.
            await asyncio.sleep(0.08)
            return {"arrived": True, "position_error_m": 0.03}

        if self._robot_has_locomotion_policy():
            return await self._get_g1_policy().execute(
                skill=skill, world_state=world_state,
            )

        active = self._active_version()
        if not _is_v2(active):
            return await self._v1.execute(skill=skill, world_state=world_state)

        v2 = self._get_v2()
        try:
            return await v2.execute(skill=skill, world_state=world_state)
        except NavigationFallback as exc:
            logger.warning(
                "navigation.move_to v2 fallback (reason=%s detail=%s); routing to v1",
                exc.reason,
                exc.detail,
            )
            result = await self._v1.execute(skill=skill, world_state=world_state)
            result["fallback"] = True
            result["fallback_reason"] = exc.reason
            return result

    def _robot_has_locomotion_policy(self) -> bool:
        """True iff the bound backend exposes ``apply_twist`` and
        the policy was loaded at construction.

        Duck-typed rather than ``isinstance`` so the dispatcher does
        not import the sim backend module — keeping the bridge
        startable in a sim-extras-not-installed deployment.
        """
        return (
            hasattr(self._robot, "apply_twist")
            and bool(getattr(self._robot, "has_policy", False))
        )

    def _get_v2(self) -> "_NavigateV2":
        if self._v2 is None:
            self._v2 = _NavigateV2(robot=self._robot)
        return self._v2

    def _get_g1_policy(self) -> "_NavigateG1Policy":
        if self._g1_policy is None:
            self._g1_policy = _NavigateG1Policy(robot=self._robot)
        return self._g1_policy


class _NavigateV1:
    """Historical straight-line translate via ``robot.move_to``.

    Stays as the governed fallback. The schema returned here is the
    minimum set v2 must preserve verbatim.
    """

    def __init__(self, robot: "Robot | None" = None) -> None:
        self._robot = robot

    async def execute(
        self,
        *,
        skill: "ProposedSkill",
        world_state: dict[str, Any],  # noqa: ARG002 — reserved for parity with v2
    ) -> dict[str, Any]:
        # _NavigateV1 is never invoked with robot=None — the dispatcher
        # short-circuits the mock path before reaching here.
        assert self._robot is not None

        # Pull (x, y, z) from skill.parameters. Use current pose for
        # missing axes so e.g. "walk to x=1" doesn't accidentally
        # teleport to z=0.
        from aeros.interfaces import Position

        params = skill.parameters or {}
        current = await self._robot.get_position()
        try:
            x = float(params.get("x", current.x))
            y = float(params.get("y", current.y))
            z = float(params.get("z", current.z))
        except (TypeError, ValueError) as exc:
            return {"arrived": False, "reason": f"invalid params: {exc}"}

        target = Position(x=x, y=y, z=z)
        result = await self._robot.move_to(target)

        # Position error is the Cartesian distance between the
        # requested target and the actual final position — a real
        # signal now, not 0.03.
        actual = result.actual_position
        err = (
            (actual.x - target.x) ** 2
            + (actual.y - target.y) ** 2
            + (actual.z - target.z) ** 2
        ) ** 0.5

        return {
            "arrived": bool(result.success),
            "position_error_m": round(err, 4),
            "duration_s": round(result.duration, 3),
            "target": [x, y, z],
            "actual": [actual.x, actual.y, actual.z],
        }


class _NavigateG1Policy:
    """Translate ``navigation.move_to`` into a Twist + duration on a
    backend with a learned ONNX bipedal locomotion policy (G1).

    The dispatcher (``NavigateECM``) routes here when the backend
    exposes ``apply_twist`` and ``has_policy`` is True — i.e. the G1
    sim backend with a loaded policy. The policy
    consumes a body-frame Twist ``(vx, vy, vyaw)`` plus a duration
    in seconds and returns when the time budget is spent; the
    pelvis pose at exit is read for the result. Unlike v1's
    kinematic teleport this path produces actual leg motion under
    the policy's gait controller; unlike v2 it skips the costmap +
    A* layer because the policy is itself the locomotion controller
    (no waypoint sequencing) and bipedal foot-placement collision
    avoidance is the policy's concern, not the planner's.

    Yaw alignment toward the target is left to a follow-on. Today
    the policy is invoked with ``vyaw=0``; this is sufficient for
    the workshop scene's pick-and-place demo, which keeps the robot
    facing forward across the run.
    """

    # Policy command magnitude. The bundled weights were trained
    # with ``|vx|, |vy| ≲ 1`` m/s; we send 0.5 m/s so the gait stays
    # comfortably inside the trained band. A future enhancement
    # could scale this with the requested target distance.
    _DEFAULT_LINEAR_SPEED_MS = 0.5

    # Per-call duration cap. The policy was trained on continuous
    # commands but in our 1.5–2.0 s rollout window from the home
    # pose it accumulates drift past 2 s (per the locomotion
    # measurement). For longer goals we slice the trajectory into
    # successive segments inside the same execute() call so each
    # apply_twist invocation stays within the stable band.
    _PER_SEGMENT_SECONDS = 1.5

    def __init__(self, robot: Any) -> None:
        self._robot = robot

    async def execute(
        self,
        *,
        skill: "ProposedSkill",
        world_state: dict[str, Any],  # noqa: ARG002 — reserved for parity with v2
    ) -> dict[str, Any]:
        from aeros.interfaces import Position

        params = skill.parameters or {}
        current = await self._robot.get_position()
        try:
            x = float(params.get("x", current.x))
            y = float(params.get("y", current.y))
            z = float(params.get("z", current.z))
        except (TypeError, ValueError) as exc:
            return {"arrived": False, "reason": f"invalid params: {exc}"}

        target = Position(x=x, y=y, z=z)

        # Body-frame Twist. We ignore z (the bipedal policy keeps the
        # pelvis at standing height) and align vyaw=0 (yaw alignment
        # is a follow-on; today the workshop scene faces forward).
        delta_x = target.x - current.x
        delta_y = target.y - current.y
        distance_xy = (delta_x * delta_x + delta_y * delta_y) ** 0.5

        if distance_xy < 1e-3:
            actual = await self._robot.get_position()
            return {
                "arrived": True,
                "position_error_m": 0.0,
                "duration_s": 0.0,
                "target": [x, y, z],
                "actual": [actual.x, actual.y, actual.z],
                "policy": "g1_onnx_locomotion",
            }

        speed = self._DEFAULT_LINEAR_SPEED_MS
        unit_x = delta_x / distance_xy
        unit_y = delta_y / distance_xy
        total_seconds = distance_xy / speed

        # Slice into 1.5 s segments to stay inside the policy's
        # demonstrated stability envelope. Each segment re-aims at
        # the (now-closer) target, so a small drift inside one
        # segment self-corrects on the next.
        wall_t0 = time.monotonic()
        remaining = total_seconds
        while remaining > 1e-3:
            segment = min(self._PER_SEGMENT_SECONDS, remaining)
            current_pose = await self._robot.get_position()
            seg_dx = target.x - current_pose.x
            seg_dy = target.y - current_pose.y
            seg_norm = (seg_dx * seg_dx + seg_dy * seg_dy) ** 0.5
            if seg_norm < 1e-3:
                break
            seg_unit_x = seg_dx / seg_norm
            seg_unit_y = seg_dy / seg_norm
            await self._robot.apply_twist(
                vx=seg_unit_x * speed,
                vy=seg_unit_y * speed,
                vyaw=0.0,
                duration_s=segment,
            )
            remaining -= segment

        actual = await self._robot.get_position()
        err = (
            (actual.x - target.x) ** 2
            + (actual.y - target.y) ** 2
            + (actual.z - target.z) ** 2
        ) ** 0.5
        elapsed = time.monotonic() - wall_t0

        return {
            "arrived": err < 0.10,  # 10 cm tolerance — looser than v1's 5 cm,
                                     # the policy's gait phase yields larger
                                     # natural settle than a kinematic teleport.
            "position_error_m": round(err, 4),
            "duration_s": round(elapsed, 3),
            "target": [x, y, z],
            "actual": [actual.x, actual.y, actual.z],
            "policy": "g1_onnx_locomotion",
            "linear_speed_ms": speed,
            "segments": int(total_seconds / self._PER_SEGMENT_SECONDS) + 1,
        }


class _NavigateV2:
    """Costmap + A* obstacle-aware path planner over the workshop floor.

    Bound to the active sim backend's ``_rt`` (the live MuJoCo handle)
    for obstacle introspection. Builds a 2-D occupancy grid from the
    static MJCF geoms plus any runtime obstacles supplied via
    ``world_state["obstacles"]``, runs A* in (x, y) world frame, then
    walks the planned path waypoint-by-waypoint via
    ``robot.move_to(Position(x, y, z=current_z))``.

    Per the RFC, every infrastructure failure raises
    :class:`NavigationFallback` with a stable reason string; the
    dispatcher (``NavigateECM``) catches and downgrades to v1,
    stamping ``fallback=true`` + ``fallback_reason`` on the v1 result.
    """

    def __init__(self, robot: "Robot") -> None:
        self._robot = robot
        self._planner: Any | None = None  # AStarPlanner (lazy)
        # : the A* planner reuses internal numpy buffers across calls;
        # concurrent execute() invocations corrupt the open/closed sets.
        # Per-instance threading.Lock serialises the plan call inside the
        # to_thread worker. Cost is sequencing v2 inference under load,
        # acceptable trade-off vs. per-call planner recreate (~10 ms).
        self._inference_lock = threading.Lock()

    async def execute(
        self,
        *,
        skill: "ProposedSkill",
        world_state: dict[str, Any],
    ) -> dict[str, Any]:
        # 1. Probe robot capabilities. v2 needs an _rt MuJoCo handle to
        #    introspect static obstacles; runtime obstacles via
        #    world_state["obstacles"] are also acceptable (a future
        #    real-hardware path may have no _rt but a SLAM-derived
        #    obstacle list instead).
        runtime_obstacles = list(world_state.get("obstacles") or [])
        has_rt = hasattr(self._robot, "_rt")
        if not has_rt and not runtime_obstacles:
            raise NavigationFallback(
                "no_costmap_source",
                "robot has no _rt MuJoCo handle and no runtime obstacles supplied",
            )

        from aeros.interfaces import Position

        params = skill.parameters or {}
        current = await self._robot.get_position()
        try:
            x = float(params.get("x", current.x))
            y = float(params.get("y", current.y))
            z = float(params.get("z", current.z))
        except (TypeError, ValueError) as exc:
            # Param-parse failure is not a planner failure — the v2
            # path cannot recover from a malformed request, so we
            # surface the same shape as v1 instead of routing to
            # fallback.
            return {"arrived": False, "reason": f"invalid params: {exc}"}

        start_xy = (current.x, current.y)
        goal_xy = (x, y)

        bounds_xy = tuple(world_state.get("map_bounds") or _DEFAULT_BOUNDS_XY)
        resolution_m = float(
            world_state.get("map_resolution_m") or _DEFAULT_RESOLUTION_M,
        )
        inflation_radius_m = float(
            world_state["map_inflation_m"]
            if "map_inflation_m" in world_state
            else _DEFAULT_INFLATION_M,
        )

        # 2. Build costmap. MuJoCo introspection + runtime obstacles.
        try:
            costmap_obstacles = await asyncio.to_thread(
                _collect_obstacles,
                rt=getattr(self._robot, "_rt", None),
                runtime_obstacles=runtime_obstacles,
            )
        except NavigationFallback:
            raise
        except Exception as exc:  # noqa: BLE001
            raise NavigationFallback(
                "costmap_build_failed", f"{type(exc).__name__}: {exc}",
            ) from exc

        from aeros.navigation import Costmap

        try:
            costmap = await asyncio.to_thread(
                Costmap.from_obstacles,
                costmap_obstacles,
                bounds_xy=bounds_xy,
                resolution_m=resolution_m,
                inflation_radius_m=inflation_radius_m,
            )
        except Exception as exc:  # noqa: BLE001
            raise NavigationFallback(
                "costmap_build_failed", f"{type(exc).__name__}: {exc}",
            ) from exc

        obstacles_considered = len(costmap_obstacles)

        # 3. Plan.
        planner = self._get_planner()
        plan_result = await asyncio.to_thread(
            self._plan_locked,
            planner,
            costmap,
            start_xy,
            goal_xy,
        )

        from aeros.navigation import PlanningStatus

        if plan_result.status != PlanningStatus.SUCCESS:
            reason_map = {
                PlanningStatus.TIMEOUT: "planner_timeout",
                PlanningStatus.NO_SOLUTION: "no_path",
                PlanningStatus.START_IN_OBSTACLE: "start_in_obstacle",
                PlanningStatus.GOAL_IN_OBSTACLE: "goal_in_obstacle",
                PlanningStatus.GOAL_OUT_OF_BOUNDS: "goal_out_of_bounds",
                PlanningStatus.INVALID_INPUT: "no_path",
            }
            raise NavigationFallback(
                reason_map.get(plan_result.status, "no_path"),
                plan_result.message,
            )

        # 4. Execute waypoint-by-waypoint. Each waypoint is a planar
        #    (x, y); we keep the requested z for every move (or fall
        #    back to current z for the locomotor case).
        target_z = z
        path = plan_result.path
        last_move = None
        last_actual = current
        total_duration_s = 0.0
        for wx, wy in path:
            waypoint = Position(x=float(wx), y=float(wy), z=target_z)
            move_result = await self._robot.move_to(waypoint)
            last_move = move_result
            last_actual = move_result.actual_position
            total_duration_s += float(move_result.duration)
            if not move_result.success:
                raise NavigationFallback(
                    "execution_failed",
                    f"waypoint ({wx:.3f}, {wy:.3f}) move_to returned success=False",
                )

        # 5. Compose v1-superset response. position_error_m is the same
        #    Cartesian residual v1 reports (target vs actual), but
        #    measured against the requested goal (not the last waypoint
        #    — they're equal but we keep it explicit).
        if last_move is None:
            raise NavigationFallback(
                "no_path", "planner returned an empty path",
            )

        err = (
            (last_actual.x - x) ** 2
            + (last_actual.y - y) ** 2
            + (last_actual.z - z) ** 2
        ) ** 0.5

        return {
            # v1 fields — verbatim shape.
            "arrived": bool(last_move.success),
            "position_error_m": round(err, 4),
            "duration_s": round(total_duration_s, 3),
            "target": [x, y, z],
            "actual": [last_actual.x, last_actual.y, last_actual.z],
            # v2 additions.
            "path_length": int(len(path)),
            "path_distance_m": float(plan_result.path_distance_m),
            "obstacles_considered": int(obstacles_considered),
            "planning_time_ms": float(plan_result.planning_time_s * 1000.0),
            "replans": 0,
            "planner": {"name": planner.name, "version": planner.version},
            "fallback": False,
            "fallback_reason": None,
        }

    def _get_planner(self) -> Any:
        if self._planner is None:
            from aeros.navigation import AStarPlanner

            self._planner = AStarPlanner()
        return self._planner

    def _plan_locked(
        self,
        planner: Any,
        costmap: Any,
        start_xy: tuple[float, float],
        goal_xy: tuple[float, float],
    ) -> Any:
        """Run the planner under the per-instance lock."""
        with self._inference_lock:
            return planner.plan(
                costmap=costmap,
                start_xy=start_xy,
                goal_xy=goal_xy,
                timeout_s=_PLAN_TIMEOUT_S,
                max_iterations=_PLAN_MAX_ITERATIONS,
            )


def _collect_obstacles(
    *,
    rt: Any,
    runtime_obstacles: list,
) -> list:
    """Combine static (MuJoCo introspection) + runtime obstacles into one list.

    Synchronous; called via :func:`asyncio.to_thread` so a heavy
    introspection pass doesn't block the event loop. Raises
    :class:`NavigationFallback` for missing-deps / scene-mismatch
    conditions (the dispatcher re-raises them through the v1 fallback
    path).

    : ``obstacles_from_mujoco`` reads ``rt.data.geom_xpos`` from this
    worker thread; the main thread's ``rt.step()`` mutates that same
    array. Acquire ``rt._lock`` for the introspection so the snapshot is
    consistent with whatever step boundary the main thread sits at.
    """
    obstacles: list = list(runtime_obstacles)
    if rt is not None:
        try:
            from aeros.navigation.mujoco_source import obstacles_from_mujoco

            rt_lock = getattr(rt, "_lock", None)
            if rt_lock is not None:
                with rt_lock:
                    obstacles.extend(obstacles_from_mujoco(rt))
            else:
                obstacles.extend(obstacles_from_mujoco(rt))
        except ImportError as exc:
            # MuJoCo not installed — treat as no static source. If the
            # caller has runtime obstacles, the planner can still run.
            if not runtime_obstacles:
                raise NavigationFallback(
                    "missing_dependency",
                    f"mujoco unavailable: {exc}",
                ) from exc
        except RuntimeError as exc:
            # Stub / partial runtime — scene_mismatch.
            raise NavigationFallback(
                "scene_mismatch", str(exc),
            ) from exc
    return obstacles

"""ECM for manipulation.grasp and manipulation.place capabilities.

The grasp branch is unchanged: it dispatches gripper closure to the
robot backend (or the historical mock when ``robot is None``).

The place branch is **version-aware**:

* **v1** (``_PlaceV1``) — the historical hardcoded carry trajectory
  (lift → translate → descend → release with constant clearance
  heights). Always loaded; serves as the governed fallback when v2
  raises :class:`aeros.manipulation.ManipulationPlannerFallback`.

* **v2** (``_PlaceV2``) — RRT-Connect motion planner over the
  Franka's joint configuration space, bound to
  ``SimulatedFrankaRobot._rt`` for collision checking. Lazy-built
  on the first place request that arrives while v2 is active so a
  bridge that never flips the active version pays no startup cost.

The active version is read on every call from a callable supplied
at construction (typically ``lambda:
state.active_ecm_versions["manipulation.place"]``). v2 dispatch is
gated by a strict semver check — any ``>= 1.1.0`` parses as v2;
``1.0.x`` and unparseable strings keep the v1 path. v2 failures
downgrade to v1 and stamp ``fallback=true`` + a stable
``fallback_reason`` on the response.

The grasp branch ignores the version provider — v2 only
attaches to ``manipulation.place``.
"""

from __future__ import annotations

import asyncio
import logging
import threading
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

from packaging.version import InvalidVersion, Version

# Only the lightweight :class:`ManipulationPlannerFallback` exception is
# imported eagerly — it has no numpy / scipy / mujoco dependency, so
# the dispatcher's ``except`` clause is wireable in a bare-bones
# ``[bridge,mcp,providers]`` install. The numpy + planner imports
# (which pull numpy at top-level via ``aeros.manipulation.planner``)
# are deferred to ``_PlaceV2.execute``.
from aeros.manipulation import ManipulationPlannerFallback

if TYPE_CHECKING:
    import numpy as np
    from numpy.typing import NDArray

    from aeros.interfaces import Robot
    from aeros.manipulation import PlanningStatus, RRTConnectPlanner
    from aeros.providers.types import ProposedSkill

logger = logging.getLogger(__name__)


# v2 introduction is the 1.0.0 → 1.1.0 minor bump (a balanced
# persona admits a soaked minor bump without force_*). Any version
# >= 1.1.0 routes to v2; 1.0.x stays on the hardcoded carry. Unparseable
# versions fail closed to v1 — better to keep the working carry than to
# crash a real-planner path on a typo.
_PLACE_V2_MIN_VERSION = Version("1.1.0")

# Franka arm DOF count (excludes the two finger joints).
_ARM_DOF_COUNT = 7
# EE body name in the workshop scene; matches the constant in
# src/aeros/sim/franka_robot.py and the body the IK solver steers.
_EE_BODY_NAME = "hand"
# Per-call planning budget. The AEROS design budgets hot calls < 200 ms; the 2 s ceiling
# below is a generous safety margin so cold-load on first call still
# fits under contract `timeout_seconds=25`.
_PLAN_TIMEOUT_S = 2.0
_PLAN_MAX_ITERATIONS = 5000


def _is_place_v2(active: str) -> bool:
    try:
        return Version(active) >= _PLACE_V2_MIN_VERSION
    except InvalidVersion:
        logger.warning(
            "manipulation.place: active version %r is not a valid semver — "
            "falling back to v1",
            active,
        )
        return False


def _default_v1_version() -> str:
    return "1.0.0"


class GraspAndPlaceECM:
    """Dispatches grasp / place skills, optionally to a real Robot backend.

    The place branch is version-aware; the grasp branch
    is single-version.

    Parameters:
      robot: optional Robot ABC backend. ``None`` keeps the historical
        mock-ECM behaviour for governance-only tests.
      active_version_provider: callable returning the currently-active
        ``manipulation.place`` version string. Resolved on each
        ``execute`` call so canary mid-window flips take effect
        immediately. Defaults to ``"1.0.0"`` (v1 only).
    """

    capabilities = ["manipulation.grasp", "manipulation.place"]

    def __init__(
        self,
        robot: "Robot | None" = None,
        *,
        active_version_provider: Callable[[], str] | None = None,
    ) -> None:
        self._robot = robot
        self._active_version: Callable[[], str] = (
            active_version_provider or _default_v1_version
        )
        self._place_v1 = _PlaceV1(robot=robot)
        self._place_v2: _PlaceV2 | None = None  # lazy

    async def execute(
        self,
        *,
        skill: "ProposedSkill",
        world_state: dict[str, Any],
    ) -> dict[str, Any]:
        if world_state.get("inject_failure"):
            raise RuntimeError("Grasp failed: object slipped")

        if self._robot is None:
            # Mock path — historical behavior, governance-only tests.
            await asyncio.sleep(0.1)
            return {"success": True, "grasp_force_n": 5.2}

        if skill.skill_id == "manipulation.grasp":
            params = skill.parameters or {}
            target = str(params.get("object", "unknown"))
            result = await self._robot.grasp(target)
            return {
                "success": result.success,
                "grasp_force_n": float(result.force_applied),
                "object_id": result.object_id,
            }

        # manipulation.place — v1/v2 dispatcher.
        active = self._active_version()
        if not _is_place_v2(active):
            return await self._place_v1.execute(skill=skill, world_state=world_state)

        v2 = self._get_place_v2()
        try:
            return await v2.execute(skill=skill, world_state=world_state)
        except ManipulationPlannerFallback as exc:
            logger.warning(
                "manipulation.place v2 fallback (reason=%s detail=%s); routing to v1",
                exc.reason,
                exc.detail,
            )
            result = await self._place_v1.execute(skill=skill, world_state=world_state)
            result["fallback"] = True
            result["fallback_reason"] = exc.reason
            return result

    def _get_place_v2(self) -> "_PlaceV2":
        if self._place_v2 is None:
            self._place_v2 = _PlaceV2(robot=self._robot)
        return self._place_v2


class _PlaceV1:
    """Historical hardcoded carry trajectory (lift → translate → descend → release).

    Stays as the governed fallback. The schema returned here is the
    minimum set v2 must preserve verbatim.
    """

    def __init__(self, robot: "Robot | None" = None) -> None:
        self._robot = robot

    async def execute(
        self,
        *,
        skill: "ProposedSkill",
        world_state: dict[str, Any],
    ) -> dict[str, Any]:
        # _PlaceV1 is never invoked with robot=None — the dispatcher
        # short-circuits the mock path before reaching here.
        assert self._robot is not None
        params = skill.parameters or {}
        target_xyz = (
            float(params.get("place_x", 0.5)),
            float(params.get("place_y", 0.0)),
            float(params.get("place_z", 0.4)),
        )
        carry_z = float(params.get("carry_z", max(target_xyz[2] + 0.13, 0.45)))
        from aeros.interfaces import Position

        current = await self._robot.get_position()

        # 1. lift straight up so the gripper clears the cup's previous spot.
        lift = await self._robot.move_to(
            Position(x=current.x, y=current.y, z=carry_z),
        )
        # 2. translate laterally at carry height.
        translate = await self._robot.move_to(
            Position(x=target_xyz[0], y=target_xyz[1], z=carry_z),
        )
        # 3. descend to the place pose.
        place_pose = Position(x=target_xyz[0], y=target_xyz[1], z=target_xyz[2])
        descend = await self._robot.move_to(place_pose)
        place_held_object_at = getattr(self._robot, "place_held_object_at", None)
        if callable(place_held_object_at):
            place_held_object_at(place_pose)
        # 4. open the gripper.
        release = await self._robot.release()

        # Lift + translate must converge crisply (gripper is carrying); the
        # final descend is allowed to accept the IK's residual since the
        # object only needs to land near the place pose, not at sub-cm
        # tolerance. Release must succeed; if the gripper jams open the
        # placement is still partial.
        success = lift.success and translate.success and release.success
        return {
            "success": success,
            "actual_xyz": (
                descend.actual_position.x,
                descend.actual_position.y,
                descend.actual_position.z,
            ),
            "carry_z": carry_z,
            "lift_success": lift.success,
            "translate_success": translate.success,
            "descend_success": descend.success,
            "released": release.success,
        }


class _PlaceV2:
    """RRT-Connect motion planner over the Franka's joint configuration space.

    Bound to ``SimulatedFrankaRobot._rt`` (the live MuJoCo handle) for
    collision checking; uses ``solve_position_ik`` to convert the
    place pose to a goal qpos; produces a joint path that the robot
    executes via ``move_along_joint_path``. The held-cup placement
    (``place_held_object_at``) and gripper release mirror v1 so the
    workshop sim ends in the same scene state on success.

    Per the RFC, every infrastructure failure raises
    :class:`ManipulationPlannerFallback` with a stable reason string;
    the dispatcher (``GraspAndPlaceECM``) catches and downgrades to
    v1, stamping ``fallback=true`` + ``fallback_reason`` on the v1
    result.
    """

    def __init__(self, robot: "Robot") -> None:
        self._robot = robot
        self._planner: "RRTConnectPlanner | None" = None
        self._checker: Any | None = None  # MuJoCoCollisionChecker (lazy)
        # planner + collision checker are shared singletons. The RRT
        # tree, scratch MjData inside the checker, and per-axis numpy work
        # buffers are not safe to call from concurrent threads. A
        # per-instance threading.Lock around the planner/checker call sites
        # serialises v2 inference; cold-construct is ~10-50ms so paying it
        # twice is worse than briefly serialising hot calls.
        self._inference_lock = threading.Lock()

    async def execute(
        self,
        *,
        skill: "ProposedSkill",
        world_state: dict[str, Any],  # noqa: ARG002 — reserved for runtime obstacles
    ) -> dict[str, Any]:
        # 1. Probe robot capabilities.
        if not hasattr(self._robot, "_rt"):
            raise ManipulationPlannerFallback(
                "no_simulator", "robot has no _rt MuJoCo handle"
            )
        if not hasattr(self._robot, "move_along_joint_path"):
            raise ManipulationPlannerFallback(
                "no_joint_path_support",
                "robot has _rt but no move_along_joint_path() — extend the backend",
            )

        # defer optional-extra imports until v2 is actually
        # invoked. A ``[bridge,mcp,providers]``-only install is missing
        # numpy / scipy / mujoco; converting that into a
        # ``ManipulationPlannerFallback("missing_dependency", …)`` lets
        # the dispatcher route to v1 instead of crashing the request.
        try:
            import numpy as np

            from aeros.manipulation import PlanningStatus
            from aeros.manipulation.planner import time_parameterise
        except ImportError as exc:
            raise ManipulationPlannerFallback(
                "missing_dependency",
                f"aeros[planner] not installed: {exc}",
            ) from exc

        params = skill.parameters or {}
        target_xyz_arr = np.array(
            [
                float(params.get("place_x", 0.5)),
                float(params.get("place_y", 0.0)),
                float(params.get("place_z", 0.4)),
            ],
            dtype=np.float64,
        )

        rt = self._robot._rt  # noqa: SLF001 — sim-internal handle is the v2 contract
        seed_qpos = rt.read_state().qpos
        start_qpos = np.array(seed_qpos[:_ARM_DOF_COUNT], dtype=np.float64, copy=True)

        # 2. IK for goal qpos.
        # solve_position_ik mutates rt.data internally for FK; the
        # main thread's mj_step touches the same arrays. Acquire rt._lock
        # for the duration of the solve so the worker thread cannot race
        # the step loop. The IK solver's docstring already calls this out
        # ("interleaved use from another thread should hold rt's lock
        # externally") — we just enforce it here.
        from aeros.sim.ik import IKConvergenceError, solve_position_ik

        try:
            ik_result = await asyncio.to_thread(
                self._solve_ik_locked,
                rt,
                solve_position_ik,
                target_xyz_arr,
                seed_qpos,
            )
        except IKConvergenceError as exc:
            raise ManipulationPlannerFallback(
                "ik_no_solution", str(exc)
            ) from exc

        goal_qpos = np.array(ik_result.qpos[:_ARM_DOF_COUNT], dtype=np.float64, copy=True)

        # 3. Build collision checker (lazy, then re-seeded with current state).
        # ``checker`` and ``planner`` are shared singletons; the
        # reset_count + reseed + plan sequence MUST run as one critical
        # section so a parallel execute() does not interleave its reseed
        # between this caller's reseed and plan call.
        checker = self._get_checker(rt, seed_qpos)

        # 4. Joint limits — read from the model so we don't hardcode Franka constants.
        joint_lower, joint_upper = _read_joint_limits(rt, _ARM_DOF_COUNT)

        # 5. Plan.
        planner = self._get_planner()
        plan_result = await asyncio.to_thread(
            self._reseed_and_plan_locked,
            checker,
            planner,
            seed_qpos,
            start_qpos,
            goal_qpos,
            joint_lower,
            joint_upper,
        )

        if plan_result.status != PlanningStatus.SUCCESS:
            reason_map = {
                PlanningStatus.TIMEOUT: "planner_timeout",
                PlanningStatus.NO_SOLUTION: "no_path",
                PlanningStatus.COLLISION_AT_START: "collision_at_start",
                PlanningStatus.COLLISION_AT_GOAL: "collision_at_goal",
                PlanningStatus.INVALID_INPUT: "joint_limits_violated",
            }
            raise ManipulationPlannerFallback(
                reason_map.get(plan_result.status, "no_path"),
                plan_result.message,
            )

        # 6. Smooth and execute.
        smoothed_path = time_parameterise(plan_result.path, samples_per_segment=4)
        # ee_xyz_at_qpos and the max-z scan reuse the checker's
        # scratch MjData; serialise alongside the plan call.
        with self._inference_lock:
            start_ee = checker.ee_xyz_at_qpos(start_qpos, _EE_BODY_NAME)
            max_ee_z = self._compute_max_z_along_path(checker, plan_result.path)

        move_result = await self._robot.move_along_joint_path(smoothed_path)

        # a clean plan can still hit something during execution
        # (RuntimeSafety abort, mid-path obstacle injection, drift). When
        # ``move_along_joint_path`` reports ``success=False`` we MUST NOT
        # complete the place — placing the held object and releasing the
        # gripper while the arm halted in an unexpected pose would mask
        # the collision and leave the workshop in a corrupt state. Raise
        # ``execution_collision`` so the dispatcher falls back to v1 and
        # the audit trail records the abort.
        if not move_result.success:
            raise ManipulationPlannerFallback(
                "execution_collision",
                "move_along_joint_path returned success=False after a clean plan",
            )

        # 7. Cup placement (mirrors v1) and release.
        from aeros.interfaces import Position

        place_pose = Position(
            x=float(target_xyz_arr[0]),
            y=float(target_xyz_arr[1]),
            z=float(target_xyz_arr[2]),
        )
        place_held_object_at = getattr(self._robot, "place_held_object_at", None)
        if callable(place_held_object_at):
            place_held_object_at(place_pose)
        release_result = await self._robot.release()

        # 8. Compose v1-superset response.
        actual = move_result.actual_position
        actual_xyz = (float(actual.x), float(actual.y), float(actual.z))
        descend_residual = float(
            np.linalg.norm(np.array(actual_xyz) - target_xyz_arr)
        )
        # Tolerances match v1's intent: lift/translate must actually
        # rise / move; descend lands within 5 cm of target (the same
        # ballpark as v1's IK residual).
        lift_success = bool(max_ee_z > float(start_ee[2]) + 0.05)
        translate_displacement = float(
            np.hypot(actual.x - start_ee[0], actual.y - start_ee[1])
        )
        translate_success = bool(translate_displacement > 0.05)
        descend_success = descend_residual < 0.05

        # Final success: release succeeded AND we actually got near the
        # requested place pose. ``move_result.success`` is already True
        # here (an execution_collision would have raised above).
        success = bool(release_result.success and descend_success)

        return {
            # v1 fields — verbatim shape.
            "success": success,
            "actual_xyz": actual_xyz,
            "carry_z": float(max_ee_z),
            "lift_success": lift_success,
            "translate_success": translate_success,
            "descend_success": descend_success,
            "released": release_result.success,
            # v2 additions.
            "trajectory_length": int(len(plan_result.path)),
            "planning_time_ms": float(plan_result.planning_time_s * 1000.0),
            "collision_checks": int(plan_result.collision_checks),
            "planner": {"name": planner.name, "version": planner.version},
            "obstacles_considered": int(checker.count_obstacle_geoms()),
            "fallback": False,
            "fallback_reason": None,
        }

    def _get_checker(self, rt: Any, seed_qpos: "NDArray[np.float64]") -> Any:
        if self._checker is None:
            from aeros.manipulation.collision import MuJoCoCollisionChecker

            self._checker = MuJoCoCollisionChecker(
                rt.model, seed_qpos=seed_qpos,
            )
        return self._checker

    def _get_planner(self) -> "RRTConnectPlanner":
        if self._planner is None:
            from aeros.manipulation import RRTConnectPlanner

            self._planner = RRTConnectPlanner()
        return self._planner

    @staticmethod
    def _solve_ik_locked(
        rt: Any,
        solve_fn: Callable[..., Any],
        target_xyz: "NDArray[np.float64]",
        seed: "NDArray[np.float64]",
    ) -> Any:
        """Run IK under ``rt._lock`` so the FK probe doesn't race mj_step.

        . ``rt._lock`` is a ``threading.RLock`` set in
        ``MuJoCoRuntime.__init__``; absent (e.g. a stub backend) we fall
        through unlocked rather than crash, which preserves the existing
        non-sim test path.
        """
        rt_lock = getattr(rt, "_lock", None)
        if rt_lock is None:
            return solve_fn(
                rt,
                ee_body=_EE_BODY_NAME,
                arm_indices=list(range(_ARM_DOF_COUNT)),
                target_xyz=target_xyz,
                seed=seed,
            )
        with rt_lock:
            return solve_fn(
                rt,
                ee_body=_EE_BODY_NAME,
                arm_indices=list(range(_ARM_DOF_COUNT)),
                target_xyz=target_xyz,
                seed=seed,
            )

    def _reseed_and_plan_locked(
        self,
        checker: Any,
        planner: Any,
        seed_qpos: "NDArray[np.float64]",
        start_qpos: "NDArray[np.float64]",
        goal_qpos: "NDArray[np.float64]",
        joint_lower: "NDArray[np.float64]",
        joint_upper: "NDArray[np.float64]",
    ) -> Any:
        """Reseed the collision checker and run RRT-Connect under one lock.

        The checker's scratch MjData and the planner's RRT tree are
        shared singletons. A second concurrent execute() reseeding mid-plan
        corrupts the search; serialising this whole block via the
        per-instance ``_inference_lock`` is the smallest correct fix.
        """
        with self._inference_lock:
            checker.reset_count()
            checker.reseed(seed_qpos)
            return planner.plan(
                checker=checker,
                start=start_qpos,
                goal=goal_qpos,
                joint_lower=joint_lower,
                joint_upper=joint_upper,
                timeout_s=_PLAN_TIMEOUT_S,
                max_iterations=_PLAN_MAX_ITERATIONS,
            )

    @staticmethod
    def _compute_max_z_along_path(
        checker: Any, path: "list[NDArray[np.float64]]",
    ) -> float:
        """Maximum EE z across all post-planning waypoints.

        Used to populate v2's ``carry_z`` field (which v1 reported as
        the constant clearance height). FK on each waypoint reuses the
        collision checker's scratch ``MjData`` so no live-sim
        perturbation.
        """
        max_z = float("-inf")
        for waypoint in path:
            xyz = checker.ee_xyz_at_qpos(waypoint, _EE_BODY_NAME)
            max_z = max(max_z, float(xyz[2]))
        return max_z if max_z > float("-inf") else 0.0


def _read_joint_limits(
    rt: Any, n_arm_dofs: int,
) -> "tuple[NDArray[np.float64], NDArray[np.float64]]":
    """Read per-joint (lower, upper) limits from the MuJoCo model.

    Falls back to ±2.5 rad when a joint range is missing or unbounded
    (the Franka's first 7 hinge joints are all bounded; the slack is
    just a safety net). numpy is imported inside the function body so
    this module stays importable in a default ``[bridge,mcp,providers]``
    install; the helper is only ever reached on the v2 path
    where numpy is guaranteed present.
    """
    import numpy as np

    model = rt.model
    n_jnt = int(model.njnt)
    n = min(n_jnt, n_arm_dofs)
    lower = np.full(n_arm_dofs, -2.5, dtype=np.float64)
    upper = np.full(n_arm_dofs, 2.5, dtype=np.float64)
    for jid in range(n):
        if int(model.jnt_limited[jid]):
            lower[jid] = float(model.jnt_range[jid][0])
            upper[jid] = float(model.jnt_range[jid][1])
    return lower, upper

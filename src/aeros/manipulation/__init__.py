"""Motion-planning module for manipulation.place ECM v2.

Public surface:

* :class:`ManipulationPlannerFallback` — the exception ECM v2 raises
  when the planner cannot complete; the bridge dispatcher catches it,
  routes the request to v1 (the hardcoded carry trajectory), and
  stamps ``fallback=true`` + a stable ``fallback_reason`` on the
  response.
* :class:`PlanningStatus`, :class:`PlanningResult`,
  :class:`RRTConnectPlanner` — the algorithm surface, importable
  without ``[planner]`` extras for unit-test mocking.
* :class:`MuJoCoCollisionChecker` — the collision-check backend used
  by the v2 ECM against ``SimulatedFrankaRobot._rt``. Imports MuJoCo
  lazily so the bridge default-install footprint stays unchanged.
* :class:`ObstacleSpec` — runtime-injectable obstacle (used when the
  perception ECM v2 produces a detection that should enter the
  collision check before planning).

The default install does not pull scipy / mujoco; importing this
package is safe in any context. Only :class:`MuJoCoCollisionChecker`
and the trajectory time-parameteriser actually require optional
dependencies, and both raise :class:`ManipulationPlannerFallback`
with a stable reason if the dep is missing rather than failing at
import.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from aeros.manipulation.obstacles import ObstacleSpec

if TYPE_CHECKING:
    # Re-export the heavy planner types for type-checkers without
    # importing numpy at runtime; the actual symbols are resolved
    # lazily via :func:`__getattr__` below.
    from aeros.manipulation.planner import (
        PlanningResult,
        PlanningStatus,
        RRTConnectPlanner,
    )


class ManipulationPlannerFallback(Exception):
    """v2 manipulation planner cannot complete; route to v1 carry trajectory.

    Carries a short stable reason string for the audit chain. Distinct
    from RuntimeError so the dispatcher can match on type without
    overcatching unrelated runtime errors. The full set of reasons is
    enumerated in :attr:`KNOWN_REASONS`; using a string outside the
    set is allowed but the bridge audit chain may not group it under
    a known category.
    """

    KNOWN_REASONS = frozenset(
        {
            "no_simulator",  # robot has no _rt handle (mock / hardware)
            "no_joint_path_support",  # robot has _rt but no move_along_joint_path
            "model_clone_failed",  # MuJoCo MjData clone raised
            "ik_no_solution",  # solve_position_ik did not converge
            "planner_timeout",  # RRT-Connect hit timeout_s budget
            "no_path",  # max_iterations exhausted without connection
            "collision_at_start",  # start qpos already in collision
            "collision_at_goal",  # goal qpos in collision (place pose unreachable)
            "joint_limits_violated",  # IK returned a qpos outside Franka limits
            "execution_collision",  # path was clean at plan time, but execution hit something
            "scene_mismatch",  # workshop scene unloaded / wrong robot model
            "missing_dependency",  # scipy / mujoco import failed despite extras
        }
    )

    def __init__(self, reason: str, detail: str = "") -> None:
        super().__init__(f"{reason}: {detail}" if detail else reason)
        self.reason = reason
        self.detail = detail


_LAZY_PLANNER_ATTRS = frozenset({"PlanningResult", "PlanningStatus", "RRTConnectPlanner"})


def __getattr__(name: str) -> Any:
    """Resolve heavy planner symbols on first access (PEP 562).

    The planner module imports numpy unconditionally; numpy is in the
    optional ``[planner]`` extra, not the default install. Deferring the
    submodule import to first attribute access keeps
    ``import aeros.manipulation`` viable in a bare-bones install. The
    error message tells the caller exactly which extra to install.
    """
    if name in _LAZY_PLANNER_ATTRS:
        try:
            from aeros.manipulation import planner as _planner
        except ModuleNotFoundError as exc:
            raise ImportError(
                f"aeros.manipulation.{name} requires the optional planner "
                f"dependencies; install with `pip install aeros[planner]`"
            ) from exc
        return getattr(_planner, name)
    raise AttributeError(f"module 'aeros.manipulation' has no attribute {name!r}")


__all__ = [
    "ManipulationPlannerFallback",
    "ObstacleSpec",
    "PlanningResult",
    "PlanningStatus",
    "RRTConnectPlanner",
]

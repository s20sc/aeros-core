"""RRT-Connect motion planner for manipulation.place ECM v2.

Bidirectional RRT-Connect over a robot's joint configuration space.
The planner is collision-checker-agnostic: any object with
``is_config_collision_free(qpos) -> bool`` and
``is_edge_collision_free(start, end, step) -> bool`` is acceptable.
The :class:`MuJoCoCollisionChecker` in :mod:`aeros.manipulation.collision`
is the production checker bound to ``SimulatedFrankaRobot._rt``;
unit tests use a stubbed checker so the planner can be exercised
without sim deps.

The algorithm itself (extend / connect / extract / random-shortcut
simplify) is a 30-year-old textbook routine
(Kuffner & LaValle 2000). NOTICE attributes the structural
inspiration from ``dimos/manipulation/planning/planners/rrt_planner.py``;
no source code is taken verbatim.

numpy is the only hot-path dependency; it is already pulled by
``[sim]`` and ``[bench]``. The trajectory time-parameteriser
(scipy ``CubicSpline``) lives in :func:`time_parameterise` below
behind a lazy import so ``import aeros.manipulation`` is cheap on
default install.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import TYPE_CHECKING, Protocol

import numpy as np

if TYPE_CHECKING:
    from collections.abc import Sequence

    from numpy.typing import NDArray

logger = logging.getLogger(__name__)


# ----- types ----- #


JointConfig = "NDArray[np.float64]"
JointPath = list["NDArray[np.float64]"]


class PlanningStatus(str, Enum):
    """Outcome of a single ``RRTConnectPlanner.plan`` call.

    Mapping to ``ManipulationPlannerFallback.KNOWN_REASONS`` is
    intentionally tight — each non-``SUCCESS`` status maps to one
    stable fallback reason string, so the audit chain groups events
    by status without inspecting free-form messages.
    """

    SUCCESS = "success"
    TIMEOUT = "timeout"
    NO_SOLUTION = "no_solution"
    COLLISION_AT_START = "collision_at_start"
    COLLISION_AT_GOAL = "collision_at_goal"
    INVALID_INPUT = "invalid_input"


@dataclass(frozen=True)
class PlanningResult:
    """Outcome bundle the v2 ECM hands back to callers.

    Successful results carry ``path`` (joint-space waypoints, length
    ≥ 2 with start at index 0 and goal at -1) plus ``planning_time_s``
    and ``iterations`` for the audit trail. Failure results carry an
    empty ``path`` and a status describing the specific failure mode.
    """

    status: PlanningStatus
    path: JointPath = field(default_factory=list)
    planning_time_s: float = 0.0
    iterations: int = 0
    collision_checks: int = 0
    message: str = ""


class CollisionChecker(Protocol):
    """Protocol the planner consumes for collision queries.

    Production: :class:`aeros.manipulation.collision.MuJoCoCollisionChecker`.
    Tests: a stub class with the same two methods.
    """

    def is_config_collision_free(self, qpos: NDArray[np.float64]) -> bool: ...

    def is_edge_collision_free(
        self,
        start: NDArray[np.float64],
        end: NDArray[np.float64],
        step: float,
    ) -> bool: ...

    @property
    def collision_check_count(self) -> int: ...


# ----- algorithm ----- #


@dataclass(eq=False)
class _TreeNode:
    config: NDArray[np.float64]
    parent: _TreeNode | None = None

    def path_to_root(self) -> list[NDArray[np.float64]]:
        path: list[NDArray[np.float64]] = []
        node: _TreeNode | None = self
        while node is not None:
            path.append(node.config)
            node = node.parent
        return list(reversed(path))


class RRTConnectPlanner:
    """Bidirectional RRT-Connect, collision-checker-agnostic.

    Parameters:
      step_size: per-iteration extension step in joint-space
        (radians). Larger = faster planning, less granular paths.
      connect_step_size: greedy connect-phase step (radians). Usually
        ≤ step_size for smoother bridging between trees.
      goal_tolerance: connection tolerance between tree fronts
        (radians, L2). When fronts close within this, planner returns.
      collision_step_size: edge collision-check resolution (radians).
        Smaller = more thorough but slower; the planner reports the
        actual count via ``PlanningResult.collision_checks``.
      simplify_iterations: post-success random-shortcut iterations.
        0 disables simplification (debug only).
      rng: ``numpy.random.Generator``; defaults to a freshly-seeded
        instance for reproducible runs in tests when seeded via
        ``np.random.default_rng(seed)``.
    """

    def __init__(
        self,
        *,
        step_size: float = 0.15,
        connect_step_size: float = 0.05,
        goal_tolerance: float = 0.10,
        collision_step_size: float = 0.05,
        simplify_iterations: int = 50,
        rng: np.random.Generator | None = None,
    ) -> None:
        self._step_size = step_size
        self._connect_step_size = connect_step_size
        self._goal_tolerance = goal_tolerance
        self._collision_step_size = collision_step_size
        self._simplify_iterations = simplify_iterations
        self._rng = rng or np.random.default_rng()

    @property
    def name(self) -> str:
        return "rrt_connect"

    @property
    def version(self) -> str:
        return "0.1.0"

    def plan(
        self,
        *,
        checker: CollisionChecker,
        start: NDArray[np.float64],
        goal: NDArray[np.float64],
        joint_lower: NDArray[np.float64],
        joint_upper: NDArray[np.float64],
        timeout_s: float = 1.0,
        max_iterations: int = 5000,
    ) -> PlanningResult:
        """Plan a collision-free joint-space path from ``start`` to ``goal``.

        ``start`` and ``goal`` are 1-D float64 arrays of identical
        length (the robot's planned-DOF count, e.g. 7 for Franka
        arm). ``joint_lower`` / ``joint_upper`` are the same shape and
        bound the random sampler. ``timeout_s`` and ``max_iterations``
        are independent budgets — the planner returns ``TIMEOUT`` when
        wall-clock exceeds the former, ``NO_SOLUTION`` when iteration
        count exceeds the latter without connecting trees.
        """
        t0 = time.time()
        start = np.asarray(start, dtype=np.float64).copy()
        goal = np.asarray(goal, dtype=np.float64).copy()
        joint_lower = np.asarray(joint_lower, dtype=np.float64)
        joint_upper = np.asarray(joint_upper, dtype=np.float64)

        invalid = self._validate_inputs(start, goal, joint_lower, joint_upper, checker)
        if invalid is not None:
            return invalid

        start_tree: list[_TreeNode] = [_TreeNode(start.copy())]
        goal_tree: list[_TreeNode] = [_TreeNode(goal.copy())]
        trees_swapped = False

        for iteration in range(max_iterations):
            if time.time() - t0 > timeout_s:
                return PlanningResult(
                    status=PlanningStatus.TIMEOUT,
                    planning_time_s=time.time() - t0,
                    iterations=iteration,
                    collision_checks=checker.collision_check_count,
                    message=f"timeout after {iteration} iterations",
                )

            sample = self._rng.uniform(joint_lower, joint_upper)
            extended = self._extend(checker, start_tree, sample, self._step_size)
            if extended is None:
                start_tree, goal_tree = goal_tree, start_tree
                trees_swapped = not trees_swapped
                continue

            connected = self._connect(checker, goal_tree, extended.config)
            if connected is not None:
                path = self._extract_path(extended, connected)
                if trees_swapped:
                    path = list(reversed(path))
                if self._simplify_iterations > 0:
                    path = self._simplify(checker, path)
                return PlanningResult(
                    status=PlanningStatus.SUCCESS,
                    path=path,
                    planning_time_s=time.time() - t0,
                    iterations=iteration + 1,
                    collision_checks=checker.collision_check_count,
                    message="path found",
                )

            start_tree, goal_tree = goal_tree, start_tree
            trees_swapped = not trees_swapped

        return PlanningResult(
            status=PlanningStatus.NO_SOLUTION,
            planning_time_s=time.time() - t0,
            iterations=max_iterations,
            collision_checks=checker.collision_check_count,
            message=f"no path found after {max_iterations} iterations",
        )

    # ----- internals ----- #

    def _validate_inputs(
        self,
        start: NDArray[np.float64],
        goal: NDArray[np.float64],
        joint_lower: NDArray[np.float64],
        joint_upper: NDArray[np.float64],
        checker: CollisionChecker,
    ) -> PlanningResult | None:
        if start.shape != goal.shape:
            return PlanningResult(
                status=PlanningStatus.INVALID_INPUT,
                message=f"start shape {start.shape} != goal shape {goal.shape}",
            )
        if joint_lower.shape != start.shape or joint_upper.shape != start.shape:
            return PlanningResult(
                status=PlanningStatus.INVALID_INPUT,
                message="joint limits shape mismatch with start/goal",
            )
        # 1mm slack at limits for floating-point drift in IK output.
        eps = 1e-3
        if np.any(start < joint_lower - eps) or np.any(start > joint_upper + eps):
            return PlanningResult(
                status=PlanningStatus.INVALID_INPUT,
                message="start outside joint limits",
            )
        if np.any(goal < joint_lower - eps) or np.any(goal > joint_upper + eps):
            return PlanningResult(
                status=PlanningStatus.INVALID_INPUT,
                message="goal outside joint limits",
            )
        if not checker.is_config_collision_free(start):
            return PlanningResult(
                status=PlanningStatus.COLLISION_AT_START,
                collision_checks=checker.collision_check_count,
                message="start configuration is in collision",
            )
        if not checker.is_config_collision_free(goal):
            return PlanningResult(
                status=PlanningStatus.COLLISION_AT_GOAL,
                collision_checks=checker.collision_check_count,
                message="goal configuration is in collision",
            )
        return None

    def _extend(
        self,
        checker: CollisionChecker,
        tree: list[_TreeNode],
        target: NDArray[np.float64],
        step_size: float,
    ) -> _TreeNode | None:
        nearest = min(tree, key=lambda n: float(np.linalg.norm(n.config - target)))
        diff = target - nearest.config
        dist = float(np.linalg.norm(diff))
        if dist <= step_size:
            new_config = target.copy()
        else:
            new_config = nearest.config + step_size * (diff / dist)
        if not checker.is_edge_collision_free(
            nearest.config,
            new_config,
            self._collision_step_size,
        ):
            return None
        new_node = _TreeNode(config=new_config, parent=nearest)
        tree.append(new_node)
        return new_node

    def _connect(
        self,
        checker: CollisionChecker,
        tree: list[_TreeNode],
        target: NDArray[np.float64],
    ) -> _TreeNode | None:
        last_extended: _TreeNode | None = None
        # Bound the inner connect loop so a near-miss target can't
        # eat the whole iteration budget.
        for _ in range(64):
            extended = self._extend(checker, tree, target, self._connect_step_size)
            if extended is None:
                return None
            last_extended = extended
            if float(np.linalg.norm(extended.config - target)) < self._goal_tolerance:
                return extended
        return last_extended

    @staticmethod
    def _extract_path(start_node: _TreeNode, goal_node: _TreeNode) -> JointPath:
        start_path = start_node.path_to_root()
        goal_path = goal_node.path_to_root()
        return start_path + list(reversed(goal_path))

    def _simplify(
        self,
        checker: CollisionChecker,
        path: JointPath,
    ) -> JointPath:
        if len(path) <= 2:
            return path
        simplified = list(path)
        for _ in range(self._simplify_iterations):
            if len(simplified) <= 2:
                break
            i = int(self._rng.integers(0, len(simplified) - 2))
            j = int(self._rng.integers(i + 2, len(simplified)))
            if checker.is_edge_collision_free(
                simplified[i],
                simplified[j],
                self._collision_step_size,
            ):
                simplified = simplified[: i + 1] + simplified[j:]
        return simplified


# ----- trajectory time-parameterisation ----- #


def time_parameterise(
    path: Sequence[NDArray[np.float64]],
    *,
    samples_per_segment: int = 8,
) -> list[NDArray[np.float64]]:
    """Smooth a joint-space waypoint sequence with a cubic spline.

    Returns ``samples_per_segment * (len(path) - 1) + 1`` densely-sampled
    configurations. Used so the robot's joint controller doesn't have
    to ride sharp corners between RRT waypoints.

    scipy is loaded lazily; if missing, this falls back to a linear
    interpolation between waypoints (correct, just less smooth). The
    fallback prints a one-line warning so an operator running with
    ``[planner]`` extras absent sees a hint.
    """
    if len(path) < 2:
        return [np.asarray(p, dtype=np.float64) for p in path]

    arr = np.stack([np.asarray(p, dtype=np.float64) for p in path], axis=0)
    n_segments = arr.shape[0] - 1
    total_samples = n_segments * samples_per_segment + 1

    try:
        from scipy.interpolate import CubicSpline
    except ImportError:
        logger.warning(
            "manipulation.planner: scipy not installed; trajectory smoothing "
            "falls back to linear interpolation. Install with `pip install "
            "aeros[planner]` for cubic-spline smoothing."
        )
        return _linear_interp(arr, total_samples)

    knots = np.linspace(0.0, 1.0, arr.shape[0])
    spline = CubicSpline(knots, arr, axis=0, bc_type="clamped")
    queries = np.linspace(0.0, 1.0, total_samples)
    smoothed = spline(queries)
    return [smoothed[i] for i in range(smoothed.shape[0])]


def _linear_interp(
    arr: NDArray[np.float64],
    total_samples: int,
) -> list[NDArray[np.float64]]:
    n_segments = arr.shape[0] - 1
    knots = np.linspace(0.0, 1.0, arr.shape[0])
    queries = np.linspace(0.0, 1.0, total_samples)
    out: list[NDArray[np.float64]] = []
    for q in queries:
        # Locate the segment containing q.
        seg = min(int(q * n_segments), n_segments - 1)
        t = (q - knots[seg]) / (knots[seg + 1] - knots[seg])
        out.append(arr[seg] * (1 - t) + arr[seg + 1] * t)
    return out

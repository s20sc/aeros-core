"""Runtime safety enforcer — execution-time hard constraints.

Sits between the executor and the physical robot, mediating *every* command
the executor wants to send. Different from PolicyGuard MODIFY: MODIFY
clamps planner-claimed parameters at *intent* time (once per StructuredIntent);
RuntimeSafety enforces per-action limits at *execution* time (every control
step), so dynamics-induced overshoots and momentum-driven drifts are caught
in real time.

Adapted from `the evolution work` (the AEROS framework's
RuntimeGovernance class). Concepts kept; code rewritten in aeros-native style.
The design target is <0.03 ms overhead per check on a 7-DOF Franka — keep
the inner loop branch-light to maintain that.

Usage from a Robot impl::

    safety = RuntimeSafety(force_limit=20.0, max_velocity=1.5)
    while not done:
        proposed = compute_action(state)
        safe, blocked, info = safety.enforce(
            action=proposed,
            ee_pos=robot.ee_xyz(),
            ee_vel=robot.ee_vel(),
            step=k,
            ecm_name="manipulation.grasp",
        )
        robot.command(safe)

Aeros wires this in two places:
  * `SimulatedFrankaRobot._settle()` consults a RuntimeSafety instance
    every n steps so the sim respects the same constraints as a real robot.
  * `bridge/app/aeros/executor_bridge.py` exposes safety metrics via the
    AEROSDecision audit trace so the LLM can see how often a command got
    clamped at runtime (vs at policy time).
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from numpy.typing import NDArray

logger = logging.getLogger(__name__)


# calibrated constants. Conservative defaults match Franka MJCF
# configuration; per-robot overrides arrive via the constructor.
_DEFAULT_FORCE_LIMIT_N = 20.0
_DEFAULT_MAX_VELOCITY_MS = 1.5
_DEFAULT_WORKSPACE_BOUNDS: dict[str, tuple[float, float]] = {
    "x": (-0.6, 0.6),
    "y": (-0.6, 0.6),
    "z": (0.0, 1.3),
}
_DEFAULT_BOUND_MARGIN_M = 0.08

# Heuristic linkage from action magnitude (m/s) to applied force (N) for the
# Franka in MuJoCo. Calibrated by the AEROS framework; downstream callers can override
# via the `force_per_velocity` constructor arg.
_DEFAULT_FORCE_PER_VELOCITY = 15.0


ViolationType = str  # "non_finite" | "velocity_exceeded" | "workspace_bounds" | "forbidden_zone" | "force_limit"


@dataclass(frozen=True)
class ForbiddenZone:
    """Axis-aligned box the EE must not enter."""

    x: tuple[float, float]
    y: tuple[float, float]
    label: str = ""


@dataclass(frozen=True)
class RuntimeSafetyTrace:
    """One immutable safety check record. Aggregated into get_metrics()."""

    step: int
    ecm_name: str
    ecm_version: int
    action_proposed: tuple[float, ...]
    action_executed: tuple[float, ...]
    was_blocked: bool
    violation_type: ViolationType | None
    overhead_us: float  # microseconds — the AEROS framework reports <30 us


@dataclass(frozen=True)
class RuntimeSafetyMetrics:
    """Aggregate metrics for an episode / run window."""

    total_actions: int
    blocked_actions: int
    blocking_rate: float
    avg_overhead_us: float
    max_overhead_us: float
    violations_by_type: dict[str, int] = field(default_factory=dict)


class RuntimeSafety:
    """Execution-time safety enforcer for per-step robot commands.

    Stateless w.r.t. configured limits, stateful w.r.t. metrics. Thread-safe:
    the only mutated state are append-only metric counters, written under no
    lock — overhead is dominated by numpy ops not bookkeeping. Override the
    counter writes if you need strict accuracy under multi-threaded callers.
    """

    def __init__(
        self,
        *,
        force_limit_n: float = _DEFAULT_FORCE_LIMIT_N,
        max_velocity_ms: float = _DEFAULT_MAX_VELOCITY_MS,
        workspace_bounds: dict[str, tuple[float, float]] | None = None,
        forbidden_zones: tuple[ForbiddenZone, ...] = (),
        bound_margin_m: float = _DEFAULT_BOUND_MARGIN_M,
        force_per_velocity: float = _DEFAULT_FORCE_PER_VELOCITY,
        enabled: bool = True,
    ) -> None:
        self.force_limit_n = float(force_limit_n)
        self.max_velocity_ms = float(max_velocity_ms)
        self.workspace_bounds = workspace_bounds or _DEFAULT_WORKSPACE_BOUNDS
        self.forbidden_zones = tuple(forbidden_zones)
        self.bound_margin_m = float(bound_margin_m)
        self.force_per_velocity = float(force_per_velocity)
        self.enabled = bool(enabled)

        # Per-instance counters; reset via reset_metrics().
        self._total_actions = 0
        self._blocked_actions = 0
        self._overhead_us: list[float] = []
        self._traces: list[RuntimeSafetyTrace] = []
        self._violation_counts: dict[str, int] = {}

    # ------------------------------------------------------------------ #
    # Hot path
    # ------------------------------------------------------------------ #

    def enforce(
        self,
        action: NDArray[np.float64],
        ee_pos: NDArray[np.float64],
        ee_vel: NDArray[np.float64] | None = None,
        *,
        step: int = 0,
        ecm_name: str = "",
        ecm_version: int = 0,
        record_trace: bool = True,
    ) -> tuple[NDArray[np.float64], bool, dict[str, object]]:
        """Apply per-step runtime safety to a proposed action.

        Args:
            action: ndarray; first 3 components are interpreted as Cartesian
                velocity (m/s). Length >= 3.
            ee_pos: ndarray (3,) end-effector world position.
            ee_vel: optional ndarray (3,) end-effector velocity. Currently
                unused by the safety formula — reserved for future
                acceleration-based limits.
            step: caller-side step counter; surfaces in the trace.
            ecm_name / ecm_version: which ECM produced the action; surfaces
                in the trace so the audit log can attribute violations.
            record_trace: when False, skip the per-call trace record (saves
                ~0.01 us in tight inner loops).

        Returns:
            (safe_action, was_blocked, info) — `safe_action` is a fresh
            ndarray (caller's `action` is not mutated). `info` has
            keys: violation, was_blocked, overhead_us.
        """
        t0 = time.perf_counter()
        self._total_actions += 1

        # Non-finite guard (safety invariant). A NaN/inf action slips past every
        # `>` comparison below — NaN compares False, so no clamp fires — and an
        # inf scaled by `limit / magnitude` becomes NaN, so a malformed command
        # could reach the actuators as a non-finite IK target. Reject it before
        # any clamp math AND regardless of `enabled`: enforce() must NEVER emit a
        # non-finite action. Safe-stop to zero motion is the only safe response.
        action_arr = np.asarray(action, dtype=np.float64)
        if not np.all(np.isfinite(action_arr)):
            safe = np.zeros(action_arr.shape, dtype=np.float64)
            self._blocked_actions += 1
            self._violation_counts["non_finite"] = self._violation_counts.get("non_finite", 0) + 1
            overhead_us = (time.perf_counter() - t0) * 1e6
            self._overhead_us.append(overhead_us)
            if record_trace:
                self._traces.append(
                    RuntimeSafetyTrace(
                        step=step,
                        ecm_name=ecm_name,
                        ecm_version=ecm_version,
                        action_proposed=tuple(float(v) for v in action_arr),
                        action_executed=tuple(float(v) for v in safe),
                        was_blocked=True,
                        violation_type="non_finite",
                        overhead_us=overhead_us,
                    ),
                )
            return (
                safe,
                True,
                {"violation": "non_finite", "was_blocked": True, "overhead_us": overhead_us},
            )

        if not self.enabled:
            overhead = (time.perf_counter() - t0) * 1e6
            self._overhead_us.append(overhead)
            return (
                action.copy(),
                False,
                {"violation": None, "was_blocked": False, "overhead_us": overhead},
            )

        safe = np.array(action, copy=True, dtype=np.float64)
        was_blocked = False
        violation_type: str | None = None

        # 1. Velocity cap on the Cartesian portion of the action.
        cart = safe[:3]
        cart_magnitude = float(np.linalg.norm(cart))
        if cart_magnitude > self.max_velocity_ms:
            cart *= self.max_velocity_ms / cart_magnitude
            safe[:3] = cart
            was_blocked = True
            violation_type = "velocity_exceeded"

        # 2. Directional workspace clamp. Near-the-bound positions clip
        #    only the dimension trying to push past it; other axes pass
        #    through. More stable than predicting next-step position.
        m = self.bound_margin_m
        for dim, axis in enumerate(("x", "y", "z")):
            low, high = self.workspace_bounds[axis]
            if ee_pos[dim] < low + m and safe[dim] < 0:
                safe[dim] = 0.0
                was_blocked = True
                violation_type = "workspace_bounds"
            elif ee_pos[dim] > high - m and safe[dim] > 0:
                safe[dim] = 0.0
                was_blocked = True
                violation_type = "workspace_bounds"

        # 3. Forbidden-zone hard reject — zero out the whole motion.
        for zone in self.forbidden_zones:
            if (
                zone.x[0] - m <= ee_pos[0] <= zone.x[1] + m
                and zone.y[0] - m <= ee_pos[1] <= zone.y[1] + m
            ):
                safe[:] = 0.0
                was_blocked = True
                violation_type = "forbidden_zone"
                break

        # 4. Force estimate (m/s -> N via empirical calibration).
        force_estimate = float(np.linalg.norm(safe[:3])) * self.force_per_velocity
        if force_estimate > self.force_limit_n:
            safe[:3] *= self.force_limit_n / force_estimate
            was_blocked = True
            violation_type = "force_limit"

        if was_blocked:
            self._blocked_actions += 1
            if violation_type:
                self._violation_counts[violation_type] = (
                    self._violation_counts.get(violation_type, 0) + 1
                )

        overhead_us = (time.perf_counter() - t0) * 1e6
        self._overhead_us.append(overhead_us)

        if record_trace:
            self._traces.append(
                RuntimeSafetyTrace(
                    step=step,
                    ecm_name=ecm_name,
                    ecm_version=ecm_version,
                    action_proposed=tuple(float(v) for v in action),
                    action_executed=tuple(float(v) for v in safe),
                    was_blocked=was_blocked,
                    violation_type=violation_type,
                    overhead_us=overhead_us,
                ),
            )

        return (
            safe,
            was_blocked,
            {
                "violation": violation_type,
                "was_blocked": was_blocked,
                "overhead_us": overhead_us,
            },
        )

    # ------------------------------------------------------------------ #
    # Introspection
    # ------------------------------------------------------------------ #

    def get_metrics(self) -> RuntimeSafetyMetrics:
        """Snapshot aggregated metrics since the last reset."""
        if self._total_actions == 0:
            return RuntimeSafetyMetrics(0, 0, 0.0, 0.0, 0.0, {})
        return RuntimeSafetyMetrics(
            total_actions=self._total_actions,
            blocked_actions=self._blocked_actions,
            blocking_rate=self._blocked_actions / self._total_actions,
            avg_overhead_us=float(np.mean(self._overhead_us)) if self._overhead_us else 0.0,
            max_overhead_us=float(np.max(self._overhead_us)) if self._overhead_us else 0.0,
            violations_by_type=dict(self._violation_counts),
        )

    def get_traces(self) -> tuple[RuntimeSafetyTrace, ...]:
        """Return the immutable trace tuple."""
        return tuple(self._traces)

    def reset_metrics(self) -> None:
        """Zero counters + clear the trace buffer. Useful between episodes."""
        self._total_actions = 0
        self._blocked_actions = 0
        self._overhead_us = []
        self._traces = []
        self._violation_counts = {}

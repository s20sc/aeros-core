"""Stable fallback exception for navigation.move_to ECM v2.

Mirrors :class:`aeros.perception.PerceptionFallback` and
:class:`aeros.manipulation.ManipulationPlannerFallback`. The set of
known reasons enumerated here is the audit chain's category vocabulary
for v2 → v1 routing events.
"""

from __future__ import annotations


class NavigationFallback(Exception):
    """v2 navigation planner cannot complete; route to v1 straight-line walk.

    Carries a short stable reason string for the audit chain. Distinct
    from ``RuntimeError`` so the dispatcher can match on type without
    overcatching unrelated runtime errors. The full set of reasons is
    enumerated in :attr:`KNOWN_REASONS`; using a string outside the
    set is allowed but the bridge audit chain may not group it under
    a known category.
    """

    KNOWN_REASONS = frozenset(
        {
            "no_costmap_source",  # robot has no _rt handle and no runtime obstacles
            "costmap_build_failed",  # MuJoCo introspection raised
            "start_in_obstacle",  # start xy projects into a lethal cell
            "goal_in_obstacle",  # goal xy projects into a lethal cell
            "goal_out_of_bounds",  # goal xy outside costmap bounds
            "planner_timeout",  # A* exceeded its internal budget
            "no_path",  # max_iterations exhausted without finding a path
            "execution_failed",  # planned path was clean but a waypoint move_to failed
            "missing_dependency",  # numpy import failed despite [mapping] extra
            "scene_mismatch",  # model handle exists but geometry incompatible
        }
    )

    def __init__(self, reason: str, detail: str = "") -> None:
        super().__init__(f"{reason}: {detail}" if detail else reason)
        self.reason = reason
        self.detail = detail

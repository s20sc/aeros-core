"""Obstacle representations consumed by the navigation A* planner.

Mirrors :class:`aeros.manipulation.ObstacleSpec` but in the
planar (x, y) frame the navigation costmap uses. The default obstacle
set comes from MuJoCo geom introspection on the active sim backend
(:mod:`aeros.sim.go2_robot` exposes ``_rt`` with the geom arrays).
:class:`ObstacleSpec` is the runtime-side hook for obstacles that
arrive from perception (e.g. the  detection pipeline produces
an ``object_pose`` + ``bbox_2d`` that the v2 ECM may want to register
as a transient AABB before planning).

Plain dataclass — no numpy dependency — so this module stays
top-level-importable in the default install. Heavy symbols
(``Costmap``, ``AStarPlanner``) are deferred via
:mod:`aeros.navigation.__init__`'s PEP 562 ``__getattr__``.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ObstacleSpec:
    """A planar runtime obstacle described as an axis-aligned bounding box.

    Parameters:
      name: human-readable identifier; surfaces in the audit trail.
      position: ``(x, y)`` centre in metres, world frame. Z is ignored
        — the costmap is a 2-D occupancy grid for the workshop floor.
      half_extents: ``(hx, hy)`` axis-aligned half-extents in metres.
        The planner treats this as a conservative bounding box;
        non-axis-aligned obstacles inflate to their AABB.
    """

    name: str
    position: tuple[float, float]
    half_extents: tuple[float, float]

    def __post_init__(self) -> None:
        if any(h <= 0 for h in self.half_extents):
            raise ValueError(
                f"ObstacleSpec {self.name!r}: half_extents must all be > 0, got {self.half_extents}"
            )

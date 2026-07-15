"""Obstacle representations consumed by the manipulation planner.

The default obstacle set comes from the live MuJoCo model — geoms
with non-zero ``contype`` already participate in collision and need
no explicit registration. :class:`ObstacleSpec` is the runtime-side
hook for obstacles that arrive from perception (e.g. the
detection pipeline produces an ``object_pose`` + ``bbox_2d`` that
the v2 ECM may want to register as a transient mocap geom before
planning).

The v2 planner uses obstacles only as a *count*: the planner reports
``obstacles_considered`` in its v2 response, summing the model geom
count plus any runtime-injected specs. Active injection of new geoms
into a live ``MjModel`` is out of scope for v2 (would require a model
recompile or a pre-allocated mocap pool); the v2 ECM passes runtime
obstacles to the planner so it can include them in the metric, and
a future v3 may add the actual geom-injection path.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ObstacleSpec:
    """A runtime obstacle described in robot base frame.

    Parameters:
      name: human-readable identifier; surfaces in the audit trail.
      position: ``(x, y, z)`` centre in metres, robot base frame.
      half_extents: ``(hx, hy, hz)`` axis-aligned half-extents in
        metres. The planner treats this as a conservative bounding
        box; non-axis-aligned obstacles inflate to their AABB.
    """

    name: str
    position: tuple[float, float, float]
    half_extents: tuple[float, float, float]

    def __post_init__(self) -> None:
        if any(h <= 0 for h in self.half_extents):
            raise ValueError(
                f"ObstacleSpec {self.name!r}: half_extents must all be > 0, got {self.half_extents}"
            )

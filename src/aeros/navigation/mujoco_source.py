"""MuJoCo geom → :class:`ObstacleSpec` enumerator for navigation costmap.

The bridge's Go2 sim backend exposes ``self._rt`` (a ``MuJoCoRuntime``
wrapping ``mujoco.MjModel`` + ``mujoco.MjData``). This module reads
those handles and produces planar :class:`ObstacleSpec` AABBs for every
geom that participates in collision physics — the costmap builder
rasterises them onto a 2-D occupancy grid.

Imports MuJoCo lazily (inside the function body) so the
:mod:`aeros.navigation` package's PEP 562 deferral keeps working — a
default-install ``import aeros.navigation`` does not pull MuJoCo even
through this submodule.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import numpy as np

from aeros.navigation.obstacles import ObstacleSpec

if TYPE_CHECKING:
    pass

logger = logging.getLogger(__name__)


def obstacles_from_mujoco(rt: object) -> list[ObstacleSpec]:
    """Enumerate non-floor, non-zero-contype geoms as planar AABBs.

    Each geom's world-frame AABB is computed from
    ``data.geom_xpos[gid]`` (centre) and ``model.geom_size[gid]``
    (per-axis half-extents for boxes; for cylinders / spheres / capsules
    the radius extends in xy and a heuristic chooses the planar
    half-extent). Geoms of type ``mjGEOM_PLANE`` are skipped (the
    floor); geoms with ``contype == 0`` are skipped (visual-only).

    Returns:
      list of :class:`ObstacleSpec`. Empty when the model has no
      qualifying geoms (a bare robot model with no scene around it).

    Raises:
      RuntimeError: when ``rt`` is missing the ``model`` or ``data``
        attributes (a stub or partial wrapper); the dispatcher
        catches and re-raises as ``NavigationFallback("scene_mismatch")``.
    """
    try:
        import mujoco
    except ImportError as exc:
        raise ImportError(
            "MuJoCo is not installed; install with `pip install aeros[sim]`",
        ) from exc

    model = getattr(rt, "model", None)
    data = getattr(rt, "data", None)
    if model is None or data is None:
        raise RuntimeError(
            f"obstacles_from_mujoco: runtime handle {type(rt).__name__} has no "
            f"model/data attributes; cannot enumerate geoms",
        )

    n_geom = int(model.ngeom)
    plane_type = int(mujoco.mjtGeom.mjGEOM_PLANE)

    obstacles: list[ObstacleSpec] = []
    for gid in range(n_geom):
        if int(model.geom_contype[gid]) == 0:
            continue
        gtype = int(model.geom_type[gid])
        if gtype == plane_type:
            continue

        pos = np.asarray(data.geom_xpos[gid], dtype=np.float64)
        size = np.asarray(model.geom_size[gid], dtype=np.float64)
        # MuJoCo geom sizes by type:
        #   BOX:       (hx, hy, hz)
        #   SPHERE:    (radius, _, _)
        #   CAPSULE:   (radius, half_length, _)
        #   CYLINDER:  (radius, half_length, _)
        #   ELLIPSOID: (rx, ry, rz)
        #   MESH:      bbox half-extents fall out of geom_aabb (not always populated)
        # We compute the geom's body-local axis-aligned half-extents
        # ``(lx, ly, lz)`` and then rotate them into world frame using
        # ``data.geom_xmat[gid]`` to obtain the planar world-frame AABB.
        # Ignoring the rotation undercovers rotated boxes /
        # cylinders / ellipsoids in the workshop scene so A* may plan
        # through what looks empty but is occupied.
        if gtype == int(mujoco.mjtGeom.mjGEOM_BOX):
            lx, ly, lz = float(size[0]), float(size[1]), float(size[2])
        elif gtype == int(mujoco.mjtGeom.mjGEOM_SPHERE):
            r = float(size[0])
            lx = ly = lz = r
        elif gtype == int(mujoco.mjtGeom.mjGEOM_CYLINDER):
            # Local: cylinder along z, radius=size[0], half_length=size[1].
            # Bounding box around the cylinder is (r, r, half_length).
            lx = ly = float(size[0])
            lz = float(size[1])
        elif gtype == int(mujoco.mjtGeom.mjGEOM_CAPSULE):
            # Capsule = cylinder + two hemispherical caps; total length
            # along z is 2*(half_length + radius). Bound conservatively.
            r = float(size[0])
            lx = ly = r
            lz = float(size[1]) + r
        elif gtype == int(mujoco.mjtGeom.mjGEOM_ELLIPSOID):
            lx, ly, lz = float(size[0]), float(size[1]), float(size[2])
        elif gtype == int(mujoco.mjtGeom.mjGEOM_MESH):
            # Best effort: read geom_aabb if populated, else fall back to
            # size[0] as an isotropic radius. geom_aabb shape is (n_geom, 6)
            # = (cx, cy, cz, hx, hy, hz) in body-local frame.
            try:
                aabb = np.asarray(model.geom_aabb[gid], dtype=np.float64)
                lx = float(aabb[3])
                ly = float(aabb[4])
                lz = float(aabb[5])
            except (AttributeError, IndexError):
                fallback = float(size[0]) if float(size[0]) > 0 else 0.05
                lx = ly = lz = fallback
        else:
            # Unknown / hfield / sdf — skip rather than guessing.
            continue

        # World-frame planar AABB half-extents of the rotated body-local
        # box: ``world_h_i = sum_j |R[i,j]| * l_j``. This is the standard
        # axis-aligned bounding box of an arbitrarily rotated box; for
        # spheres / ellipsoids / cylinders we conservatively bound the
        # geom inside its body-local box first, so a rotated cylinder
        # whose axis tilts into the planar plane gets its full length
        # projected onto x-y (which is the costmap-correctness condition).
        try:
            xmat_flat = np.asarray(data.geom_xmat[gid], dtype=np.float64)
            xmat = xmat_flat.reshape(3, 3)
        except (AttributeError, ValueError):
            # No orientation data — treat as identity (axis-aligned).
            xmat = np.eye(3, dtype=np.float64)

        abs_R = np.abs(xmat)
        hx = float(abs_R[0, 0] * lx + abs_R[0, 1] * ly + abs_R[0, 2] * lz)
        hy = float(abs_R[1, 0] * lx + abs_R[1, 1] * ly + abs_R[1, 2] * lz)

        if hx <= 0.0 or hy <= 0.0:
            continue

        try:
            name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, gid) or f"geom_{gid}"
        except Exception:  # noqa: BLE001
            name = f"geom_{gid}"

        obstacles.append(
            ObstacleSpec(
                name=name,
                position=(float(pos[0]), float(pos[1])),
                half_extents=(hx, hy),
            ),
        )

    logger.debug(
        "obstacles_from_mujoco: enumerated %d obstacle geoms from %d total",
        len(obstacles),
        n_geom,
    )
    return obstacles

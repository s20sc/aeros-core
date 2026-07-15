"""MuJoCo-backed collision checker for the manipulation planner.

The checker is constructed from a live ``mujoco.MjModel`` (typically
``SimulatedFrankaRobot._rt.model``) and allocates a *scratch*
``mujoco.MjData`` so collision queries do not perturb the live sim
state. Each ``is_config_collision_free`` call:

  1. Writes the candidate qpos into the scratch ``MjData``.
  2. Runs ``mj_kinematics`` + ``mj_collision`` to populate
     ``data.ncon``.
  3. Returns ``ncon == 0``.

Edge checks discretise at the configured step size and short-circuit
on the first colliding sample. Both methods bump
``collision_check_count`` so the planner can report
``collision_checks`` in the v2 ECM response without each caller
threading their own counter.

mujoco is imported lazily — ``import aeros.manipulation`` (and
therefore the v2 ECM module-level imports) must stay safe under
default install. A missing mujoco at construction time raises
:class:`aeros.manipulation.ManipulationPlannerFallback` with reason
``missing_dependency``.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any

import numpy as np

from aeros.manipulation import ManipulationPlannerFallback

if TYPE_CHECKING:
    from numpy.typing import NDArray

logger = logging.getLogger(__name__)


class MuJoCoCollisionChecker:
    """Stateful MuJoCo collision checker built around a scratch MjData.

    Parameters:
      model: a ``mujoco.MjModel`` (the live ``_rt.model`` is fine —
        the checker only writes into its own scratch MjData).
      arm_qpos_indices: indices of the planned-DOF qpos elements.
        Callers pass ``range(7)`` for the Franka arm; the gripper
        finger DOFs are left at whatever the live state had so the
        held-cup attach offset stays consistent.
    """

    # MuJoCo's soft-contact solver tolerates small penetrations as part
    # of the constraint formulation; a settled sim can carry ~0.5–1 mm of
    # geometric overlap that the planner should treat as free space, not
    # as a hard collision. Anything deeper than the threshold is a real
    # collision the planner must reject.
    _PENETRATION_TOLERANCE_M = 0.002

    def __init__(
        self,
        model: Any,
        *,
        arm_qpos_indices: tuple[int, ...] = (0, 1, 2, 3, 4, 5, 6),
        seed_qpos: NDArray[np.float64] | None = None,
        penetration_tolerance_m: float = _PENETRATION_TOLERANCE_M,
    ) -> None:
        try:
            import mujoco
        except ImportError as exc:
            raise ManipulationPlannerFallback(
                "missing_dependency",
                f"mujoco import failed: {exc}",
            ) from exc

        self._mj = mujoco
        self._model = model
        self._arm_indices = np.asarray(arm_qpos_indices, dtype=np.int64)

        try:
            self._scratch = mujoco.MjData(model)
        except Exception as exc:  # noqa: BLE001 — MuJoCo can raise many internal errors
            raise ManipulationPlannerFallback(
                "model_clone_failed",
                f"mujoco.MjData(model) raised {type(exc).__name__}: {exc}",
            ) from exc

        if seed_qpos is not None:
            n = min(len(seed_qpos), self._scratch.qpos.shape[0])
            self._scratch.qpos[:n] = seed_qpos[:n]

        self._penetration_tolerance = float(penetration_tolerance_m)
        self._count = 0

    @property
    def collision_check_count(self) -> int:
        return self._count

    def reset_count(self) -> None:
        self._count = 0

    def is_config_collision_free(self, qpos: NDArray[np.float64]) -> bool:
        """Return True iff every contact is shallower than the soft-contact tolerance.

        MuJoCo's soft-contact solver allows ~0.5–1 mm of geometric
        overlap on a settled state. A planner that treats every
        ``ncon > 0`` as a hard collision gets stuck on the live sim's
        own settled state. The tolerance is configurable per-checker;
        the default 2 mm matches MuJoCo's default contact margin.
        """
        self._count += 1
        # Write the planned-DOF subset; rest of the scratch qpos was seeded
        # at construction time (typically the live home pose).
        self._scratch.qpos[self._arm_indices] = qpos
        self._mj.mj_kinematics(self._model, self._scratch)
        self._mj.mj_collision(self._model, self._scratch)
        ncon = int(self._scratch.ncon)
        if ncon == 0:
            return True
        # Reject only on contacts deeper than the tolerance (more
        # negative `dist` = deeper penetration in MuJoCo's convention).
        for i in range(ncon):
            if float(self._scratch.contact[i].dist) < -self._penetration_tolerance:
                return False
        return True

    def is_edge_collision_free(
        self,
        start: NDArray[np.float64],
        end: NDArray[np.float64],
        step: float,
    ) -> bool:
        """Discretise the edge at ``step`` resolution; reject on first contact."""
        diff = end - start
        dist = float(np.linalg.norm(diff))
        if dist == 0.0:
            return self.is_config_collision_free(start)
        n_steps = max(int(np.ceil(dist / step)), 1)
        for i in range(1, n_steps + 1):
            alpha = i / n_steps
            sample = start + alpha * diff
            if not self.is_config_collision_free(sample):
                return False
        return True

    def count_obstacle_geoms(self) -> int:
        """Return the number of model geoms with non-zero ``contype``.

        The v2 ECM uses this for the ``obstacles_considered`` field —
        callers can add their runtime obstacle count on top.
        """
        contypes = np.asarray(self._model.geom_contype)
        return int(np.count_nonzero(contypes))

    def ee_xyz_at_qpos(
        self,
        qpos: NDArray[np.float64],
        ee_body_name: str,
    ) -> NDArray[np.float64]:
        """Forward-kinematic EE position at a candidate arm qpos.

        Uses the same scratch ``MjData`` the collision checker owns, so
        no perturbation of the live sim. Returns a (3,) world-frame
        xyz vector. Raises ``KeyError`` if ``ee_body_name`` is not in
        the model. Does not bump ``collision_check_count`` — this is
        FK, not collision.
        """
        body_id = self._mj.mj_name2id(
            self._model,
            self._mj.mjtObj.mjOBJ_BODY,
            ee_body_name,
        )
        if body_id < 0:
            raise KeyError(f"unknown body name: {ee_body_name!r}")
        self._scratch.qpos[self._arm_indices] = qpos
        self._mj.mj_kinematics(self._model, self._scratch)
        return np.array(self._scratch.xpos[body_id], copy=True)

    def reseed(self, qpos: NDArray[np.float64]) -> None:
        """Update the scratch ``MjData`` baseline qpos (e.g. between calls).

        The seed governs the gripper / non-arm DOF state used during
        collision queries; bumping it after a grasp keeps the held-cup
        offset realistic.
        """
        n = min(len(qpos), self._scratch.qpos.shape[0])
        self._scratch.qpos[:n] = qpos[:n]

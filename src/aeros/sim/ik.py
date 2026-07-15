"""Damped-least-squares inverse kinematics for the AEROS sim layer.

Levenberg-Marquardt IK over a subset of the robot's qpos vector. Position-only
for the 4a MVP (orientation ignored); orientation tracking lands when the
Robot ABC starts taking pose targets in 4c.

Typical use, embedded in `SimulatedFrankaRobot.move_to(...)`:

    rt = MuJoCoRuntime.from_path("panda.xml")
    arm_indices = list(range(7))            # 7 hinge joints, ignore fingers
    target_xyz = np.array([0.5, 0.0, 0.3])
    new_qpos = solve_position_ik(
        rt, ee_body="hand", arm_indices=arm_indices, target_xyz=target_xyz,
        seed=rt.read_state().qpos,
    )
    rt.set_qpos(new_qpos)

The solver does NOT step the simulator. It computes a target qpos using
forward kinematics + Jacobians; the caller is responsible for stepping the
sim with the new ctrl values produced from it.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from numpy.typing import NDArray

    from aeros.sim.mujoco_runtime import MuJoCoRuntime

logger = logging.getLogger(__name__)


class IKConvergenceError(RuntimeError):
    """Raised when the solver does not reach the position tolerance within max_iter.

    The exception message includes the final residual; callers (Robot.move_to)
    can surface this as a deny verdict so the LLM/operator knows the planned
    pose was not reachable rather than getting silent garbage joint angles.
    """


@dataclass(frozen=True)
class IKResult:
    """Outcome of a successful IK solve."""

    qpos: NDArray[np.float64]
    iterations: int
    final_error: float


def solve_position_ik(
    rt: MuJoCoRuntime,
    *,
    ee_body: str,
    arm_indices: list[int],
    target_xyz: NDArray[np.float64],
    seed: NDArray[np.float64],
    dof_indices: list[int] | None = None,
    max_iter: int = 200,
    tol: float = 1e-3,
    damping: float = 0.05,
    step_clip: float = 0.2,
) -> IKResult:
    """Solve for arm joint angles that place `ee_body` at `target_xyz`.

    Args:
        rt: Live MuJoCoRuntime; the solver mutates rt.data internally for FK
            (it restores the seed before returning, but interleaved use from
            another thread should hold rt's lock externally).
        ee_body: Name of the body whose origin we steer to the target.
        arm_indices: qpos indices the solver may modify (e.g. [0..6] for the
            Franka arm, leaving gripper fingers fixed).
        target_xyz: Desired end-effector world position.
        seed: Initial qpos guess; usually the robot's current state. Length nq.
        dof_indices: velocity-space (nv) indices of the same joints, used to
            slice the Jacobian columns. Defaults to `arm_indices` — correct for
            a fixed-base arm where nq == nv (the Franka). For a floating-base
            robot (the G1's free pelvis joint occupies qpos[0:7] but dof[0:6])
            qpos and dof addresses differ, so the caller passes the joints'
            `jnt_dofadr` here while `arm_indices` carries their `jnt_qposadr`.
        max_iter: Hard cap on solver iterations.
        tol: Position-error norm threshold for success (meters).
        damping: Levenberg-Marquardt damping; higher = more stable, slower.
        step_clip: Per-iteration max joint delta (radians) for stability.

    Returns:
        IKResult with the solved qpos and convergence stats.

    Raises:
        IKConvergenceError if no qpos reaches `tol` within `max_iter`.
    """
    import mujoco

    if seed.shape != (rt.nq,):
        raise ValueError(f"seed shape mismatch: expected ({rt.nq},), got {seed.shape}")
    if not arm_indices:
        raise ValueError("arm_indices must not be empty")
    if dof_indices is not None and len(dof_indices) != len(arm_indices):
        raise ValueError(
            f"dof_indices/arm_indices length mismatch: {len(dof_indices)} vs {len(arm_indices)}"
        )

    body_id = mujoco.mj_name2id(rt.model, mujoco.mjtObj.mjOBJ_BODY, ee_body)
    if body_id < 0:
        raise KeyError(f"unknown body name: {ee_body!r}")

    # Save original state so we can restore it before returning.
    saved_qpos = np.array(rt.data.qpos, copy=True)

    try:
        qpos = np.array(seed, copy=True)
        rt.data.qpos[:] = qpos
        mujoco.mj_forward(rt.model, rt.data)

        jac_pos = np.zeros((3, rt.nv))
        q_idx = np.asarray(arm_indices, dtype=int)
        v_idx = np.asarray(arm_indices if dof_indices is None else dof_indices, dtype=int)

        for it in range(max_iter):
            current = np.array(rt.data.xpos[body_id], copy=True)
            error = target_xyz - current
            err_norm = float(np.linalg.norm(error))
            if err_norm < tol:
                return IKResult(qpos=qpos, iterations=it, final_error=err_norm)

            # Position-only Jacobian; jac_rot ignored.
            mujoco.mj_jacBody(rt.model, rt.data, jac_pos, None, body_id)
            jac_arm = jac_pos[:, v_idx]  # 3 x len(arm_indices)

            # Damped least-squares: dq = J^T (J J^T + lambda^2 I)^-1 e
            jjt = jac_arm @ jac_arm.T
            reg = (damping**2) * np.eye(3)
            try:
                dq_arm = jac_arm.T @ np.linalg.solve(jjt + reg, error)
            except np.linalg.LinAlgError:  # pragma: no cover — DLS is well-conditioned
                logger.debug("IK linear solve failed at iter %d; bailing", it)
                break

            # Clip step for stability so we don't jump across singularities.
            step_norm = float(np.linalg.norm(dq_arm))
            if step_norm > step_clip:
                dq_arm = dq_arm * (step_clip / step_norm)

            qpos[q_idx] += dq_arm
            rt.data.qpos[:] = qpos
            mujoco.mj_forward(rt.model, rt.data)

        # Did not converge.
        final = np.array(rt.data.xpos[body_id], copy=True)
        final_err = float(np.linalg.norm(target_xyz - final))
        raise IKConvergenceError(
            f"IK did not converge within {max_iter} iterations: "
            f"final_error={final_err:.4f}m, target={target_xyz.tolist()}, "
            f"reached={final.tolist()}",
        )
    finally:
        rt.data.qpos[:] = saved_qpos
        mujoco.mj_forward(rt.model, rt.data)

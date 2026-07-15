"""SimulatedUnitreeGo2Robot — quadruped backend implementing the Robot ABC.

Demo-grade locomotion: the Go2 model is loaded from
`robot_descriptions.go2_mj_description` (Unitree's own MJCF, mirrored
into the local cache by robot_descriptions). The robot's "stand" keyframe
puts it in a neutral pose; `move_to` translates the floating base from
its current xy to a target xy in a series of MuJoCo steps so Rerun shows
smooth motion. There is no real gait controller — leg joints stay at the
home pose during translation. A full locomotion stack (CPG / RL policy /
MPC) is future work; the demo's purpose is to show that the SAME bridge
governance and SAME `Robot` ABC drive a fundamentally different
morphology.

Manipulation methods (grasp / release) return success=False with a
"not supported by this morphology" reason so an LLM proposing a
manipulator capability against this backend gets a clean refusal at
the executor rather than a cryptic AttributeError.

Investor demo angle: pick this backend with AEROS_ROBOT_BACKEND=go2
and the same `aeros_request` / `aeros_quick_command` produces a
quadruped walking instead of a Franka grasping. Belief 5 ("any
backend") goes from a sentence to a screen.
"""

from __future__ import annotations

import asyncio
import logging
import math
import os
import time
from typing import TYPE_CHECKING

import numpy as np

from aeros.interfaces import (
    GraspResult,
    JointStates,
    MoveResult,
    Position,
    ReleaseResult,
    Robot,
)
from aeros.sim.mujoco_runtime import MuJoCoRuntime
from aeros.sim.rerun_bridge import RerunBridge, ViewerMode

if TYPE_CHECKING:
    from numpy.typing import NDArray

logger = logging.getLogger(__name__)

# The Go2 free joint occupies qpos[0:7] (xyz + quat). Translation lives in 0:3.
_BASE_QPOS_X = 0
_BASE_QPOS_Y = 1
_BASE_QPOS_Z = 2

# How fast the base translates per second (m/s) during a move_to. Real Go2
# tops out around 3.7 m/s; the demo runs intentionally slow so the operator
# can see the motion in the Rerun timeline.
_DEMO_LINEAR_SPEED_MS = 0.4

# How many MuJoCo steps to take per chunk of motion. ~10 ms physics steps;
# at 0.4 m/s a 1m walk takes ~250 steps.
_STEP_BATCH = 5

# Trot gait parameters. Diagonal pairs (FL+RR vs FR+RL) alternate at
# 2 Hz; each step lifts the foot ~0.07 m and swings the thigh forward
# by ~0.3 rad. The numbers are tuned for visual readability in Rerun,
# not biomechanical accuracy. A real locomotion controller (CPG /
# MPC / RL) would replace this — that's deferred to future work.
_GAIT_FREQ_HZ = 2.0
_THIGH_SWING_AMP = 0.30  # radians forward of home during swing
_CALF_LIFT_AMP = 0.50  # radians of calf retraction at peak of swing
_HOME_THIGH = 0.9
_HOME_CALF = -1.8

# Joint actuator order matches MJCF: FL_hip, FL_thigh, FL_calf,
# FR_hip, FR_thigh, FR_calf, RL_hip, RL_thigh, RL_calf, RR_hip,
# RR_thigh, RR_calf. Diagonal pairs:
_PAIR_A_LEGS = (0, 3)  # FL + RR (joint indices into per-leg-tuple)
_PAIR_B_LEGS = (1, 2)  # FR + RL


def _trot_leg_targets(stride_phase: float) -> tuple[tuple[float, float], ...]:
    """Compute (thigh, calf) targets for each of the 4 legs at a given stride phase.

    Returns a 4-tuple of (thigh_rad, calf_rad), ordered FL, FR, RL, RR.
    Stride phase is normalised to [0, 1); pair A swings during [0, 0.5),
    pair B swings during [0.5, 1.0).
    """
    legs: list[tuple[float, float]] = []
    leg_phases = (
        stride_phase,  # FL — pair A
        (stride_phase + 0.5) % 1.0,  # FR — pair B
        (stride_phase + 0.5) % 1.0,  # RL — pair B
        stride_phase,  # RR — pair A
    )
    for phase in leg_phases:
        if phase < 0.5:
            # Swing phase: lift + forward swing, sin curve so smooth at endpoints.
            swing_t = phase / 0.5  # normalise to [0, 1)
            lift = math.sin(math.pi * swing_t)
            thigh = _HOME_THIGH - _THIGH_SWING_AMP * lift
            calf = _HOME_CALF + _CALF_LIFT_AMP * lift
        else:
            # Stance phase: stay near home pose.
            thigh = _HOME_THIGH
            calf = _HOME_CALF
        legs.append((thigh, calf))
    return tuple(legs)


class SimulatedUnitreeGo2Robot(Robot):
    """MuJoCo-backed Unitree Go2 quadruped (demo locomotion).

    Implements the Robot ABC so the bridge orchestrator and ECM registry
    don't need to know the backend morphology. `move_to` walks the base;
    `grasp` / `release` return failure since a Go2 has no manipulator.
    """

    def __init__(
        self,
        *,
        viewer_mode: ViewerMode = "none",
        application_id: str = "aeros-go2",
    ) -> None:
        try:
            from robot_descriptions.loaders.mujoco import load_robot_description
        except ImportError as exc:
            raise RuntimeError(
                "robot_descriptions not installed; install with `pip install -e .[sim]`",
            ) from exc

        if os.environ.get("AEROS_SKIP_GIT_CLONE") == "1":
            _cache_dir = os.path.expanduser(
                os.environ.get(
                    "ROBOT_DESCRIPTIONS_CACHE",
                    "~/.cache/robot_descriptions",
                ),
            )
            _go2_xml = os.path.join(
                _cache_dir,
                "mujoco_menagerie",
                "unitree_go2",
                "go2.xml",
            )

            import mujoco as _mujoco

            model = _mujoco.MjModel.from_xml_path(_go2_xml)
        else:
            model = load_robot_description("go2_mj_description")
        self._rt = MuJoCoRuntime(model)
        self._rerun = RerunBridge.start(application_id=application_id, mode=viewer_mode)
        self._healthy = True
        self._reset_to_home()

    # ----- internals ----- #

    def _reset_to_home(self) -> None:
        """Reset to the model's keyframe-0 (standing pose) and seed actuators."""
        self._rt.reset()
        if self._rt.model.nkey > 0:
            self._rt.set_qpos(np.array(self._rt.model.key_qpos[0], copy=True))
        # Seed actuator commands so the legs hold the standing pose. Free
        # joint occupies qpos[0:7], so the leg joints start at qpos[7:].
        ctrl = self._rt.read_state().qpos[7 : 7 + self._rt.nu].astype(np.float64, copy=True)
        self._rt.set_ctrl(ctrl)
        # Static geometry first so the 3D viewport shows the quadruped mesh;
        # log_state then animates body Transform3D over it.
        self._rerun.log_geometry(self._rt)
        self._rerun.log_state(self._rt)
        logger.info("SimulatedUnitreeGo2Robot reset to standing pose")

    def _base_xyz(self) -> NDArray[np.float64]:
        state = self._rt.read_state()
        return state.qpos[_BASE_QPOS_X : _BASE_QPOS_Z + 1].astype(np.float64, copy=True)

    # ----- Robot ABC ----- #

    async def move_to(self, position: Position) -> MoveResult:
        """Translate the base to (x, y, z=current). Z target is informational only.

        Walks at _DEMO_LINEAR_SPEED_MS along the straight line from the current
        base xyz to the target xy. Z target ignored — the floor keeps the base
        at standing height. Logs every batch to Rerun so the operator sees a
        smooth trajectory, not a teleport.
        """
        start = self._base_xyz()
        target = np.array([position.x, position.y, start[2]], dtype=np.float64)
        delta = target - start
        distance = float(np.linalg.norm(delta[:2]))
        self._rerun.log_target(target, label="base_target")

        if distance < 1e-3:
            return MoveResult(
                success=True,
                actual_position=Position(x=float(start[0]), y=float(start[1]), z=float(start[2])),
                duration=0.0,
            )

        # Straight-line interpolation in xy. Step count chosen so the linear
        # speed approximately matches _DEMO_LINEAR_SPEED_MS.
        timestep = float(self._rt.model.opt.timestep)
        total_walk_seconds = distance / _DEMO_LINEAR_SPEED_MS
        n_steps = max(1, int(total_walk_seconds / timestep / _STEP_BATCH))
        unit = delta / n_steps
        unit[2] = 0.0  # don't fly

        wall_t0 = time.monotonic()
        try:
            for i in range(n_steps):
                state = self._rt.read_state()
                qpos = state.qpos.copy()
                qpos[_BASE_QPOS_X] += unit[0]
                qpos[_BASE_QPOS_Y] += unit[1]

                # Trot phase advances at _GAIT_FREQ_HZ. Total elapsed sim
                # time at this iteration = i * _STEP_BATCH * timestep.
                sim_time = i * _STEP_BATCH * timestep
                stride_phase = (sim_time * _GAIT_FREQ_HZ) % 1.0
                leg_targets = _trot_leg_targets(stride_phase)
                # qpos[7..18] are the 12 leg joints in MJCF order:
                #   FL_hip, FL_thigh, FL_calf, FR_hip, FR_thigh, FR_calf,
                #   RL_hip, RL_thigh, RL_calf, RR_hip, RR_thigh, RR_calf
                # _trot_leg_targets returns 4 (thigh, calf) pairs in the
                # same FL/FR/RL/RR order; hip stays at home (0).
                for leg_idx, (thigh, calf) in enumerate(leg_targets):
                    base = 7 + leg_idx * 3
                    qpos[base + 0] = 0.0  # hip — no abduction during trot
                    qpos[base + 1] = thigh
                    qpos[base + 2] = calf

                self._rt.set_qpos(qpos)
                # Forward-mode kinematics only — skip the dynamics step so the
                # animated qpos isn't overridden by gravity / contact forces.
                # A real gait would integrate dynamics; we want a clean visual
                # for the demo without a full MPC controller.
                if hasattr(self._rt, "forward"):
                    self._rt.forward()
                self._rerun.log_state(self._rt)
                # Yield to the event loop so the bridge stays responsive.
                await asyncio.sleep(0)
        except Exception:  # noqa: BLE001 — surface to caller
            logger.exception("Go2 move_to failed")
            actual = self._base_xyz()
            return MoveResult(
                success=False,
                actual_position=Position(
                    x=float(actual[0]), y=float(actual[1]), z=float(actual[2])
                ),
                duration=time.monotonic() - wall_t0,
            )

        actual = self._base_xyz()
        elapsed = time.monotonic() - wall_t0
        self._rerun.log_text(
            f"move_to ok (Δxy={distance * 100:.1f}cm in {elapsed:.2f}s)",
            level="info",
        )
        # Treat a base position within 5 cm of the requested xy as success.
        # Z is intentionally not part of the success check for a quadruped.
        err = float(np.linalg.norm(actual[:2] - target[:2]))
        return MoveResult(
            success=err < 0.05,
            actual_position=Position(x=float(actual[0]), y=float(actual[1]), z=float(actual[2])),
            duration=elapsed,
        )

    async def grasp(self, target: str) -> GraspResult:
        """A quadruped has no gripper. Refuse cleanly."""
        self._rerun.log_text(
            f"grasp({target}) refused — Go2 has no manipulator",
            level="warn",
        )
        return GraspResult(success=False, force_applied=0.0, object_id=None)

    async def release(self) -> ReleaseResult:
        """Symmetric refusal for release."""
        return ReleaseResult(success=False)

    async def get_joint_states(self) -> JointStates:
        state = self._rt.read_state()
        names: list[str] = []
        positions: list[float] = []
        for i in range(self._rt.model.njnt):
            try:
                import mujoco

                name = mujoco.mj_id2name(self._rt.model, mujoco.mjtObj.mjOBJ_JOINT, i)
            except Exception:  # noqa: BLE001
                name = None
            if name:
                names.append(name)
                # Joint 0 is the free joint (7 DoF), subsequent joints are 1 DoF.
                # Build positions in joint order; for the free joint surface the
                # base xyz only (the quaternion is informational).
                if i == 0:
                    positions.append(float(state.qpos[_BASE_QPOS_X]))
                else:
                    qpos_idx = 7 + (i - 1)
                    positions.append(
                        float(state.qpos[qpos_idx]) if qpos_idx < len(state.qpos) else 0.0
                    )
        return JointStates(names=tuple(names), positions=tuple(positions))

    async def get_position(self) -> Position:
        xyz = self._base_xyz()
        return Position(x=float(xyz[0]), y=float(xyz[1]), z=float(xyz[2]))

    async def stop(self) -> None:
        """Hold current pose. Same idea as Franka stop — clamp ctrl to qpos."""
        state = self._rt.read_state()
        if self._rt.nu > 0:
            ctrl = state.qpos[7 : 7 + self._rt.nu].astype(np.float64, copy=True)
            self._rt.set_ctrl(ctrl)
        self._rerun.log_text("stop", level="warn")

    async def is_healthy(self) -> bool:
        return self._healthy

    def shutdown(self) -> None:
        """Idempotent — release Rerun + drop runtime references."""
        if not self._healthy:
            return
        self._healthy = False
        self._rerun.shutdown()

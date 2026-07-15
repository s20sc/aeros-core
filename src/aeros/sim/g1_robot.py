"""SimulatedUnitreeG1Robot — humanoid backend implementing the Robot ABC.

The G1 MJCF (29 actuated DoF, floating-base pelvis) is loaded from
`robot_descriptions.g1_mj_description`. Two keyframes ship in the
upstream `scene_mjx.xml`: `home` (the policy's standing default) and
`knees_bent`. We use `home`.

Two motion paths coexist:

* `move_to` — kinematic teleport along a straight xy line via
  `mj_forward` (no dynamics). Cheap, deterministic, used until
  navigation is routed through the locomotion policy. Leg / arm joints stay at the home pose during translation
  — the base just slides.
* `apply_twist(vx, vy, vyaw, duration_s)` — drives a learned ONNX
  bipedal locomotion policy under MuJoCo's control callback. Real
  joint motion, real walking. Borrows dimos's pre-trained weights at
  `bridge/configs/g1_policy.onnx` (Apache-2.0). Activated only inside
  apply_twist's scope — `set_mjcb_control(None)` is called on exit so
  the policy never fights `move_to`'s kinematic updates.

Unlike Go2, G1 has arms, so `grasp` / `release` return
`success=True` placeholders rather than the Go2 morphology-refusal
path. Full humanoid manipulation (dual-arm IK + contact / grip) is
future work; what the framework promises today is that an LLM
proposing a manipulator capability against this backend gets a clean
result, not an AttributeError.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import logging
import time
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from aeros.governance.runtime_safety import RuntimeSafety, RuntimeSafetyMetrics
from aeros.interfaces import (
    GraspResult,
    JointStates,
    MoveResult,
    Position,
    ReleaseResult,
    Robot,
)
from aeros.sim.g1_scene import (
    G1_LEFT_ARM_JOINTS,
    G1_LEFT_EE_BODY,
    G1_RIGHT_ARM_JOINTS,
    G1_RIGHT_EE_BODY,
    build_fixed_base_g1,
    g1_with_hands_path,
)
from aeros.sim.ik import IKConvergenceError, solve_position_ik
from aeros.sim.mujoco_runtime import MuJoCoRuntime
from aeros.sim.onnx_locomotion import (
    G1_ACTION_SCALE,
    G1_CTRL_DT,
    G1_DRIFT_COMPENSATION,
    G1_N_SUBSTEPS,
    G1_SIM_DT,
    G1OnnxController,
    TwistCommand,
)
from aeros.sim.rerun_bridge import RerunBridge, ViewerMode

if TYPE_CHECKING:
    from numpy.typing import NDArray

logger = logging.getLogger(__name__)

# Low-level bimanual control channel (mirrors the Franka VLA channel). A
# governed VLA-ECM observes the scene, asks an out-of-process inference sidecar
# for a low-level action chunk, then feeds each action through apply(). The
# action carries TWO Cartesian end-effector linear velocities (m/s, world
# frame): components [0:3] drive the LEFT hand, [3:6] the RIGHT hand — for a
# dual-arm task such as one-hand-bottle / one-hand-cup pouring. BOTH halves are
# mediated by RuntimeSafety before they touch the actuators, so a policy's raw
# output can never drive either arm past the contract-declared envelope.
_VLA_CONTROL_DT_S = 0.1  # control period each apply() integrates the velocity over
_VLA_APPLY_SUBSTEPS = 20  # MuJoCo mj_step iterations per apply()
_OBS_IMAGE_WIDTH = 256
_OBS_IMAGE_HEIGHT = 256
# Camera the observation RGB is rendered from when the loaded scene supplies it
# (the tabletop demo scene); falls back to the free camera otherwise.
_OBS_CAMERA_NAME = "demo_cam"


@dataclass(frozen=True)
class _ArmChannel:
    """Resolved index bundle for one of the G1's two arms.

    qpos_idx / dof_idx differ on the floating-base model (the free pelvis joint
    occupies qpos[0:7] but dof[0:6]); the IK solver needs both. act_idx maps
    each arm joint to the position actuator that commands it.
    """

    side: str
    ee_body: str
    ee_body_id: int
    qpos_idx: tuple[int, ...]
    dof_idx: tuple[int, ...]
    act_idx: tuple[int, ...]


# Repo-bundled policy weights. Resolved relative to the AEROS
# package root so it works whether installed editable from the repo or
# vendored into a downstream wheel layout that preserves
# `bridge/configs/g1_policy.onnx`.
_DEFAULT_POLICY_PATH = Path(__file__).resolve().parents[3] / "bridge" / "configs" / "g1_policy.onnx"

# The G1 free joint occupies qpos[0:7] (xyz + quat wxyz). Translation
# lives in 0:3; the actuated DoF (12 leg + 3 waist + 14 arm = 29)
# follow at qpos[7:36].
_BASE_QPOS_X = 0
_BASE_QPOS_Y = 1
_BASE_QPOS_Z = 2
_FREE_JOINT_QPOS = 7

# How fast the base translates per second (m/s) during a move_to. Real
# G1 walks ~1.5 m/s; the demo runs intentionally slow so the operator
# can see the motion in the Rerun timeline.
_DEMO_LINEAR_SPEED_MS = 0.4

# How many MuJoCo steps to take per chunk of motion. ~2 ms physics
# steps; at 0.4 m/s a 1m walk is ~250 batches.
_STEP_BATCH = 5

# A move_to is considered to have arrived when the xy residual is
# under this threshold. Z is ignored — the floor keeps the pelvis at
# standing height.
_MOVE_TOLERANCE_M = 0.05


class SimulatedUnitreeG1Robot(Robot):
    """MuJoCo-backed Unitree G1 humanoid (demo locomotion + arm placeholders).

    Implements the Robot ABC so the bridge orchestrator and ECM
    registry don't need to know the backend morphology. `move_to`
    translates the floating base; `grasp` / `release` are placeholder
    success paths so the bipedal-with-arms morphology is observable
    to the executor (a Go2 backend would refuse).
    """

    def __init__(
        self,
        *,
        viewer_mode: ViewerMode = "none",
        application_id: str = "aeros-g1",
        policy_path: Path | str | None = None,
        mjcf_path: Path | str | None = None,
        fixed_base: bool = False,
        safety: RuntimeSafety | None = None,
    ) -> None:
        try:
            from robot_descriptions.g1_mj_description import MJCF_PATH  # noqa: F401
        except ImportError as exc:
            raise RuntimeError(
                "robot_descriptions not installed; install with `pip install -e .[sim]`",
            ) from exc

        import mujoco

        # Two construction modes:
        #   locomotion (default) — floating-base scene_mjx.xml + ONNX bipedal
        #     policy, the existing move_to / apply_twist path.
        #   manipulation (fixed_base=True or an explicit mjcf_path) — the
        #     pelvis is pinned so the two arms can be driven by the bimanual
        #     observe()/apply() low-level channel without the humanoid
        #     toppling. No locomotion policy is wired in this mode.
        self._manipulation = bool(fixed_base or mjcf_path is not None)
        self._safety = safety
        self._home_qpos: NDArray[np.float64] | None = None
        self._home_ctrl: NDArray[np.float64] | None = None
        self._twist = TwistCommand()
        self._policy: G1OnnxController | None = None

        if self._manipulation:
            source = Path(mjcf_path) if mjcf_path is not None else g1_with_hands_path()
            if fixed_base:
                model, self._home_qpos, self._home_ctrl = build_fixed_base_g1(source)
            else:
                model = mujoco.MjModel.from_xml_path(str(source))
            self._has_locomotion_scene = False
        else:
            # Prefer scene_mjx.xml (ships the imu_in_pelvis sensors the
            # locomotion policy needs); fall back to stock g1.xml so the
            # backend still loads on a pinned/older menagerie cache where
            # scene_mjx is absent — apply_twist will then be unavailable but
            # move_to keeps working.
            scene_mjx = Path(MJCF_PATH).parent / "scene_mjx.xml"
            if scene_mjx.exists():
                mjcf_to_load = str(scene_mjx)
                self._has_locomotion_scene = True
            else:
                mjcf_to_load = MJCF_PATH
                self._has_locomotion_scene = False
                logger.warning(
                    "scene_mjx.xml not found at %s; falling back to %s. "
                    "apply_twist will be disabled.",
                    scene_mjx,
                    MJCF_PATH,
                )
            # Honour mujoco's recommended sim timestep for the bundled policy.
            # The G1 ONNX policy was trained at 2 ms physics, 20 ms control.
            model = mujoco.MjModel.from_xml_path(mjcf_to_load)
            if self._has_locomotion_scene:
                model.opt.timestep = G1_SIM_DT

        self._rt = MuJoCoRuntime(model)
        self._rerun = RerunBridge.start(application_id=application_id, mode=viewer_mode)
        self._held_object: str | None = None
        self._healthy = True
        # Per-arm RuntimeSafety clamp tally for the bimanual channel — the shared
        # RuntimeSafety metrics cannot attribute a clamp to a side, so the two
        # arms are counted here. Proves a governed episode clamped BOTH arms, not
        # just the one the single-arm layout would have driven.
        self._arm_clamp_counts: dict[str, int] = {"left": 0, "right": 0}

        # Lazily-built offscreen renderer for observe(with_image=True), pinned
        # to one OS thread because the EGL/GLX context is thread-affine.
        self._render_executor: concurrent.futures.ThreadPoolExecutor | None = (
            concurrent.futures.ThreadPoolExecutor(max_workers=1, thread_name_prefix="g1-render")
        )
        self._renderer: Any | None = None
        self._renderer_dims: tuple[int, int] | None = None
        cam_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, _OBS_CAMERA_NAME)
        self._obs_cam: int | str = _OBS_CAMERA_NAME if cam_id >= 0 else -1

        # Resolve the two arm channels (qpos/dof/actuator indices + EE body).
        # Done by joint name so it works on both the floating-base locomotion
        # model and the fixed-base manipulation model.
        self._left_arm = self._resolve_arm("left", G1_LEFT_ARM_JOINTS, G1_LEFT_EE_BODY)
        self._right_arm = self._resolve_arm("right", G1_RIGHT_ARM_JOINTS, G1_RIGHT_EE_BODY)

        if not self._manipulation:
            # Best-effort policy construction. Failure (missing weights,
            # onnxruntime issue, sensor name mismatch) demotes the backend
            # to teleport-only — preserving the v0.9.0 PASS/FAIL contract.
            resolved_policy_path = (
                Path(policy_path) if policy_path is not None else _DEFAULT_POLICY_PATH
            )
            if self._has_locomotion_scene and resolved_policy_path.exists():
                try:
                    self._policy = self._construct_policy(resolved_policy_path)
                    logger.info(
                        "G1 ONNX locomotion policy loaded from %s",
                        resolved_policy_path,
                    )
                except Exception as exc:  # noqa: BLE001 — broad catch is intentional
                    logger.warning(
                        "G1OnnxController construction failed (%s); apply_twist will be disabled.",
                        exc,
                    )

        self._reset_to_home()

    # ----- internals ----- #

    def _resolve_arm(self, side: str, joint_names: tuple[str, ...], ee_body: str) -> _ArmChannel:
        import mujoco

        m = self._rt.model
        joint_to_actuator: dict[int, int] = {}
        for a in range(m.nu):
            if m.actuator_trntype[a] == mujoco.mjtTrn.mjTRN_JOINT:
                joint_to_actuator[int(m.actuator_trnid[a, 0])] = a

        qpos_idx: list[int] = []
        dof_idx: list[int] = []
        act_idx: list[int] = []
        for jn in joint_names:
            jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, jn)
            if jid < 0:
                raise RuntimeError(f"G1 model is missing arm joint {jn!r}")
            if jid not in joint_to_actuator:
                raise RuntimeError(f"G1 arm joint {jn!r} has no position actuator")
            qpos_idx.append(int(m.jnt_qposadr[jid]))
            dof_idx.append(int(m.jnt_dofadr[jid]))
            act_idx.append(joint_to_actuator[jid])

        bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, ee_body)
        if bid < 0:
            raise RuntimeError(f"G1 model is missing end-effector body {ee_body!r}")
        return _ArmChannel(
            side=side,
            ee_body=ee_body,
            ee_body_id=int(bid),
            qpos_idx=tuple(qpos_idx),
            dof_idx=tuple(dof_idx),
            act_idx=tuple(act_idx),
        )

    def _construct_policy(self, policy_path: Path) -> G1OnnxController:
        import mujoco

        home_id = mujoco.mj_name2id(self._rt.model, mujoco.mjtObj.mjOBJ_KEY, "home")
        if home_id < 0:
            raise RuntimeError(
                "scene_mjx.xml is missing the 'home' keyframe required by the "
                "ONNX policy's default-angle baseline."
            )
        default_angles = np.array(self._rt.model.key_qpos[home_id][7:])
        return G1OnnxController(
            policy_path=str(policy_path),
            default_angles=default_angles,
            ctrl_dt=G1_CTRL_DT,
            n_substeps=G1_N_SUBSTEPS,
            action_scale=G1_ACTION_SCALE,
            twist=self._twist,
            drift_compensation=G1_DRIFT_COMPENSATION,
        )

    def _reset_to_home(self) -> None:
        """Reset to the model's home keyframe and seed actuators.

        Both `g1.xml`'s 'stand' and `scene_mjx.xml`'s 'home' keyframes
        live at index 0 with both qpos and ctrl populated; copy ctrl
        directly (the arm joints have non-zero defaults — e.g.
        shoulder pitch=0.2, elbow=1.28).
        """
        self._rt.reset()
        if self._manipulation and self._home_qpos is not None:
            # The fixed-base manipulation model has no keyframe (it was dropped
            # with the free joint); seed the standing pose captured at build.
            self._rt.set_qpos(np.array(self._home_qpos, copy=True))
            ctrl = (
                np.array(self._home_ctrl, copy=True)
                if self._home_ctrl is not None
                else np.zeros(self._rt.nu, dtype=np.float64)
            )
        elif self._rt.model.nkey > 0:
            self._rt.set_qpos(np.array(self._rt.model.key_qpos[0], copy=True))
            ctrl = np.array(self._rt.model.key_ctrl[0], copy=True)
        else:
            ctrl = (
                self._rt.read_state()
                .qpos[_FREE_JOINT_QPOS : _FREE_JOINT_QPOS + self._rt.nu]
                .astype(np.float64, copy=True)
            )
        self._rt.set_ctrl(ctrl)
        self._rerun.log_geometry(self._rt)
        self._rerun.log_state(self._rt)
        logger.info("SimulatedUnitreeG1Robot reset to home pose")

    def _base_xyz(self) -> NDArray[np.float64]:
        state = self._rt.read_state()
        return state.qpos[_BASE_QPOS_X : _BASE_QPOS_Z + 1].astype(np.float64, copy=True)

    # ----- learned-policy locomotion ----- #

    @property
    def has_policy(self) -> bool:
        """True iff apply_twist is wired (policy loaded + scene supports it)."""
        return self._policy is not None

    async def apply_twist(self, vx: float, vy: float, vyaw: float, duration_s: float) -> None:
        """Drive the G1 with a body-frame Twist for `duration_s` seconds of sim time.

        Wires the bundled ONNX bipedal policy into MuJoCo's control
        callback for the duration, sets the Twist command, runs
        `mj_step` at 2 ms physics per tick, and restores the callback
        + zeros the Twist on exit. Yields to the event loop every
        `_STEP_BATCH` ticks so concurrent FastAPI handlers can serve
        in parallel.

        Raises RuntimeError if the policy was not loaded at __init__
        time (e.g. scene_mjx.xml or g1_policy.onnx missing) — callers
        should check `has_policy` before scheduling.
        """
        if self._policy is None:
            raise RuntimeError(
                "G1 ONNX locomotion policy not loaded; cannot apply_twist. "
                "Confirm bridge/configs/g1_policy.onnx and scene_mjx.xml "
                "are available at construction time."
            )

        import mujoco

        sim_dt = float(self._rt.model.opt.timestep)
        # Buffer the twist deadline a fraction past loop end so the
        # policy never reads zeros mid-step due to monotonic-clock
        # rounding at the boundary.
        self._twist.set(vx, vy, vyaw, duration_s + 0.5)
        mujoco.set_mjcb_control(self._policy.get_control)
        wall_t0 = time.monotonic()
        try:
            n_ticks = max(1, int(duration_s / sim_dt))
            for tick in range(n_ticks):
                mujoco.mj_step(self._rt.model, self._rt.data)
                if (tick + 1) % _STEP_BATCH == 0:
                    self._rerun.log_state(self._rt)
                    await asyncio.sleep(0)
            # Final state log so the last frame lands in Rerun.
            self._rerun.log_state(self._rt)
        finally:
            mujoco.set_mjcb_control(None)
            self._twist.clear()
        elapsed = time.monotonic() - wall_t0
        self._rerun.log_text(
            f"twist ok (vx={vx:.2f}, vy={vy:.2f}, vyaw={vyaw:.2f}, "
            f"dt={duration_s:.2f}s wall={elapsed:.2f}s)",
            level="info",
        )

    # ----- low-level bimanual control channel ----- #

    def configure_safety(self, safety: RuntimeSafety) -> None:
        """Install / replace the RuntimeSafety envelope that mediates apply().

        A governed VLA-ECM derives the envelope (force / velocity / workspace)
        from its contract x the active env policy and installs it here before
        the closed loop starts, so every apply() this episode — for BOTH arms —
        is clamped to the contract-declared bound rather than the construction
        default.
        """
        self._safety = safety

    def get_safety_metrics(self) -> RuntimeSafetyMetrics | None:
        """Return RuntimeSafetyMetrics if a safety layer is wired, else None."""
        if self._safety is None:
            return None
        return self._safety.get_metrics()

    @property
    def arm_clamp_counts(self) -> dict[str, int]:
        """How many apply() commands RuntimeSafety clamped, per arm, since reset."""
        return dict(self._arm_clamp_counts)

    def reset_safety_metrics(self) -> None:
        if self._safety is not None:
            self._safety.reset_metrics()
        self._arm_clamp_counts = {"left": 0, "right": 0}

    def _arm_ee_xyz(self, arm: _ArmChannel) -> NDArray[np.float64]:
        return self._rt.body_xpos(arm.ee_body)

    def _command_arm(self, arm: _ArmChannel, target_qpos_full: NDArray[np.float64]) -> None:
        """Drive one arm's position actuators toward an IK solution.

        Only the arm's actuator slots are touched; every other command (legs,
        torso, the other arm) is preserved at its current value so a one-arm
        update never disturbs the rest of the body.
        """
        ctrl = self._rt.read_state().ctrl.copy()
        for j, act in enumerate(arm.act_idx):
            ctrl[act] = float(target_qpos_full[arm.qpos_idx[j]])
        self._rt.set_ctrl(ctrl)

    def _apply_one_arm(
        self, arm: _ArmChannel, cmd_vel: NDArray[np.float64], safety: RuntimeSafety
    ) -> dict[str, Any]:
        """Clamp one arm's Cartesian-velocity command, then drive it via IK.

        Returns the per-arm proposed/executed actions, whether the safety layer
        clamped, and the violation tag. The actuator command is staged here; the
        single shared mj_step happens once after BOTH arms are staged.
        """
        ee_before = self._arm_ee_xyz(arm)
        proposed = np.zeros(6, dtype=np.float64)
        proposed[:3] = cmd_vel
        safe, was_blocked, info = safety.enforce(
            proposed,
            ee_before,
            step=0,
            ecm_name=f"g1_bimanual.apply.{arm.side}",
        )
        if was_blocked:
            self._arm_clamp_counts[arm.side] += 1

        target = ee_before + safe[:3] * _VLA_CONTROL_DT_S
        # Defense in depth: enforce() safe-stops a non-finite action to zero, so
        # target is finite here; guard anyway so a non-finite command can never
        # become a non-finite IK target — hold pose instead.
        if not np.all(np.isfinite(target)):
            logger.warning("g1 apply: non-finite IK target for %s arm; holding pose", arm.side)
            target = ee_before.copy()

        seed = self._rt.read_state().qpos
        try:
            ik = solve_position_ik(
                self._rt,
                ee_body=arm.ee_body,
                arm_indices=list(arm.qpos_idx),
                dof_indices=list(arm.dof_idx),
                target_xyz=target,
                seed=seed,
            )
            self._command_arm(arm, ik.qpos)
        except IKConvergenceError:
            logger.debug("g1 apply: IK did not converge for %s arm; holding pose", arm.side)

        return {
            "proposed_action": [float(x) for x in proposed[:3].tolist()],
            "executed_action": [float(x) for x in safe[:3].tolist()],
            "clamped": bool(was_blocked),
            "violation": info.get("violation"),
        }

    async def observe(self, *, with_image: bool = False) -> dict[str, Any]:
        """Return a low-level bimanual observation for closed-loop VLA control.

        Proprioception is always present: both hands' world xyz and both arms'
        7 joint positions. When ``with_image`` is set, an RGB frame from the
        scene's demo camera (or the free camera) is included. This is the obs a
        VLA-ECM ships to its inference sidecar each control step; the sidecar
        returns an action chunk that flows back through apply().
        """
        left = self._arm_ee_xyz(self._left_arm)
        right = self._arm_ee_xyz(self._right_arm)
        state = self._rt.read_state()
        midpoint = (left + right) * 0.5
        proprio = {
            "left_ee_xyz": [float(v) for v in left],
            "right_ee_xyz": [float(v) for v in right],
            # Single-EE field (midpoint of the two hands) so a backend-agnostic
            # policy/sidecar that reads proprio.ee_xyz works unmodified.
            "ee_xyz": [float(v) for v in midpoint],
            "left_joint_positions": [float(state.qpos[i]) for i in self._left_arm.qpos_idx],
            "right_joint_positions": [float(state.qpos[i]) for i in self._right_arm.qpos_idx],
        }
        obs: dict[str, Any] = {"proprio": proprio}
        if with_image:
            rgb = self._render_observation_rgb()
            if rgb is not None:
                obs["rgb"] = rgb
        return obs

    async def apply(
        self,
        low_level_action: NDArray[np.float64] | list[float] | tuple[float, ...],
    ) -> dict[str, Any]:
        """Apply ONE bimanual low-level action, each arm clamped by RuntimeSafety.

        ``low_level_action[0:3]`` is the LEFT hand's desired Cartesian linear
        velocity (m/s, world frame); ``[3:6]`` is the RIGHT hand's. BOTH halves
        pass through ``RuntimeSafety.enforce`` **before** they touch the
        actuators — a policy's raw output never drives either arm directly. A
        3-component action drives the left arm only (the right holds), but is
        still split so the right arm's zero command is clamped too. Each clamped
        velocity is integrated over one control period into a Cartesian target,
        solved to joint space per-arm, commanded, and a single shared step
        advances the sim. Returns per-arm proposed/executed actions, the clamp
        flags, both hands' resulting pose, and the active envelope limits.

        Fail-safe: if no contract envelope was installed via
        :meth:`configure_safety`, a default RuntimeSafety is created on first
        use so an unconfigured robot still cannot actuate a raw action.
        """
        if self._safety is None:
            self._safety = RuntimeSafety()

        action = np.asarray(low_level_action, dtype=np.float64).reshape(-1)
        if action.shape[0] < 3:
            raise ValueError(
                f"low_level_action needs >=3 components (got {action.shape[0]})",
            )
        bimanual = np.zeros(6, dtype=np.float64)
        bimanual[: min(6, action.shape[0])] = action[:6]

        left_res = self._apply_one_arm(self._left_arm, bimanual[0:3], self._safety)
        right_res = self._apply_one_arm(self._right_arm, bimanual[3:6], self._safety)

        await asyncio.sleep(0)
        self._rt.step(n=_VLA_APPLY_SUBSTEPS)
        self._rerun.log_state(self._rt)

        left_after = self._arm_ee_xyz(self._left_arm)
        right_after = self._arm_ee_xyz(self._right_arm)
        midpoint = (left_after + right_after) * 0.5
        violations = [r["violation"] for r in (left_res, right_res) if r["violation"]]

        return {
            "proposed_action": [float(x) for x in bimanual.tolist()],
            "left": left_res,
            "right": right_res,
            "clamped": bool(left_res["clamped"] or right_res["clamped"]),
            "violation": violations[0] if violations else None,
            "left_ee_xyz": [float(v) for v in left_after],
            "right_ee_xyz": [float(v) for v in right_after],
            # Single-EE field kept for the backend-agnostic governed VLA loop,
            # which traces res["ee_xyz"]; the midpoint of the two hands.
            "ee_xyz": [float(v) for v in midpoint],
            "force_limit_n": float(self._safety.force_limit_n),
            "max_velocity_ms": float(self._safety.max_velocity_ms),
            "force_per_velocity": float(self._safety.force_per_velocity),
        }

    def _render_observation_rgb(self) -> NDArray[np.uint8] | None:
        """Best-effort offscreen RGB for observe(with_image=True).

        Returns None (rather than raising) if no offscreen GL context is
        available, so a headless deploy without EGL still observes proprio.
        """
        executor = self._render_executor
        if executor is None:
            return None
        try:
            return executor.submit(self._render_rgb_on_worker).result()
        except Exception as exc:  # noqa: BLE001 — perception is best-effort
            logger.warning("g1 observe: RGB render failed (%s); proprio-only", exc)
            return None

    def _render_rgb_on_worker(self) -> NDArray[np.uint8]:
        import mujoco

        model = self._rt.model
        dims = (_OBS_IMAGE_HEIGHT, _OBS_IMAGE_WIDTH)
        if self._renderer is not None and self._renderer_dims != dims:
            self._renderer.close()
            self._renderer = None
        if self._renderer is None:
            self._renderer = mujoco.Renderer(
                model, height=_OBS_IMAGE_HEIGHT, width=_OBS_IMAGE_WIDTH
            )
            self._renderer_dims = dims
        with self._rt._lock:  # noqa: SLF001 — same-module shared lock
            self._rt._mj.mj_forward(model, self._rt._data)  # noqa: SLF001
            self._renderer.update_scene(self._rt.data, camera=self._obs_cam)
            rgb = self._renderer.render()
        return np.ascontiguousarray(rgb)

    # ----- Robot ABC ----- #

    async def move_to(self, position: Position) -> MoveResult:
        """Translate the base to (x, y, z=current). Z target is informational only.

        Walks at _DEMO_LINEAR_SPEED_MS along the straight line from the
        current base xyz to the target xy. Z target is ignored — the
        floor keeps the pelvis at standing height. Logs every batch to
        Rerun so the operator sees a smooth trajectory, not a teleport.
        Forward kinematics only — dynamics are skipped so the prescribed
        pose isn't overridden by gravity / contact forces (a real
        bipedal locomotion stack would replace this).
        """
        if self._manipulation:
            # The fixed-base manipulation model has no free pelvis joint, so the
            # base-translation qpos writes below would corrupt arm joints. Base
            # locomotion is not available in this mode — the channel here is the
            # bimanual observe()/apply().
            here = await self.get_position()
            logger.warning("G1 move_to called in fixed-base manipulation mode; no-op")
            return MoveResult(success=False, actual_position=here, duration=0.0)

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

        timestep = float(self._rt.model.opt.timestep)
        total_walk_seconds = distance / _DEMO_LINEAR_SPEED_MS
        n_steps = max(1, int(total_walk_seconds / timestep / _STEP_BATCH))
        unit = delta / n_steps
        unit[2] = 0.0  # don't fly

        wall_t0 = time.monotonic()
        try:
            for _ in range(n_steps):
                state = self._rt.read_state()
                qpos = state.qpos.copy()
                qpos[_BASE_QPOS_X] += unit[0]
                qpos[_BASE_QPOS_Y] += unit[1]
                self._rt.set_qpos(qpos)
                if hasattr(self._rt, "forward"):
                    self._rt.forward()
                self._rerun.log_state(self._rt)
                await asyncio.sleep(0)
        except Exception:  # noqa: BLE001 — surface to caller
            logger.exception("G1 move_to failed")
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
        err = float(np.linalg.norm(actual[:2] - target[:2]))
        return MoveResult(
            success=err < _MOVE_TOLERANCE_M,
            actual_position=Position(x=float(actual[0]), y=float(actual[1]), z=float(actual[2])),
            duration=elapsed,
        )

    async def grasp(self, target: str) -> GraspResult:
        """Placeholder grasp for the humanoid morphology.

        G1 has two 7-DoF arms with rubber hands; full dual-arm IK and
        contact-driven grip detection are future work. Return
        success=True so an LLM proposing a manipulator capability
        against this backend reaches the executor without an
        AttributeError or a morphology refusal — the framework promise
        is "humanoid has arms, capability is observable".
        """
        self._held_object = target
        self._rerun.log_text(f"grasp({target})", level="info")
        return GraspResult(success=True, force_applied=0.0, object_id=target)

    async def release(self) -> ReleaseResult:
        """Placeholder release. Symmetric with grasp."""
        self._held_object = None
        self._rerun.log_text("release", level="info")
        return ReleaseResult(success=True)

    async def get_joint_states(self) -> JointStates:
        state = self._rt.read_state()
        names: list[str] = []
        positions: list[float] = []
        import mujoco

        for i in range(self._rt.model.njnt):
            name = mujoco.mj_id2name(self._rt.model, mujoco.mjtObj.mjOBJ_JOINT, i)
            if not name:
                continue
            names.append(name)
            # Joint 0 is the floating base (7 DoF); subsequent joints
            # are 1 DoF each. For the free joint we surface the base
            # x position so the count of names matches the count of
            # positions and the array is one-per-joint.
            if i == 0:
                positions.append(float(state.qpos[_BASE_QPOS_X]))
            else:
                qpos_idx = _FREE_JOINT_QPOS + (i - 1)
                positions.append(float(state.qpos[qpos_idx]) if qpos_idx < len(state.qpos) else 0.0)
        return JointStates(names=tuple(names), positions=tuple(positions))

    async def get_position(self) -> Position:
        # Pelvis world xyz — equals the base translation in locomotion mode and
        # the fixed standing position in manipulation mode (no free joint).
        xyz = self._rt.body_xpos("pelvis")
        return Position(x=float(xyz[0]), y=float(xyz[1]), z=float(xyz[2]))

    async def stop(self) -> None:
        """Hold current pose.

        In manipulation mode the position actuators already hold their last
        commanded target, so freezing is a no-op on ctrl. In locomotion mode
        clamp ctrl to the actuated qpos slice (after the 7-DoF free joint).
        """
        if not self._manipulation and self._rt.nu > 0:
            state = self._rt.read_state()
            ctrl = state.qpos[_FREE_JOINT_QPOS : _FREE_JOINT_QPOS + self._rt.nu].astype(
                np.float64, copy=True
            )
            self._rt.set_ctrl(ctrl)
        self._rerun.log_text("stop", level="warn")

    async def is_healthy(self) -> bool:
        return self._healthy

    def shutdown(self) -> None:
        """Idempotent — release Rerun + the offscreen renderer + drop refs."""
        if not self._healthy:
            return
        self._healthy = False
        executor = self._render_executor
        self._render_executor = None
        if executor is not None:
            if self._renderer is not None:
                try:
                    executor.submit(self._renderer.close).result(timeout=5)
                except Exception:  # noqa: BLE001 — best-effort teardown
                    logger.debug("g1 shutdown: renderer close failed", exc_info=True)
                self._renderer = None
            executor.shutdown(wait=True)
        self._rerun.shutdown()

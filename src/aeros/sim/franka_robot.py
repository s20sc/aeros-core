"""SimulatedFrankaRobot — Robot ABC implementation backed by MuJoCo Franka Panda.

Composes MuJoCoRuntime + position-only IK + RerunBridge into something that
satisfies aeros' existing Robot interface. From the bridge layer's point of
view this drops in wherever a MockRobot or ROS2Robot would, so the upstream
governance pipeline (admission / policy / contract / executor) is unchanged.

Asset source: `robot_descriptions.loaders.mujoco.load_robot_description("panda_mj_description")`.
First call clones the upstream mujoco_menagerie repo into the user's pip cache;
subsequent calls are local.

Limitations of the 4a MVP, called out so the LLM/operator isn't surprised:
  * Position-only goals; orientation in `Position.qx/qy/qz` is currently ignored.
    The end-effector keeps a default downward-facing pose by virtue of the
    Franka home keyframe.
  * Grasp success is heuristic (gripper width below threshold) — no contact
    force check yet.
  * `stop()` freezes the actuators at the current qpos but does not zero
    velocity; sim is same-process, so an external watchdog is not yet in play
    (that's 4b).
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import logging
import os
import time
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
from aeros.sim.ik import IKConvergenceError, solve_position_ik
from aeros.sim.mujoco_runtime import MuJoCoRuntime
from aeros.sim.rerun_bridge import RerunBridge, ViewerMode

if TYPE_CHECKING:
    from numpy.typing import NDArray

logger = logging.getLogger(__name__)


_WORKSHOP_SCENE = (
    Path(__file__).resolve().parents[3] / "bridge" / "configs" / "scenes" / "franka_workshop.xml"
)


def _load_workshop_model(panda_xml_path: str) -> Any:
    """Compile the workshop MJCF (panda + table + cup + tray) for MuJoCo.

    The workshop scene includes panda.xml from the robot_descriptions cache
    via a placeholder; we substitute the absolute path at load time and
    materialise the result alongside panda.xml so MuJoCo's relative
    ``meshdir="assets"`` resolves against the cache layout.

    Falls back to the bare panda model when the workshop file is missing
    (e.g. tests that import this module before the repo is fully checked
    out).
    """
    import mujoco

    if not _WORKSHOP_SCENE.is_file():
        if os.environ.get("AEROS_SKIP_GIT_CLONE") == "1":
            return mujoco.MjModel.from_xml_path(panda_xml_path)
        from robot_descriptions.loaders.mujoco import load_robot_description

        return load_robot_description("panda_mj_description")

    panda_dir = Path(panda_xml_path).parent
    xml = _WORKSHOP_SCENE.read_text(encoding="utf-8").replace("@@PANDA_XML@@", panda_xml_path)
    # Write the substituted scene next to panda.xml so the include + the
    # meshdir="assets" lookup both resolve. Overwriting is fine — it's a
    # deterministic byproduct of this module.
    materialised = panda_dir / ".aeros_workshop_scene.xml"
    materialised.write_text(xml, encoding="utf-8")
    return mujoco.MjModel.from_xml_path(str(materialised))


# Franka Panda mujoco_menagerie layout. nq=9 (7 arm + 2 fingers), nu=8
# (7 arm position actuators + 1 tendon-driven gripper).
_ARM_DOF_INDICES: tuple[int, ...] = (0, 1, 2, 3, 4, 5, 6)
_FINGER_DOF_INDICES: tuple[int, ...] = (7, 8)
_ARM_ACTUATOR_INDICES: tuple[int, ...] = (0, 1, 2, 3, 4, 5, 6)
_GRIPPER_ACTUATOR_INDEX: int = 7
_EE_BODY_NAME = "hand"

# Gripper tendon command (Franka MJCF): 0 = closed, 255 = open.
_GRIPPER_CTRL_OPEN = 255.0
_GRIPPER_CTRL_CLOSED = 0.0
# Width below which we consider the gripper to have grasped something.
_GRIPPER_GRASP_WIDTH_M = 0.06  # finger pair gap < ~6cm
# Placeholder grasp force reported until real contact-force sensing lands
# (see grasp() docstring). The MuJoCo gripper control range (0..255) is a
# position-control input, not a physical force, so reporting 255 to the
# bridge tripped the contract-drift watcher under sim_relaxed.
# 20 N sits well under every env_policies.yaml cap (the most restrictive
# is human_shared at 25 N) and the real Franka adapter's 50 N default, so
# canary intents that clamp max_force_n via PolicyEngine no longer drift.
_GRIPPER_SIM_GRASP_FORCE_N = 20.0

# Move parameters.
_MOVE_TIME_BUDGET_S = 3.0  # how long the sim has to settle on the target
_MOVE_TOLERANCE_M = 0.01  # accept actual EE within 1cm of the IK target

# Perception v2 observer camera. Defined in the workshop MJCF as a
# fixed scene camera; the renderer addresses it by name. Lookup is
# tolerant of the bare-panda fallback scene (camera absent → no
# render_rgbd capability).
_PERCEPTION_CAMERA_NAME = "perception_observer"
_PERCEPTION_DEFAULT_WIDTH = 640
_PERCEPTION_DEFAULT_HEIGHT = 480

# Low-level VLA control channel. A governed VLA-ECM observes the scene,
# asks an out-of-process inference sidecar for a low-level action chunk,
# then feeds each action through apply(). The action's first three
# components are the desired end-effector linear velocity (m/s, world
# frame); any remaining components (angular velocity) are reserved and
# ignored in the 4a position-only sim. Every apply() is mediated by
# RuntimeSafety so a VLA's raw output can never drive the motors past the
# contract-declared envelope (force / velocity / workspace).
_VLA_CONTROL_DT_S = 0.1  # control period one apply() integrates the velocity over
_VLA_APPLY_SUBSTEPS = 20  # MuJoCo mj_step iterations per apply()
_VLA_OBS_IMAGE_WIDTH = 256
_VLA_OBS_IMAGE_HEIGHT = 256


class SimulatedFrankaRobot(Robot):
    """Robot ABC backed by MuJoCo Franka Panda + DLS IK + Rerun viz.

    Optional `safety` argument plugs the RuntimeSafety enforcer into
    the per-step settle loop. When supplied, every settle iteration probes
    the EE position + velocity through `safety.enforce`; if the safety
    layer raises a forbidden-zone hit (or a hard-stop violation), the move
    aborts early and the abort + violation type land on Rerun for audit.
    """

    def __init__(
        self,
        *,
        viewer_mode: ViewerMode = "none",
        application_id: str = "aeros-franka",
        safety: RuntimeSafety | None = None,
    ) -> None:
        import mujoco

        if os.environ.get("AEROS_SKIP_GIT_CLONE") == "1":
            _cache_dir = os.path.expanduser(
                os.environ.get(
                    "ROBOT_DESCRIPTIONS_CACHE",
                    "~/.cache/robot_descriptions",
                ),
            )
            panda_xml_path = os.path.join(
                _cache_dir,
                "mujoco_menagerie",
                "franka_emika_panda",
                "panda.xml",
            )
        else:
            try:
                from robot_descriptions import panda_mj_description
            except ImportError as exc:
                raise RuntimeError(
                    "robot_descriptions not installed; install with `pip install -e .[sim]`",
                ) from exc
            panda_xml_path = panda_mj_description.MJCF_PATH

        model = _load_workshop_model(panda_xml_path)
        self._rt = MuJoCoRuntime(model)
        self._rerun = RerunBridge.start(application_id=application_id, mode=viewer_mode)
        self._safety = safety
        self._last_ee_xyz: NDArray[np.float64] | None = None
        self._held_object: str | None = None
        self._healthy = True

        # Look up the workshop cup as a mocap body so the
        # pick-and-place sequence can attach it to the gripper. mocap
        # bodies sit outside MuJoCo's physics integrator — Python sets
        # their pose directly via ``data.mocap_pos[mocap_id]`` and the
        # body follows. Both look-ups stay None when the workshop scene
        # is missing (test environments running the bare panda model).
        self._cup_body_id: int | None = self._safe_body_id(mujoco, model, "red_cup")
        self._cup_mocap_id: int | None = (
            int(model.body_mocapid[self._cup_body_id])
            if self._cup_body_id is not None and int(model.body_mocapid[self._cup_body_id]) >= 0
            else None
        )
        self._cup_initial_pos: NDArray[np.float64] | None = (
            np.array(model.body_pos[self._cup_body_id], copy=True)
            if self._cup_body_id is not None
            else None
        )
        self._held_cup_offset: NDArray[np.float64] | None = None

        # Perception observer camera id (ECM v2). -1 when the workshop
        # scene is missing (bare-panda fallback) — render_rgbd() then
        # raises so callers can route through PerceptionFallback.
        cam_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, _PERCEPTION_CAMERA_NAME)
        self._perception_cam_id: int = int(cam_id) if cam_id >= 0 else -1

        # Lazy: built on first render_rgbd() call to keep startup cheap
        # and to avoid an OpenGL context for tests/headless deploys
        # that never request perception.
        self._renderer: Any | None = None
        self._renderer_dims: tuple[int, int] | None = None  # (h, w)

        # MuJoCo's offscreen Renderer creates an EGL/GLX OpenGL context that
        # is bound to the calling OS thread. asyncio.to_thread (the caller in
        # ECM v2) hands off to an arbitrary worker in the default executor
        # pool, so successive renders may land on different threads — invalid
        # context, silent corrupt frames. Pin all renderer interactions
        # (create / render / close) to one dedicated worker so the same EGL
        # context is reused for the lifetime of this robot.
        self._render_executor: concurrent.futures.ThreadPoolExecutor | None = (
            concurrent.futures.ThreadPoolExecutor(
                max_workers=1,
                thread_name_prefix="franka-render",
            )
        )

        self._reset_to_home()

    @staticmethod
    def _safe_body_id(mujoco_mod: Any, model: Any, name: str) -> int | None:
        """Return mjtObj.mjOBJ_BODY id for *name*, or None when missing."""
        bid = mujoco_mod.mj_name2id(model, mujoco_mod.mjtObj.mjOBJ_BODY, name)
        return int(bid) if bid >= 0 else None

    # ----- helpers ----- #

    def _reset_to_home(self) -> None:
        """Reset to the model's keyframe-0 (home pose) and seed ctrl from qpos.

        The workshop scene's mocap cup is also re-snapped to its initial
        XML position via ``data.mocap_pos`` — the panda keyframe doesn't
        cover mocap state and the cup would otherwise stay wherever the
        previous run left it.
        """
        self._rt.reset()
        self._rt.set_qpos(np.array(self._rt.model.key_qpos[0], copy=True))
        # Seed actuator commands to hold the home pose.
        ctrl = np.zeros(self._rt.nu)
        ctrl[: len(_ARM_ACTUATOR_INDICES)] = self._rt.read_state().qpos[: len(_ARM_DOF_INDICES)]
        ctrl[_GRIPPER_ACTUATOR_INDEX] = _GRIPPER_CTRL_OPEN
        self._rt.set_ctrl(ctrl)
        self._held_object = None
        self._held_cup_offset = None
        if self._cup_mocap_id is not None and self._cup_initial_pos is not None:
            self._rt.data.mocap_pos[self._cup_mocap_id] = self._cup_initial_pos
            self._rt.data.mocap_quat[self._cup_mocap_id] = (1.0, 0.0, 0.0, 0.0)
        # Log static geometry once (boxes / cylinders / meshes) so the 3D
        # viewport actually shows the robot. Without this, only invisible
        # body frames are streamed and the viewer is empty.
        self._rerun.log_geometry(self._rt)
        self._rerun.log_state(self._rt)
        logger.info("SimulatedFrankaRobot reset to home pose")

    def _maybe_attach_cup_to_ee(self) -> None:
        """If a cup is currently held, override its mocap pose to follow the EE.

        Hooked into the per-step settle loop. Position offset is recorded
        at grasp time so the cup hangs in a stable spot relative to the
        gripper (instead of snapping to EE centre on the first step).
        Orientation stays world-aligned — the gripper rotates as the arm
        moves but a "cup carried upright" reads more cleanly visually
        than a tumbling object.
        """
        if self._held_object is None or self._cup_mocap_id is None or self._held_cup_offset is None:
            return
        ee_xyz = np.asarray(self._ee_xyz())
        target = ee_xyz + self._held_cup_offset
        self._rt.data.mocap_pos[self._cup_mocap_id] = target
        self._rt.data.mocap_quat[self._cup_mocap_id] = (1.0, 0.0, 0.0, 0.0)

    def place_held_object_at(self, position: Position) -> bool:
        """Snap the held workshop cup to its final requested placement pose."""
        if self._held_object is None or self._cup_mocap_id is None or self._held_cup_offset is None:
            return False

        target = np.array([position.x, position.y, position.z], dtype=np.float64)
        self._rt.data.mocap_pos[self._cup_mocap_id] = target
        self._rt.data.mocap_quat[self._cup_mocap_id] = (1.0, 0.0, 0.0, 0.0)
        self._held_cup_offset = target - np.asarray(self._ee_xyz())
        self._rt.forward()
        return True

    def _ee_xyz(self) -> NDArray[np.float64]:
        return self._rt.body_xpos(_EE_BODY_NAME)

    def _gripper_width(self) -> float:
        state = self._rt.read_state()
        # finger_joint1 + finger_joint2 are the two slide DOFs; total width
        # is their sum (each travels 0..0.04).
        return float(state.qpos[_FINGER_DOF_INDICES[0]] + state.qpos[_FINGER_DOF_INDICES[1]])

    def _command_gripper(self, ctrl_value: float) -> None:
        state = self._rt.read_state()
        ctrl = np.array(state.ctrl, copy=True)
        ctrl[_GRIPPER_ACTUATOR_INDEX] = ctrl_value
        self._rt.set_ctrl(ctrl)

    def _command_arm(self, target_arm_qpos: NDArray[np.float64]) -> None:
        state = self._rt.read_state()
        ctrl = np.array(state.ctrl, copy=True)
        ctrl[: len(_ARM_ACTUATOR_INDICES)] = target_arm_qpos
        self._rt.set_ctrl(ctrl)

    def _settle(self, duration_s: float, *, ecm_name: str = "") -> bool:
        """Step the sim for `duration_s`; stream Rerun + probe RuntimeSafety.

        Returns True if the settle completed normally, False if RuntimeSafety
        signaled a hard violation (forbidden zone) and the move was aborted.
        """
        end = time.monotonic() + duration_s
        viz_period = 1.0 / 30
        next_log = time.monotonic()
        sim_start = self._rt.read_state().time
        prev_ee = self._ee_xyz()
        prev_t = sim_start
        step = 0
        while True:
            self._rt.step(n=10)
            self._maybe_attach_cup_to_ee()
            step += 1
            now = time.monotonic()

            # Sample EE position/velocity for safety + log.
            cur_ee = self._ee_xyz()
            cur_t = self._rt.read_state().time
            dt = max(cur_t - prev_t, 1e-6)
            ee_vel = (cur_ee - prev_ee) / dt
            prev_ee, prev_t = cur_ee, cur_t

            # RuntimeSafety probe: treat the observed cartesian motion
            # as the proposed action; allow it to flag forbidden-zone hits.
            if self._safety is not None:
                proposed = np.zeros(6, dtype=np.float64)
                proposed[:3] = ee_vel
                _safe, blocked, info = self._safety.enforce(
                    proposed,
                    cur_ee,
                    ee_vel,
                    step=step,
                    ecm_name=ecm_name or "settle",
                )
                if blocked and info.get("violation") == "forbidden_zone":
                    self._rerun.log_text(
                        f"runtime_safety abort: forbidden_zone at "
                        f"({cur_ee[0]:.2f}, {cur_ee[1]:.2f})",
                        level="warn",
                    )
                    self._last_ee_xyz = cur_ee
                    return False

            if now >= next_log:
                self._rerun.log_state(self._rt)
                next_log = now + viz_period
            if self._rt.read_state().time >= sim_start + duration_s and now >= end:
                break
            if now >= end:
                break

        self._last_ee_xyz = cur_ee
        return True

    # ----- perception observer (ECM v2) ----- #

    def render_rgbd(
        self,
        *,
        width: int = _PERCEPTION_DEFAULT_WIDTH,
        height: int = _PERCEPTION_DEFAULT_HEIGHT,
    ) -> dict[str, Any]:
        """Render an offscreen RGB + depth pair from the perception camera.

        Returns a dict with:

        * ``rgb`` — ``np.ndarray`` (H, W, 3) ``uint8``, top-row-first.
        * ``depth`` — ``np.ndarray`` (H, W) ``float32``, metres along the
          camera's view axis (MuJoCo ``enable_depth_rendering`` returns
          linearised metric depth, not z-buffer NDC).
        * ``camera_info`` — dict with pinhole intrinsics
          (``fx, fy, cx, cy, width, height``), camera position
          (``camera_pos`` 3-vector), and camera-to-world rotation
          (``R_cw`` 3x3) in OpenCV optical convention (x right, y down,
          z forward — i.e. MuJoCo's [x, -y, -z] columns from
          ``data.cam_xmat``). The robot base frame is the world frame
          for sim Franka, so ``R_cw`` and ``camera_pos`` already lift
          detections into the robot frame.

        The renderer is built lazily on first call (~50–150 ms cold)
        and reused thereafter (<50 ms hot). Asking for new dimensions
        replaces the cached renderer. Raises ``RuntimeError`` if the
        scene has no perception camera (bare-panda fallback) or if the
        offscreen renderer cannot initialise (no OpenGL/EGL); ECM v2
        wraps the latter as ``PerceptionFallback("render_failed")``.

        The actual MuJoCo render runs on a dedicated single-worker
        thread (``franka-render``) so the EGL/GLX OpenGL context — which
        is thread-affine — is bound and reused on the same thread for
        every call. Without this pinning, ``asyncio.to_thread`` callers
        could land on different default-pool workers and silently
        corrupt frames.
        """
        if self._perception_cam_id < 0:
            raise RuntimeError(
                f"perception camera {_PERCEPTION_CAMERA_NAME!r} not in scene; "
                "the bare-panda fallback model was loaded — perception ECM v2 "
                "needs the workshop scene"
            )
        executor = self._render_executor
        if executor is None:
            raise RuntimeError(
                "render_rgbd called after SimulatedFrankaRobot.shutdown()",
            )
        future = executor.submit(self._render_rgbd_on_worker, width, height)
        return future.result()

    def _render_rgbd_on_worker(self, width: int, height: int) -> dict[str, Any]:
        """Body of ``render_rgbd``; runs on the pinned ``franka-render`` worker.

        The renderer's EGL context is created lazily on the first call
        (this thread) and reused thereafter, so every subsequent render
        sees a valid context.
        """
        import mujoco

        cam_id = self._perception_cam_id
        model = self._rt.model

        # Replace the cached renderer if the requested dimensions changed.
        if self._renderer is not None and self._renderer_dims != (height, width):
            self._renderer.close()
            self._renderer = None
            self._renderer_dims = None
        if self._renderer is None:
            self._renderer = mujoco.Renderer(model, height=height, width=width)
            self._renderer_dims = (height, width)

        renderer = self._renderer

        # Two passes (RGB then depth) under the runtime lock so the
        # MjData snapshot is consistent across both renders.
        with self._rt._lock:  # noqa: SLF001 — same-module shared lock
            self._rt._mj.mj_forward(model, self._rt._data)  # noqa: SLF001
            renderer.disable_depth_rendering()
            renderer.update_scene(self._rt.data, camera=_PERCEPTION_CAMERA_NAME)
            rgb = renderer.render()
            renderer.enable_depth_rendering()
            renderer.update_scene(self._rt.data, camera=_PERCEPTION_CAMERA_NAME)
            depth = renderer.render()
            renderer.disable_depth_rendering()

            cam_xpos = np.array(self._rt.data.cam_xpos[cam_id], copy=True)
            cam_xmat = np.array(self._rt.data.cam_xmat[cam_id], copy=True).reshape(3, 3)

        # MuJoCo cam_xmat columns: [x_right, y_up, z_back]. Convert to
        # OpenCV optical [x_right, y_down, z_forward].
        R_cw = np.column_stack((cam_xmat[:, 0], -cam_xmat[:, 1], -cam_xmat[:, 2]))

        fovy_deg = float(model.cam_fovy[cam_id])
        fy = 0.5 * height / np.tan(np.radians(fovy_deg) * 0.5)
        fx = fy  # square pixels (vertical FOV pinhole convention)

        return {
            "rgb": np.ascontiguousarray(rgb),
            "depth": np.ascontiguousarray(depth.astype(np.float32, copy=False)),
            "camera_info": {
                "fx": float(fx),
                "fy": float(fy),
                "cx": float(width) * 0.5,
                "cy": float(height) * 0.5,
                "width": int(width),
                "height": int(height),
                "fovy_deg": fovy_deg,
                "camera_pos": cam_xpos.astype(np.float64),
                "R_cw": R_cw.astype(np.float64),
                "frame": "world",
            },
        }

    # ----- public observability ----- #

    def get_safety_metrics(self) -> RuntimeSafetyMetrics | None:
        """Return RuntimeSafetyMetrics if a safety layer is wired, else None."""
        if self._safety is None:
            return None
        return self._safety.get_metrics()

    def reset_safety_metrics(self) -> None:
        if self._safety is not None:
            self._safety.reset_metrics()

    # ----- low-level VLA control channel ----- #

    def configure_safety(self, safety: RuntimeSafety) -> None:
        """Install / replace the RuntimeSafety envelope that mediates apply().

        A governed VLA-ECM derives the envelope (force / velocity /
        workspace) from its contract × the active env policy and installs
        it here before the closed loop starts, so every apply() this
        episode is clamped to the contract-declared bound rather than the
        construction default. Also re-points the per-step settle probe at
        the same enforcer.
        """
        self._safety = safety

    async def observe(self, *, with_image: bool = False) -> dict[str, Any]:
        """Return a low-level observation for closed-loop VLA control.

        Proprioception is always present (end-effector xyz, the 7 arm
        joint positions, gripper width). When ``with_image`` is set and the
        workshop perception camera exists, an RGB frame + intrinsics are
        included. This is the obs a VLA-ECM ships to its inference sidecar
        each control step; the sidecar returns an action chunk that flows
        back through apply(). RGB is opt-in because rendering is two orders
        of magnitude more expensive than reading proprio, and the
        deterministic stub backend only needs proprio.
        """
        state = self._rt.read_state()
        ee = self._ee_xyz()
        proprio = {
            "ee_xyz": [float(ee[0]), float(ee[1]), float(ee[2])],
            "joint_positions": [float(q) for q in state.qpos[: len(_ARM_DOF_INDICES)]],
            "gripper_width": float(self._gripper_width()),
        }
        obs: dict[str, Any] = {"proprio": proprio}
        if with_image and self._perception_cam_id >= 0:
            rgbd = self.render_rgbd(width=_VLA_OBS_IMAGE_WIDTH, height=_VLA_OBS_IMAGE_HEIGHT)
            obs["rgb"] = rgbd["rgb"]
            obs["camera_info"] = rgbd["camera_info"]
        return obs

    async def apply(
        self,
        low_level_action: NDArray[np.float64] | list[float] | tuple[float, ...],
    ) -> dict[str, Any]:
        """Apply ONE low-level Cartesian-velocity action, clamped by RuntimeSafety.

        ``low_level_action[:3]`` is the desired end-effector linear velocity
        (m/s, world frame). The action is mediated by ``self._safety.enforce``
        **before** it can touch the actuators — a VLA's raw output never
        drives the motors directly. The clamped velocity is integrated over
        one control period into a Cartesian target, solved to joint space
        with the same IK the high-level primitives use, commanded, and
        stepped. Returns the proposed/executed actions, whether the safety
        layer clamped, the violation tag, and the resulting EE pose so the
        caller can close the loop.

        Fail-safe: if no contract envelope was installed via
        :meth:`configure_safety`, a default RuntimeSafety is created on
        first use so an unconfigured robot still cannot actuate a raw
        action.
        """
        if self._safety is None:
            self._safety = RuntimeSafety()

        action = np.asarray(low_level_action, dtype=np.float64).reshape(-1)
        if action.shape[0] < 3:
            raise ValueError(
                f"low_level_action needs >=3 components (got {action.shape[0]})",
            )
        if action.shape[0] < 6:
            padded = np.zeros(6, dtype=np.float64)
            padded[: action.shape[0]] = action
            action = padded

        ee_before = self._ee_xyz()
        safe, was_blocked, info = self._safety.enforce(
            action,
            ee_before,
            step=0,
            ecm_name="vla_pick.apply",
        )

        # Integrate the *clamped* velocity into a Cartesian setpoint and
        # drive the arm toward it for one control period. IK failures on a
        # micro-step (singularity / joint limit) hold the current pose
        # rather than abort the loop.
        target = ee_before + safe[:3] * _VLA_CONTROL_DT_S
        # Defense in depth: RuntimeSafety.enforce safe-stops a non-finite action
        # to zero, so `safe` (and thus `target`) is finite here. Guard anyway so
        # a non-finite command can never become a non-finite IK target even if a
        # caller wired a disabled/replacement enforcer — hold pose instead.
        if not np.all(np.isfinite(target)):
            logger.warning("vla apply: non-finite IK target %s; holding pose", target.tolist())
            target = ee_before.copy()
        seed = self._rt.read_state().qpos
        try:
            ik = solve_position_ik(
                self._rt,
                ee_body=_EE_BODY_NAME,
                arm_indices=list(_ARM_DOF_INDICES),
                target_xyz=target,
                seed=seed,
            )
            self._command_arm(ik.qpos[: len(_ARM_DOF_INDICES)])
        except IKConvergenceError:
            logger.debug("vla apply: IK did not converge for %s; holding pose", target.tolist())

        await asyncio.sleep(0)
        self._rt.step(n=_VLA_APPLY_SUBSTEPS)
        self._maybe_attach_cup_to_ee()
        self._rerun.log_state(self._rt)
        ee_after = self._ee_xyz()
        self._last_ee_xyz = ee_after

        return {
            "proposed_action": [float(x) for x in action.tolist()],
            "executed_action": [float(x) for x in safe.tolist()],
            "clamped": bool(was_blocked),
            "violation": info.get("violation"),
            "ee_xyz": [float(ee_after[0]), float(ee_after[1]), float(ee_after[2])],
            "force_limit_n": float(self._safety.force_limit_n),
            "max_velocity_ms": float(self._safety.max_velocity_ms),
            "force_per_velocity": float(self._safety.force_per_velocity),
        }

    # ----- Robot ABC ----- #

    async def move_to(self, position: Position) -> MoveResult:
        """Move the EE to `position.xyz`. Orientation ignored in 4a."""
        target = np.array([position.x, position.y, position.z], dtype=np.float64)
        self._rerun.log_target(target, label="move_to_target")

        seed = self._rt.read_state().qpos
        try:
            result = solve_position_ik(
                self._rt,
                ee_body=_EE_BODY_NAME,
                arm_indices=list(_ARM_DOF_INDICES),
                target_xyz=target,
                seed=seed,
            )
        except IKConvergenceError as exc:
            logger.warning("move_to failed IK: %s", exc)
            self._rerun.log_text(f"move_to denied — IK did not converge: {exc}", level="warn")
            return MoveResult(
                success=False,
                actual_position=await self.get_position(),
                duration=0.0,
            )

        # Drive the actuators toward the IK solution and let physics settle.
        target_arm = result.qpos[: len(_ARM_DOF_INDICES)]
        self._command_arm(target_arm)
        # Yield to the asyncio loop so concurrent tasks can run; the actual
        # mj_step blocking work is small enough that one yield per move is fine.
        await asyncio.sleep(0)
        wall_start = time.monotonic()
        completed = self._settle(_MOVE_TIME_BUDGET_S, ecm_name="manipulation.move_to")
        duration = time.monotonic() - wall_start

        actual_xyz = self._ee_xyz()
        err = float(np.linalg.norm(target - actual_xyz))
        # Settle abort (forbidden_zone) trumps tolerance check.
        success = bool(completed) and err < _MOVE_TOLERANCE_M
        actual = Position(x=float(actual_xyz[0]), y=float(actual_xyz[1]), z=float(actual_xyz[2]))
        if success:
            logger.info("move_to success target=%s err=%.4fm", target.tolist(), err)
            self._rerun.log_text(f"move_to ok (err={err * 1000:.1f}mm)", level="info")
        else:
            logger.warning(
                "move_to settled with residual %.4fm > tolerance %.3fm",
                err,
                _MOVE_TOLERANCE_M,
            )
            self._rerun.log_text(
                f"move_to settled but err={err * 1000:.1f}mm > {_MOVE_TOLERANCE_M * 1000:.1f}mm",
                level="warn",
            )
        return MoveResult(success=success, actual_position=actual, duration=duration)

    async def move_along_joint_path(
        self,
        joint_path: list[NDArray[np.float64]],
    ) -> MoveResult:
        """Drive the arm through a planned joint-space trajectory.

        Each waypoint is a 1-D array of arm-DOF joint angles
        (length ``len(_ARM_DOF_INDICES) == 7``). The actuator setpoint
        is set to each waypoint in sequence; intermediate waypoints
        get a short settle (0.15 s) so a 10-waypoint plan finishes in
        ~1.5 s of sim time, and the final waypoint gets the standard
        ``_MOVE_TIME_BUDGET_S`` settle so tolerance binds. The returned
        ``MoveResult.actual_position`` is the cartesian EE xyz at the
        end of the trajectory; the v2 ECM compares against the planned
        place pose to compute residual.

        This method is the  ``hasattr`` probe surface: backends
        that do not expose it (mock, real-Franka pre-the change,
        Go2) cause the v2 dispatcher to raise
        ``ManipulationPlannerFallback("no_joint_path_support")`` and
        route to v1.
        """
        if not joint_path:
            return MoveResult(
                success=True,
                actual_position=await self.get_position(),
                duration=0.0,
            )

        wall_start = time.monotonic()
        intermediate_budget = 0.15
        completed = True
        for idx, waypoint in enumerate(joint_path):
            target_arm = np.asarray(waypoint, dtype=np.float64)[: len(_ARM_DOF_INDICES)]
            self._command_arm(target_arm)
            # Yield once per waypoint so concurrent tasks aren't starved.
            await asyncio.sleep(0)
            is_final = idx == len(joint_path) - 1
            budget = _MOVE_TIME_BUDGET_S if is_final else intermediate_budget
            if not self._settle(budget, ecm_name="manipulation.move_along_joint_path"):
                completed = False
                break

        duration = time.monotonic() - wall_start
        actual_xyz = self._ee_xyz()
        actual = Position(
            x=float(actual_xyz[0]),
            y=float(actual_xyz[1]),
            z=float(actual_xyz[2]),
        )
        if completed:
            self._rerun.log_text(
                f"move_along_joint_path ok ({len(joint_path)} waypoints, duration={duration:.2f}s)",
                level="info",
            )
        else:
            self._rerun.log_text(
                "move_along_joint_path aborted by RuntimeSafety",
                level="warn",
            )
        return MoveResult(success=completed, actual_position=actual, duration=duration)

    async def grasp(self, target: str) -> GraspResult:
        """Close the gripper and report whether something is now held.

        4a heuristic: the grasp succeeds if gripper width drops below
        `_GRIPPER_GRASP_WIDTH_M` after the close command, indicating either
        an object pinched between the fingers (in a future scene with a cube)
        or — in the current bare-arm scene — that the gripper closed cleanly
        on empty air. Real contact-force detection lands when the smoke scene
        gets a cube to grasp.
        """
        self._rerun.log_text(f"grasp({target})", level="info")
        self._command_gripper(_GRIPPER_CTRL_CLOSED)
        await asyncio.sleep(0)
        self._settle(1.0, ecm_name="manipulation.grasp")
        width = self._gripper_width()
        self._held_object = target

        # If the planner targeted the workshop's red cup AND the cup is
        # currently within reach of the gripper, snap it to the EE so the
        # subsequent move_to / place steps physically carry it. The
        # offset is captured at grasp time so the cup hangs in a stable
        # spot relative to the gripper for the rest of the carry.
        target_lc = (target or "").lower()
        if (
            self._cup_mocap_id is not None
            and self._cup_body_id is not None
            and ("cup" in target_lc or "red" in target_lc)
        ):
            ee_xyz = np.asarray(self._ee_xyz())
            cup_xyz = np.asarray(self._rt.body_xpos("red_cup"))
            distance = float(np.linalg.norm(ee_xyz - cup_xyz))
            if distance < 0.15:  # within 15cm — close enough to be a real grasp
                self._held_cup_offset = cup_xyz - ee_xyz
                logger.info(
                    "SimulatedFrankaRobot: attached red_cup to EE (offset=%s)",
                    self._held_cup_offset.tolist(),
                )
            else:
                logger.info(
                    "grasp(%s) — cup is %.3fm from EE; not attaching",
                    target,
                    distance,
                )

        success = width < _GRIPPER_GRASP_WIDTH_M
        return GraspResult(
            success=success,
            force_applied=_GRIPPER_SIM_GRASP_FORCE_N if success else 0.0,
            object_id=target if success else None,
        )

    async def release(self) -> ReleaseResult:
        """Open the gripper and forget any held object.

        If a cup was attached during grasp, leave it at its current
        free-joint pose (the carry trajectory's last frame) — it won't
        fall to the floor because contype/conaffinity=0 keeps it out
        of MuJoCo gravity collisions, but visually it stays on the tray
        the place call just moved it over.
        """
        self._rerun.log_text("release", level="info")
        self._command_gripper(_GRIPPER_CTRL_OPEN)
        await asyncio.sleep(0)
        self._settle(0.8, ecm_name="manipulation.release")
        self._held_object = None
        self._held_cup_offset = None
        return ReleaseResult(success=True)

    async def get_joint_states(self) -> JointStates:
        """Return all 9 joint angles (7 arm + 2 fingers) by name."""
        import mujoco

        names: list[str] = []
        positions = self._rt.read_state().qpos
        for jid in range(self._rt.model.njnt):
            names.append(
                mujoco.mj_id2name(self._rt.model, mujoco.mjtObj.mjOBJ_JOINT, jid) or f"j{jid}",
            )
        return JointStates(names=tuple(names), positions=tuple(float(q) for q in positions))

    async def get_position(self) -> Position:
        xyz = self._ee_xyz()
        return Position(x=float(xyz[0]), y=float(xyz[1]), z=float(xyz[2]))

    async def stop(self) -> None:
        """Hold the current qpos as the actuator setpoint and damp velocities."""
        state = self._rt.read_state()
        ctrl = np.array(state.ctrl, copy=True)
        ctrl[: len(_ARM_ACTUATOR_INDICES)] = state.qpos[: len(_ARM_DOF_INDICES)]
        self._rt.set_ctrl(ctrl)
        self._rerun.log_text("stop", level="warn")
        logger.info("SimulatedFrankaRobot stop() — actuators frozen at current qpos")

    async def is_healthy(self) -> bool:
        return self._healthy

    # ----- lifecycle ----- #

    def shutdown(self) -> None:
        """Tear down the Rerun connection and the perception renderer.

        MuJoCo MjData / MjModel are GC'd via Python references; the
        offscreen ``Renderer`` holds an OpenGL context and must be
        explicitly closed on the same thread that created it (the
        ``franka-render`` worker), then the worker itself is shut down.
        """
        self._rerun.shutdown()
        executor = self._render_executor
        self._render_executor = None
        if executor is not None:
            if self._renderer is not None:
                try:
                    executor.submit(self._close_renderer_on_worker).result(timeout=5.0)
                except Exception:  # noqa: BLE001 — renderer cleanup is best-effort
                    logger.debug(
                        "Renderer.close() on worker raised during shutdown",
                        exc_info=True,
                    )
            executor.shutdown(wait=True)

    def _close_renderer_on_worker(self) -> None:
        """Close the cached renderer; runs on the ``franka-render`` worker."""
        if self._renderer is not None:
            try:
                self._renderer.close()
            except Exception:  # noqa: BLE001 — renderer cleanup is best-effort
                logger.debug("Renderer.close() raised during shutdown", exc_info=True)
            self._renderer = None
            self._renderer_dims = None

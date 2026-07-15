"""Fixed-base G1 manipulation model + tabletop demo scene helpers.

The default G1 backend (``g1_robot.SimulatedUnitreeG1Robot``) loads a
floating-base model so the bundled ONNX bipedal policy can walk it. The
bimanual low-level manipulation channel (``observe`` / ``apply``) wants the
opposite: the pelvis pinned so the two 7-DoF arms can be driven by
Cartesian-velocity IK without the whole humanoid toppling under gravity — the
"fix the lower body, drive the upper body" architecture demo the task calls
out as acceptable.

A floating base cannot be held still by an equality weld (a stiff weld on a
free joint goes unstable; a soft one drifts), so the base is fixed the
deterministic way: the ``floating_base_joint`` freejoint is deleted via
``MjSpec`` and the pelvis body is repositioned at standing height. With the
free joint gone ``nq`` shrinks by 7, so the model's now-mismatched ``stand``
keyframe is dropped too; the arm/leg home angles it carried are captured first
and returned so the caller can re-seed the standing pose.

``g1_with_hands.xml`` (Unitree G1 + three-finger dexterous hands, BSD-3) is
resolved from the ``robot_descriptions`` menagerie cache, mirroring how the
locomotion path resolves its scene.
"""

from __future__ import annotations

import logging
import math
import tempfile
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from aeros.sim.mujoco_runtime import MuJoCoRuntime

if TYPE_CHECKING:
    from numpy.typing import NDArray

    from aeros.sim.render import Controller

logger = logging.getLogger(__name__)

# The two 7-DoF arms, base→tip. Identical in g1.xml, g1_mjx.xml and
# g1_with_hands.xml, so the manipulation channel works on any of them.
G1_LEFT_ARM_JOINTS: tuple[str, ...] = (
    "left_shoulder_pitch_joint",
    "left_shoulder_roll_joint",
    "left_shoulder_yaw_joint",
    "left_elbow_joint",
    "left_wrist_roll_joint",
    "left_wrist_pitch_joint",
    "left_wrist_yaw_joint",
)
G1_RIGHT_ARM_JOINTS: tuple[str, ...] = tuple(
    name.replace("left_", "right_", 1) for name in G1_LEFT_ARM_JOINTS
)

# End-effector bodies the arms steer (the wrist-yaw link carries the palm geom).
G1_LEFT_EE_BODY = "left_wrist_yaw_link"
G1_RIGHT_EE_BODY = "right_wrist_yaw_link"

_PELVIS_BODY = "pelvis"
# Fallback pelvis standing height (m) if the source model ships no keyframe.
_DEFAULT_STAND_HEIGHT_M = 0.793

_G1_PLACEHOLDER = "@@G1_XML@@"
_DEMO_SCENE = (
    Path(__file__).resolve().parents[3] / "bridge" / "configs" / "scenes" / "g1_table_demo.xml"
)
# File name for the placeholder-substituted scene materialised into a private
# temp dir (never the menagerie cache, which may be read-only).
_MATERIALISED_SCENE = "aeros_g1_table_demo_scene.xml"
# Asset subdir g1_with_hands.xml's <compiler meshdir="assets"> points at. The
# materialised scene overrides meshdir to the cache's absolute assets path so
# the meshes resolve even though the scene no longer lives beside them.
_G1_MESHDIR = "assets"


def g1_with_hands_path() -> Path:
    """Absolute path to ``g1_with_hands.xml`` in the robot_descriptions cache."""
    from robot_descriptions.g1_mj_description import MJCF_PATH

    return Path(MJCF_PATH).parent / "g1_with_hands.xml"


def build_fixed_base_g1(
    mjcf_path: str | Path,
) -> tuple[Any, NDArray[np.float64], NDArray[np.float64]]:
    """Compile *mjcf_path* with the pelvis freejoint removed (fixed base).

    Returns ``(model, home_qpos, home_ctrl)``. ``home_qpos`` (length ``nq`` of
    the fixed-base model) and ``home_ctrl`` (length ``nu``) carry the standing
    arm/leg pose lifted from the source model's keyframe; the caller seeds them
    so the robot stands in a natural pose rather than the all-zeros default.
    """
    import mujoco

    path = str(mjcf_path)

    # Capture the home pose from a throwaway free-base compile before the
    # freejoint (and thus the keyframe) is stripped. qpos[0:7] is the free
    # joint (xyz + quat); qpos[7:] are the actuated joints, in the same order
    # the fixed-base model keeps them.
    free_model = mujoco.MjModel.from_xml_path(path)
    stand_height = _DEFAULT_STAND_HEIGHT_M
    home_qpos_act: NDArray[np.float64] | None = None
    home_ctrl_src: NDArray[np.float64] | None = None
    if free_model.nkey > 0:
        stand_height = float(free_model.key_qpos[0][2])
        home_qpos_act = np.array(free_model.key_qpos[0][7:], copy=True)
        if free_model.key_ctrl.shape[1] == free_model.nu:
            home_ctrl_src = np.array(free_model.key_ctrl[0], copy=True)

    spec = mujoco.MjSpec.from_file(path)
    free_joints = [j for j in spec.joints if j.type == mujoco.mjtJoint.mjJNT_FREE]
    if not free_joints:
        # Model is already fixed-base; compile straight through.
        model = spec.compile()
        return (
            model,
            (
                home_qpos_act
                if home_qpos_act is not None and home_qpos_act.shape[0] == model.nq
                else np.zeros(model.nq, dtype=np.float64)
            ),
            (
                home_ctrl_src
                if home_ctrl_src is not None and home_ctrl_src.shape[0] == model.nu
                else np.zeros(model.nu, dtype=np.float64)
            ),
        )

    for joint in free_joints:
        spec.delete(joint)
    # Dropping the free joint changes nq, so the keyframe's qpos no longer
    # fits — delete keyframes too (the home pose was captured above).
    for key in list(spec.keys):
        spec.delete(key)
    spec.body(_PELVIS_BODY).pos = [0.0, 0.0, stand_height]

    model = spec.compile()
    home_qpos = (
        home_qpos_act
        if home_qpos_act is not None and home_qpos_act.shape[0] == model.nq
        else np.zeros(model.nq, dtype=np.float64)
    )
    home_ctrl = (
        home_ctrl_src
        if home_ctrl_src is not None and home_ctrl_src.shape[0] == model.nu
        else np.zeros(model.nu, dtype=np.float64)
    )
    logger.info(
        "built fixed-base G1: nq=%d nu=%d stand_height=%.3f", model.nq, model.nu, stand_height
    )
    return model, home_qpos, home_ctrl


def load_g1_demo_scene(scene_path: str | Path | None = None) -> MuJoCoRuntime:
    """Compile the fixed-base G1 tabletop demo scene into a seeded runtime.

    Mirrors ``render.load_demo_scene``: ``@@G1_XML@@`` in the scene is replaced
    with the absolute path to ``g1_with_hands.xml`` and the substituted scene
    is materialised into a private temp dir — never the menagerie cache, which
    is read-only in CI/packaged installs. ``g1_with_hands.xml`` ships a
    relative ``<compiler meshdir="assets">``; MuJoCo resolves that against the
    *main* scene's directory, so the materialised scene injects an absolute
    ``meshdir`` pointing back at the cache's ``assets`` dir to keep the meshes
    resolvable from anywhere. The returned runtime is already at the standing
    home pose (arms seeded) with the pelvis fixed.
    """
    scene = Path(scene_path) if scene_path is not None else _DEMO_SCENE
    if not scene.is_file():
        raise FileNotFoundError(f"G1 demo scene not found: {scene}")

    xml = scene.read_text(encoding="utf-8")
    if _G1_PLACEHOLDER not in xml:
        model, home_qpos, home_ctrl = build_fixed_base_g1(scene)
        return _seed(model, home_qpos, home_ctrl)

    g1_xml = g1_with_hands_path()
    # Absolute include + an absolute meshdir override so neither the include
    # nor its meshes depend on the materialised scene sitting beside them. The
    # override must follow the include in document order to win over the
    # meshdir="assets" the included file declares.
    meshdir = g1_xml.parent / _G1_MESHDIR
    include = f'<include file="{_G1_PLACEHOLDER}"/>'
    if include not in xml:
        raise ValueError(
            f"G1 demo scene must include the placeholder exactly as {include!r}: {scene}"
        )
    xml = xml.replace(
        include,
        f'<include file="{g1_xml}"/>\n  <compiler meshdir="{meshdir}"/>',
    )
    with tempfile.TemporaryDirectory(prefix="aeros_g1_scene_") as td:
        materialised = Path(td) / _MATERIALISED_SCENE
        materialised.write_text(xml, encoding="utf-8")
        model, home_qpos, home_ctrl = build_fixed_base_g1(materialised)
    return _seed(model, home_qpos, home_ctrl)


def _seed(
    model: Any, home_qpos: NDArray[np.float64], home_ctrl: NDArray[np.float64]
) -> MuJoCoRuntime:
    rt = MuJoCoRuntime(model)
    rt.set_qpos(home_qpos)
    rt.set_ctrl(home_ctrl)
    return rt


def make_bimanual_demo_controller(model: Any, *, n_frames: int) -> Controller:
    """Scripted bimanual motion: both arms reach in toward the table and back.

    A smooth raised-cosine phase ramps both elbows and shoulders together so
    the render shows two arms moving in concert (the bimanual pour/place
    posture) rather than a static establishing shot. Holds every other joint
    at its seeded home command so the legs/torso stay put.
    """
    import mujoco

    def act_id(name: str) -> int:
        return int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, name))

    left_elbow = act_id("left_elbow_joint")
    right_elbow = act_id("right_elbow_joint")
    left_sh_roll = act_id("left_shoulder_roll_joint")
    right_sh_roll = act_id("right_shoulder_roll_joint")
    left_sh_pitch = act_id("left_shoulder_pitch_joint")
    right_sh_pitch = act_id("right_shoulder_pitch_joint")
    span = max(1, n_frames - 1)

    def controller(i: int, rt: MuJoCoRuntime) -> None:
        phase = 0.5 - 0.5 * math.cos(2.0 * math.pi * (i / span))
        ctrl = rt.read_state().ctrl.copy()
        ctrl[left_elbow] = 0.2 + 1.2 * phase
        ctrl[right_elbow] = 0.2 + 1.2 * phase
        ctrl[left_sh_pitch] = 0.25 * phase
        ctrl[right_sh_pitch] = 0.25 * phase
        ctrl[left_sh_roll] = 0.20 * phase
        ctrl[right_sh_roll] = -0.20 * phase
        rt.set_ctrl(ctrl)

    return controller

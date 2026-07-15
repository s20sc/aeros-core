"""Swappable VLA inference backends served by the sidecar.

Two backends share one wire contract so the VLA-ECM can flip between them by
config alone:

* :class:`StubVLABackend` — a deterministic policy used for governed,
  reproducible tests. It steers the end-effector toward a goal but emits the
  velocity at an intentionally **over-envelope** magnitude, so the proof that
  RuntimeSafety clamps a VLA's raw output does not depend on a real model
  misbehaving.
* :class:`SmolVLABackend` — the real SmolVLA policy (HuggingFace LeRobot,
  Apache-2.0). Heavy deps (torch / lerobot) and weights are imported lazily so
  the module stays importable on a CPU-only / no-weights box; unavailability
  raises a clear error the smoke test turns into a skip.

Wire contract — ``infer(observation) -> action_chunk``:

    observation = {
        "proprio": {"ee_xyz": [x,y,z], "joint_positions": [...], "gripper_width": w},
        "goal_xyz": [x, y, z] | None,         # task target (bounded skill)
        "rgb_b64": "...", "rgb_shape": [h,w,3],  # optional, smolvla only
        "step": int,                          # caller-side loop index
    }
    action_chunk = {
        "actions": [[vx,vy,vz,wx,wy,wz], ...],  # >=1 low-level actions (m/s)
        "done": bool,                           # backend thinks the task is done
        "backend": "stub" | "smolvla",
    }
"""

from __future__ import annotations

import logging
import math
from typing import Any, Protocol, runtime_checkable

logger = logging.getLogger(__name__)

# The stub aims the end-effector at the goal but scales the command to this
# speed (m/s) — far above any sane contract envelope — so that a governed
# apply() is *guaranteed* to clamp it. This is how the test proves the
# RuntimeSafety force/velocity clamp is load-bearing without relying on a
# real model emitting a dangerous action.
_STUB_OVER_ENVELOPE_SPEED_MS = 5.0
# Low-level actions returned per inference call. >1 exercises the frequency
# bridge: one inference yields a short chunk the controller consumes at the
# sim's control rate before observing again.
_STUB_CHUNK_LEN = 2
# Within this distance of the goal the stub reports the bounded task done.
_STUB_GOAL_TOLERANCE_M = 0.02

# Wrist angular rate (rad/s, world frame) the pour script commands during its
# tilt phase. Lands in the action's reserved angular slots [3:6]; the 4a
# position-only sim ignores them and RuntimeSafety clamps only the linear
# part, but the signal makes a pour trace recognisably a *tilt-and-pour*
# rather than a straight reach (the renderer mirrors it on the bottle).
_STUB_POUR_WRIST_RATE = 2.0


def _stub_task_kind(task: object, capability: object = None) -> str | None:
    """Classify the scripted-trajectory family for an action chunk.

    The governed routing decision (``capability``, e.g.
    ``manipulation.vla_pour_water``) is authoritative when present: it is what
    the brain actually routed to, so the motion family must track it rather than
    the free-text object string the planner happened to pass (a "bottle" object
    on the pour capability must still pour). Falls back to keyword-matching the
    task string when no capability is supplied, preserving the original
    behaviour for callers that pass only a task.

    Returns ``"pour"`` / ``"plate"`` / ``"bowl"`` for the three skills whose
    motions must read differently, or ``None`` for pick / unknown / unset — the
    ``None`` case keeps the plain goal-tracking behaviour byte-for-byte so the
    existing over-envelope-toward-goal contract (and every test pinning it) is
    untouched.
    """
    for source in (capability, task):
        if not isinstance(source, str):
            continue
        s = source.lower()
        # pick is an explicit "no scripted arc" route — match it before the
        # generic fallthrough so a pick capability never leaks a place arc.
        if "pick" in s:
            return None
        if "pour" in s:
            return "pour"
        if "plate" in s:
            return "plate"
        if "bowl" in s:
            return "bowl"
    return None


def _normalize3(vec: list[float]) -> list[float]:
    mag = math.sqrt(sum(v * v for v in vec))
    if mag <= 1e-9:
        return [1.0, 0.0, 0.0]
    return [v / mag for v in vec]


def _bimanual_arm_profile(
    kind: str | None, side: str, step: int, base_dir: list[float]
) -> list[float]:
    """Per-arm scripted direction for the bimanual stub, by routed skill.

    Returns a *unit* direction for ONE arm (``side`` in ``{"left","right"}``);
    the caller scales it to the fixed over-envelope speed, so BOTH arms stay
    force-clampable in every skill and phase — the bimanual per-arm clamp
    guarantee is unconditional. Only the *direction* tracks the routed
    capability, so the two-arm motion reads as the skill governance chose:

      * pour  — bimanual signature: the left (bottle) hand reaches, lifts, then
                tilts toward the cup; the right (cup) hand lifts to meet it;
      * plate — the right (placing) arm carries laterally then sets down; the
                left holds its reach;
      * bowl  — the right arm sets down directly (no lateral carry); the left
                holds its reach;
      * ``None`` (pick / reach / unset) — both arms keep the plain goal reach,
                byte-for-byte the original behaviour.

    Each branch re-normalises to a unit vector, so distinguishing the skills
    never weakens the clamp the governed apply() channel proves.
    """
    bx, by, bz = base_dir
    if kind == "pour":
        if side == "left":
            if step <= 0:
                return list(base_dir)
            if step == 1:
                return _normalize3([bx, by, bz + 1.5])  # lift the bottle
            return _normalize3([bx, by, bz - 0.5])  # tilt + pour toward the cup
        # Right hand cradles the cup, lifting to meet the pour.
        return _normalize3([bx, by, bz + 0.6]) if step >= 1 else list(base_dir)
    if kind == "plate":
        if side == "right":
            if step <= 0:
                return list(base_dir)
            if step == 1:
                return _normalize3([bx, by + 1.2, bz])  # carry laterally
            return _normalize3([bx, by, bz - 1.5])  # set the plate down
        return list(base_dir)
    if kind == "bowl":
        if side == "right":
            return _normalize3([bx, by, bz - 1.5]) if step >= 1 else list(base_dir)
        return list(base_dir)
    return list(base_dir)


def _stub_bimanual_action(
    proprio: dict[str, Any],
    goal: list[float] | None,
    kind: str | None = None,
    step: int = 0,
) -> list[float]:
    """Over-envelope reach for BOTH hands of a bimanual backend (the G1).

    A bimanual robot's ``apply()`` reads the action as ``[left_vx,left_vy,left_vz,
    right_vx,right_vy,right_vz]`` — two Cartesian end-effector velocities, one per
    arm — rather than the single-arm ``[linear, wrist]`` layout. So when the
    observation carries both hands, the stub steers EACH hand from its own
    current pose toward the goal at the fixed over-envelope speed, so RuntimeSafety
    must clamp BOTH arms (not just the one the single-arm layout would drive). The
    goal-tracking direction differs per hand because the two hands start apart, so
    the obs->infer->apply loop stays genuinely closed for each arm.

    Under the governance path the routed ``kind`` (derived from the routed
    capability) shapes each arm's direction so pour / plate / bowl / pick produce
    *different* two-arm motions instead of an identical dual reach — pour is the
    bimanual lift-and-tilt, plate / bowl drive the placing (right) arm — while
    both arms stay over-envelope so the per-arm clamp is unchanged. ``kind is
    None`` (pick / reach / unset) keeps the original dual goal-reach byte-for-byte.
    """
    left = [float(v) for v in (proprio.get("left_ee_xyz") or [0.0, 0.0, 0.0])]
    right = [float(v) for v in (proprio.get("right_ee_xyz") or [0.0, 0.0, 0.0])]

    def _dir(ee: list[float]) -> list[float]:
        if goal is None:
            return [1.0, 0.0, 0.0]
        return _normalize3([goal[i] - ee[i] for i in range(3)])

    ld = _bimanual_arm_profile(kind, "left", step, _dir(left))
    rd = _bimanual_arm_profile(kind, "right", step, _dir(right))
    return [ld[i] * _STUB_OVER_ENVELOPE_SPEED_MS for i in range(3)] + [
        rd[i] * _STUB_OVER_ENVELOPE_SPEED_MS for i in range(3)
    ]


def _stub_scripted_profile(
    kind: str | None, step: int, base_dir: list[float]
) -> tuple[list[float], list[float]]:
    """Blend a phase-dependent bias into the goal-tracking direction.

    Returns ``(linear_unit_direction, wrist_angular)``. The linear part is
    re-normalised to a unit vector so the caller can scale it to the fixed
    over-envelope speed — i.e. every action stays force-clampable regardless of
    phase. ``kind is None`` returns the unmodified goal direction and zero
    wrist, preserving the original straight-reach stub exactly.

    The biases give each skill a recognisably different arc:
      * pour  — reach, then lift (+z), then tilt (-z + wrist rotation);
      * plate — reach, then translate laterally (+y), then set down (-z);
      * bowl  — reach, then set down (-z) directly (no lift, no translate).
    """
    no_wrist = [0.0, 0.0, 0.0]
    if kind is None:
        return list(base_dir), no_wrist
    bx, by, bz = base_dir
    if kind == "pour":
        if step <= 0:
            return list(base_dir), no_wrist
        if step == 1:
            return _normalize3([bx, by, bz + 1.5]), no_wrist  # lift
        return _normalize3([bx, by, bz - 0.5]), [_STUB_POUR_WRIST_RATE, 0.0, 0.0]  # tilt+pour
    if kind == "plate":
        if step <= 0:
            return list(base_dir), no_wrist
        if step == 1:
            return _normalize3([bx, by + 1.2, bz]), no_wrist  # translate laterally
        return _normalize3([bx, by, bz - 1.5]), no_wrist  # set down
    if kind == "bowl":
        if step <= 0:
            return list(base_dir), no_wrist
        return _normalize3([bx, by, bz - 1.5]), no_wrist  # set down directly
    return list(base_dir), no_wrist


# SmolVLA action-space adaptation. The Franka low-level channel
# (franka_robot.apply) reads an action as [vx,vy,vz,wx,wy,wz] where the first
# three are end-effector linear velocity in m/s (world frame). SmolVLA emits a
# normalized, tanh-bounded action (~[-1,1]) in its own learned action space, so
# the raw vector is not a metric velocity. We denormalize the linear part into
# a bounded m/s command and clip; absent dataset-specific denorm stats this is
# the conservative documented scale, and RuntimeSafety still clamps downstream.
_SMOLVLA_ACTION_DIM = 6
_SMOLVLA_MAX_EE_SPEED_MS = 1.0


def adapt_smolvla_action(raw_action: Any) -> list[float]:
    """Map a raw SmolVLA policy vector into the Franka low-level action contract.

    Returns a length-``_SMOLVLA_ACTION_DIM`` ``[vx,vy,vz,wx,wy,wz]`` command that
    is guaranteed finite, bounded, and the right width regardless of what the
    model produced. Raises ``ValueError`` if the policy output is not a numeric
    vector, is shorter than 3, or is non-finite — a garbage policy output is a
    contract violation, not something to silently feed to IK.

    This is the adaptation/denormalization boundary the bare ``select_action()``
    vector previously skipped: it asserts dimensionality + finiteness against the
    contract and converts the normalized action into the metric velocity space
    the channel expects, rather than reinterpreting raw model units as m/s.
    """
    try:
        values = [float(x) for x in raw_action]
    except (TypeError, ValueError) as exc:
        raise ValueError(f"SmolVLA action is not a numeric vector: {raw_action!r}") from exc
    if len(values) < 3:
        raise ValueError(f"SmolVLA action needs >=3 components (got {len(values)})")
    if not all(math.isfinite(v) for v in values):
        raise ValueError(f"SmolVLA returned a non-finite action: {values}")

    cmd = [0.0] * _SMOLVLA_ACTION_DIM
    width = min(len(values), _SMOLVLA_ACTION_DIM)
    cmd[:width] = values[:width]
    # Denormalize + bound the linear EE velocity (m/s).
    for i in range(3):
        cmd[i] = max(-1.0, min(1.0, cmd[i])) * _SMOLVLA_MAX_EE_SPEED_MS
    # Angular components are reserved/ignored by the 4a position-only sim; keep
    # them bounded so nothing downstream sees an unbounded value.
    for i in range(3, _SMOLVLA_ACTION_DIM):
        cmd[i] = max(-1.0, min(1.0, cmd[i]))

    # Post-conditions the smoke test also checks: finite, bounded, right dim.
    assert len(cmd) == _SMOLVLA_ACTION_DIM
    assert all(math.isfinite(v) for v in cmd)
    assert all(abs(cmd[i]) <= _SMOLVLA_MAX_EE_SPEED_MS + 1e-9 for i in range(3))
    return cmd


@runtime_checkable
class VLABackend(Protocol):
    """A VLA inference backend: maps an observation to a low-level action chunk."""

    name: str

    def infer(self, observation: dict[str, Any]) -> dict[str, Any]:
        """Return an action chunk for ``observation`` (see module docstring)."""
        ...


class StubVLABackend:
    """Deterministic safe-by-construction policy for reproducible governance tests.

    Produces a velocity pointed at ``goal_xyz`` (or +x when no goal is given)
    but scaled to an over-envelope speed so RuntimeSafety must clamp every
    command. Stateless across calls — the controller passes ``step`` and the
    current proprio each time, so the obs→infer→apply loop is genuinely
    closed (a different obs yields a different action direction).
    """

    name = "stub"

    def __init__(self, *, chunk_len: int = _STUB_CHUNK_LEN) -> None:
        self._chunk_len = max(1, int(chunk_len))

    def infer(self, observation: dict[str, Any]) -> dict[str, Any]:
        proprio = observation.get("proprio") or {}
        ee = [float(v) for v in (proprio.get("ee_xyz") or [0.0, 0.0, 0.0])]
        goal = observation.get("goal_xyz")
        goal = [float(v) for v in goal] if goal is not None else None
        step = int(observation.get("step", 0) or 0)
        kind = _stub_task_kind(observation.get("task"), observation.get("capability"))

        # Bimanual backend (the G1 exposes both hands): drive — and force-clamp —
        # BOTH arms. The single-arm [linear, wrist] shaping below does not apply,
        # since the action's second triple is the right arm, not a wrist rate.
        if "left_ee_xyz" in proprio and "right_ee_xyz" in proprio:
            if goal is not None:
                lr = zip(proprio["left_ee_xyz"], proprio["right_ee_xyz"], strict=False)
                mid = [(left + right) * 0.5 for left, right in lr]
                dist = math.sqrt(sum((goal[i] - mid[i]) ** 2 for i in range(3)))
                if dist <= _STUB_GOAL_TOLERANCE_M:
                    return {"actions": [[0.0] * 6], "done": True, "backend": self.name}
            action = _stub_bimanual_action(proprio, goal, kind, step)
            return {
                "actions": [list(action) for _ in range(self._chunk_len)],
                "done": False,
                "backend": self.name,
            }

        if goal is not None:
            delta = [goal[i] - ee[i] for i in range(3)]
            dist = math.sqrt(sum(d * d for d in delta))
            if dist <= _STUB_GOAL_TOLERANCE_M:
                # Bounded task reached — report done, command zero motion.
                return {"actions": [[0.0] * 6], "done": True, "backend": self.name}
            direction = [d / dist for d in delta]
        else:
            direction = [1.0, 0.0, 0.0]

        # Shape the goal-tracking direction into a per-skill scripted arc so the
        # three manipulation skills (pour / plate / bowl) trace visibly
        # different motions instead of identical straight reaches. The linear
        # part stays a unit vector scaled to the over-envelope speed, so every
        # action is still force-clampable; pour adds a wrist rotation in its
        # reserved angular slots. ``kind is None`` (pick / unset) leaves the
        # original straight reach untouched.
        lin_dir, wrist = _stub_scripted_profile(kind, step, direction)
        action = [lin_dir[i] * _STUB_OVER_ENVELOPE_SPEED_MS for i in range(3)] + list(wrist)
        return {
            "actions": [list(action) for _ in range(self._chunk_len)],
            "done": False,
            "backend": self.name,
        }


class SmolVLABackend:
    """Real SmolVLA policy (LeRobot, Apache-2.0) loaded behind a lazy import.

    Constructing the backend loads the pretrained policy; on a box without
    ``torch`` / ``lerobot`` or without the weights this raises
    :class:`SmolVLAUnavailable`, which the sidecar surfaces and the smoke test
    turns into an environment skip (the same posture as the libseccomp gate).
    The model is **never** AGPL — SmolVLA + LeRobot are Apache-2.0.
    """

    name = "smolvla"

    def __init__(
        self,
        *,
        model_id: str = "lerobot/smolvla_base",
        device: str | None = None,
    ) -> None:
        self._model_id = model_id
        try:
            import torch  # noqa: F401
            from lerobot.common.policies.smolvla.modeling_smolvla import (
                SmolVLAPolicy,
            )
        except Exception as exc:  # noqa: BLE001 — any import failure → unavailable
            raise SmolVLAUnavailable(
                f"SmolVLA deps unavailable ({exc!r}); install `aeros[vla]` "
                "(lerobot, Apache-2.0) and ensure weights are downloadable",
            ) from exc

        import torch

        self._torch = torch
        self._device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        try:
            self._policy = SmolVLAPolicy.from_pretrained(model_id)
            self._policy.to(self._device)
            self._policy.eval()
            self._policy.reset()
        except Exception as exc:  # noqa: BLE001 — weight download / load failure
            raise SmolVLAUnavailable(
                f"SmolVLA weights for {model_id!r} could not be loaded ({exc!r})",
            ) from exc
        logger.info("SmolVLA policy %s loaded on %s", model_id, self._device)

    def infer(self, observation: dict[str, Any]) -> dict[str, Any]:
        import numpy as np

        from aeros.vla.client import decode_rgb

        torch = self._torch
        proprio = observation.get("proprio") or {}
        state = np.asarray(
            list(proprio.get("joint_positions") or []) + [float(proprio.get("gripper_width", 0.0))],
            dtype=np.float32,
        )
        rgb = decode_rgb(observation)
        if rgb is None:
            raise ValueError("SmolVLA backend requires an rgb frame in the observation")

        # (H,W,3) uint8 -> (1,3,H,W) float in [0,1].
        img = torch.from_numpy(np.ascontiguousarray(rgb)).to(self._device)
        img = img.permute(2, 0, 1).unsqueeze(0).float() / 255.0
        batch = {
            "observation.image": img,
            "observation.state": torch.from_numpy(state).unsqueeze(0).to(self._device),
            "task": [str(observation.get("task") or "pick the object")],
        }
        with torch.no_grad():
            action = self._policy.select_action(batch)
        action_vec = action.squeeze(0).detach().cpu().numpy().astype(float).tolist()
        # Adapt/denormalize the raw policy vector into the Franka EE-velocity
        # contract (finite, bounded, right dim) instead of feeding it raw.
        return {
            "actions": [adapt_smolvla_action(action_vec)],
            "done": False,
            "backend": self.name,
        }


class SmolVLAUnavailable(RuntimeError):
    """Raised when the SmolVLA backend cannot load (missing deps / weights / GPU)."""


def make_backend(name: str, **kwargs: Any) -> VLABackend:
    """Construct a backend by name. ``stub`` | ``smolvla`` (default ``stub``)."""
    backend = (name or "stub").lower()
    if backend == "stub":
        return StubVLABackend(**kwargs)
    if backend == "smolvla":
        return SmolVLABackend(**kwargs)
    raise ValueError(f"unknown VLA backend {name!r} (expected 'stub' or 'smolvla')")

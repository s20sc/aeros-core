"""The bimanual stub traces a capability-distinct two-arm motion, still clamped.

The bimanual counterpart of ``test_stub_task_trajectories``. When the
observation carries both G1 hands (``left_ee_xyz`` / ``right_ee_xyz``) the stub
used to return the SAME dual goal-reach regardless of the routed capability, so
under the governance path pour / plate / bowl / pick animated identically. This
pins the fix at the action level, deterministically and without a simulator:

  * the routed capability (the brain's governance decision) drives the two-arm
    motion — mutate the capability and the bimanual action genuinely changes;
  * pour is the bimanual signature (both arms active: lift + cradle);
  * the place skills drive the placing (right) arm;
  * and crucially the per-arm clamp guarantee is unchanged — BOTH arms stay
    over-envelope in every skill and phase, so the governed apply() channel
    still clamps each arm.

The no-capability path (pick / unset / a plain "reach") is unchanged — it keeps
the original dual goal-reach, which the live G1 loop test pins end-to-end.
"""

from __future__ import annotations

import math

from aeros.vla.backends import _STUB_OVER_ENVELOPE_SPEED_MS, StubVLABackend

# Two hands starting apart (the G1 cradles a bottle left, a cup right) and a
# goal off to the side + up, so the goal-tracking base direction is non-trivial
# and the per-skill overlay is what distinguishes the motions.
_PROPRIO = {"left_ee_xyz": [0.0, 0.2, 0.0], "right_ee_xyz": [0.0, -0.2, 0.0]}
_GOAL = [1.0, 0.0, 0.5]

_POUR = "manipulation.vla_pour_water"
_PLATE = "manipulation.vla_place_plate"
_BOWL = "manipulation.vla_place_bowl"
_PICK = "manipulation.vla_pick"


def _infer(capability: str | None, step: int) -> list[float]:
    backend = StubVLABackend()
    obs: dict[str, object] = {"proprio": _PROPRIO, "goal_xyz": _GOAL, "step": step}
    if capability is not None:
        obs["capability"] = capability
    return backend.infer(obs)["actions"][0]


def _left(action: list[float]) -> list[float]:
    return action[:3]


def _right(action: list[float]) -> list[float]:
    return action[3:6]


def _speed(triple: list[float]) -> float:
    return math.sqrt(sum(v * v for v in triple))


def test_bimanual_action_is_capability_driven_not_identical() -> None:
    # Compare each skill at the step where its scripted phase is distinctive:
    # pour tilts (step 2), plate carries laterally (step 1), bowl sets down
    # (step 1), pick keeps the plain reach (step 1). All four must differ — the
    # mutation proof that the routed capability, not a constant, drives the arms.
    pour = _infer(_POUR, 2)
    plate = _infer(_PLATE, 1)
    bowl = _infer(_BOWL, 1)
    pick = _infer(_PICK, 1)
    actions = [pour, plate, bowl, pick]
    for i in range(len(actions)):
        for j in range(i + 1, len(actions)):
            assert actions[i] != actions[j], f"{i} and {j} traced the same action"


def test_mutating_capability_changes_the_two_arm_action() -> None:
    # Same observation, only the routed capability changes: the bimanual action
    # must follow the route, not the obs. Each distinct pair of skills must
    # diverge at some phase (plate and bowl share only the terminal set-down, so
    # they differ on the carry phase rather than every step).
    def _trace(capability: str) -> list[list[float]]:
        return [_infer(capability, step) for step in (0, 1, 2, 3)]

    for a, b in ((_POUR, _PLATE), (_POUR, _BOWL), (_PLATE, _BOWL), (_POUR, _PICK)):
        assert _trace(a) != _trace(b), f"{a} and {b} animate identically across phases"


def test_pour_is_bimanual_both_arms_active_and_lifting() -> None:
    # Pour's signature: at the lift phase BOTH hands move up (left lifts the
    # bottle, right cradles the cup up to meet it) — the two-arm pour.
    lift = _infer(_POUR, 1)
    assert _left(lift)[2] > 0.0, f"pour left hand should lift (+z): {_left(lift)}"
    assert _right(lift)[2] > 0.0, f"pour right hand should lift the cup (+z): {_right(lift)}"
    # And it tilts/pours toward the cup at the next phase (left hand drops).
    tilt = _infer(_POUR, 2)
    assert _left(tilt)[2] < _left(lift)[2], "pour should tilt the bottle down toward the cup"


def test_plate_drives_the_placing_arm_laterally_then_down() -> None:
    carry = _infer(_PLATE, 1)
    set_down = _infer(_PLATE, 2)
    assert _right(carry)[1] > 0.0, f"plate right arm should carry laterally (+y): {_right(carry)}"
    assert _right(set_down)[2] < 0.0, f"plate right arm should set down (-z): {_right(set_down)}"


def test_bowl_sets_down_directly_no_lateral_carry() -> None:
    # bowl differs from plate: the placing arm goes straight down with no
    # lateral carry phase.
    bowl = _infer(_BOWL, 1)
    plate = _infer(_PLATE, 1)
    assert _right(bowl)[2] < 0.0, f"bowl right arm should set down (-z): {_right(bowl)}"
    assert _right(bowl) != _right(plate)


def test_pick_keeps_plain_dual_reach() -> None:
    # pick routes to no scripted arc — both arms keep the plain goal reach, the
    # same action the no-capability bimanual path produces.
    pick = _infer(_PICK, 2)
    plain = _infer(None, 2)
    assert pick == plain


def test_both_arms_stay_over_envelope_for_every_skill() -> None:
    # The per-arm clamp guarantee is unconditional: in every skill and phase
    # BOTH arms command the fixed over-envelope speed, so the governed apply()
    # channel clamps each arm. This is the invariant the live G1 dispatch test
    # depends on; pin it here cheaply and without a simulator.
    for capability in (_POUR, _PLATE, _BOWL, _PICK, None):
        for step in (0, 1, 2, 3):
            action = _infer(capability, step)
            assert math.isclose(
                _speed(_left(action)), _STUB_OVER_ENVELOPE_SPEED_MS, rel_tol=1e-9
            ), (
                capability,
                step,
            )
            assert math.isclose(
                _speed(_right(action)), _STUB_OVER_ENVELOPE_SPEED_MS, rel_tol=1e-9
            ), (capability, step)

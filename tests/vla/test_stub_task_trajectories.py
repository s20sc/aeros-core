"""The stub backend traces a visibly different arc per manipulation skill.

Pins the Stage1-T3 #1 claim — the stub no longer emits an identical straight
reach for every skill — at the action level, deterministically and without a
simulator. The renderer mirrors these arcs (lift / tilt / translate / set-down)
so an investor sees the arm doing recognisably different tasks; here we assert
the *signal* the renderer reads:

  * pour  — lifts (+z) then tilts, with a non-zero wrist rotation;
  * plate — translates laterally (+y) then sets down, never rotating the wrist;
  * bowl  — sets down (-z) directly, never rotating the wrist, no lateral phase;
  * the three traces are not all identical.

The no-task path (pick / unset) is unchanged — covered by test_vla_sidecar.
"""

from __future__ import annotations

import math

from aeros.vla.backends import StubVLABackend

# A fixed observation frame so the goal-tracking base direction is a clean +x;
# the scripted overlays are then the only thing distinguishing the skills.
_EE = {"ee_xyz": [0.0, 0.0, 0.0]}
_GOAL = [1.0, 0.0, 0.0]


def _infer(task: str, step: int) -> list[float]:
    backend = StubVLABackend()
    chunk = backend.infer({"proprio": _EE, "goal_xyz": _GOAL, "step": step, "task": task})
    return chunk["actions"][0]


def _wrist_magnitude(action: list[float]) -> float:
    return math.sqrt(sum(a * a for a in action[3:6]))


def _linear_speed(action: list[float]) -> float:
    return math.sqrt(sum(a * a for a in action[:3]))


def test_pour_lifts_then_tilts_with_wrist_rotation() -> None:
    reach, lift, tilt = (_infer("pour water into the cup", s) for s in (0, 1, 2))
    # Lift phase pushes the end-effector up; tilt phase rotates the wrist.
    assert lift[2] > 0.0, f"pour should lift (+z) at step 1: {lift}"
    assert _wrist_magnitude(tilt) > 0.0, f"pour should rotate the wrist while tilting: {tilt}"
    assert _wrist_magnitude(reach) == 0.0
    # Every action stays over-envelope so RuntimeSafety still clamps each one.
    for a in (reach, lift, tilt):
        assert _linear_speed(a) > 2.0


def test_plate_translates_laterally_without_wrist_rotation() -> None:
    translate = _infer("place the plate on the table", 1)
    set_down = _infer("place the plate on the table", 2)
    assert translate[1] > 0.0, f"plate should translate laterally (+y) at step 1: {translate}"
    assert set_down[2] < 0.0, f"plate should set down (-z) at step 2: {set_down}"
    assert _wrist_magnitude(translate) == 0.0
    assert _wrist_magnitude(set_down) == 0.0


def test_bowl_sets_down_directly_without_lateral_or_wrist() -> None:
    place = _infer("place the bowl on the table", 1)
    assert place[2] < 0.0, f"bowl should set down (-z): {place}"
    assert abs(place[1]) < 1e-9, f"bowl has no lateral translate phase: {place}"
    assert _wrist_magnitude(place) == 0.0


def test_three_skills_do_not_all_trace_the_same_action() -> None:
    # Compare each skill at the step where its scripted phase is distinctive:
    # pour tilts (wrist), plate translates laterally (+y), bowl sets down (-z).
    pour = _infer("pour water into the cup", 2)
    plate = _infer("place the plate on the table", 1)
    bowl = _infer("place the bowl on the table", 1)
    assert pour != plate
    assert plate != bowl
    assert pour != bowl


def test_unknown_task_keeps_plain_goal_tracking_reach() -> None:
    # pick / unknown / unset all fall back to the straight over-envelope reach
    # toward the goal — no lift, no translate, no wrist.
    for task in ("pick the object", "do something else"):
        a = _infer(task, 3)
        assert a[0] > 0.0  # tracks the +x goal
        assert abs(a[1]) < 1e-9 and abs(a[2]) < 1e-9
        assert _wrist_magnitude(a) == 0.0

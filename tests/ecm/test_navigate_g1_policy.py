"""Acceptance: ``navigation.move_to`` ECM dispatches to the G1
ONNX policy path when the bound backend exposes ``apply_twist`` +
``has_policy=True``, bypassing both v1 (kinematic teleport) and v2
(costmap + A*).

Tests use a duck-typed fake backend that mimics the
``SimulatedUnitreeG1Robot`` surface (``apply_twist``, ``has_policy``,
``get_position``). This keeps the tests dependency-free of the sim
extras (no MuJoCo, no onnxruntime, no menagerie cache); the
end-to-end test against the real backend lives in
``tests/sim/test_g1_locomotion.py`` and the bridge
integration test in ``bridge/tests/integration/test_humanoid_e2e.py``
(future).
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from typing import Any

import pytest
from bridge.app.ecm.navigate import NavigateECM, _NavigateG1Policy


@dataclass
class _Pos:
    x: float
    y: float
    z: float


@dataclass
class _StubProposedSkill:
    skill_id: str
    parameters: dict[str, Any]


@dataclass
class _PolicyTwistCall:
    vx: float
    vy: float
    vyaw: float
    duration_s: float


class _G1FakeRobot:
    """Duck-typed G1 backend — accepts apply_twist + reports has_policy.

    apply_twist advances the pelvis along the requested vector at the
    requested speed for the requested duration so the dispatcher can
    observe convergence to the target.
    """

    has_policy = True

    def __init__(self, *, start_xy: tuple[float, float] = (0.0, 0.0)) -> None:
        self._x, self._y, self._z = start_xy[0], start_xy[1], 0.78
        self.twist_calls: list[_PolicyTwistCall] = []

    async def get_position(self) -> _Pos:
        return _Pos(self._x, self._y, self._z)

    async def apply_twist(self, vx: float, vy: float, vyaw: float, duration_s: float) -> None:
        self.twist_calls.append(_PolicyTwistCall(vx, vy, vyaw, duration_s))
        # Idealised forward integration: the policy follows the
        # commanded velocity for the full duration. The real policy
        # would have a small drift; we test the dispatcher's
        # contract, not the policy's controller.
        self._x += vx * duration_s
        self._y += vy * duration_s


class _G1FakeRobotNoPolicy:
    """G1 backend with policy load-failure (apply_twist absent OR
    has_policy=False). The dispatcher must NOT route here."""

    has_policy = False

    async def get_position(self) -> _Pos:
        return _Pos(0.0, 0.0, 0.78)

    async def move_to(self, position: _Pos) -> Any:
        # If we reach this path, the dispatcher fell through to v1 —
        # which is what we want when has_policy is False.
        from dataclasses import dataclass as _dc

        @_dc
        class _Result:
            success: bool = True
            actual_position: _Pos = position
            duration: float = 0.05

        return _Result()


@pytest.mark.asyncio
async def test_dispatches_to_g1_policy_when_robot_has_policy() -> None:
    robot = _G1FakeRobot()
    ecm = NavigateECM(robot=robot)
    skill = _StubProposedSkill("navigation.move_to", {"x": 1.0, "y": 0.0, "z": 0.78})

    result = await ecm.execute(skill=skill, world_state={})

    # Result schema is the v1 superset plus the policy marker.
    assert result["arrived"] is True
    assert result["policy"] == "g1_onnx_locomotion"
    assert "linear_speed_ms" in result
    assert "segments" in result
    assert result["target"] == [1.0, 0.0, 0.78]
    # Pelvis advanced — twist was actually applied.
    assert robot._x > 0.5  # noqa: SLF001
    assert len(robot.twist_calls) >= 1


@pytest.mark.asyncio
async def test_zero_distance_short_circuits_without_twist() -> None:
    robot = _G1FakeRobot()
    ecm = NavigateECM(robot=robot)
    # Target = current position.
    skill = _StubProposedSkill(
        "navigation.move_to",
        {"x": 0.0, "y": 0.0, "z": 0.78},
    )

    result = await ecm.execute(skill=skill, world_state={})

    assert result["arrived"] is True
    assert result["position_error_m"] == 0.0
    assert result["duration_s"] == 0.0
    assert result["policy"] == "g1_onnx_locomotion"
    # No twist was applied — short-circuited before the loop.
    assert len(robot.twist_calls) == 0


@pytest.mark.asyncio
async def test_long_target_is_sliced_into_segments() -> None:
    """Each twist segment must respect the per-call stability budget
    (policy stable inside 1.5 s, drifts past 2 s)."""
    robot = _G1FakeRobot()
    ecm = NavigateECM(robot=robot)
    # 3 m forward at 0.5 m/s → 6 s total, must be sliced into ≥4
    # segments of 1.5 s.
    skill = _StubProposedSkill(
        "navigation.move_to",
        {"x": 3.0, "y": 0.0, "z": 0.78},
    )

    await ecm.execute(skill=skill, world_state={})

    assert len(robot.twist_calls) >= 4
    for call in robot.twist_calls:
        assert call.duration_s <= 1.5 + 1e-6, (
            f"segment duration {call.duration_s:.3f}s exceeds 1.5s budget"
        )
    # Each segment used the configured linear speed.
    assert all(abs((c.vx**2 + c.vy**2) ** 0.5 - 0.5) < 1e-6 for c in robot.twist_calls)


@pytest.mark.asyncio
async def test_invalid_params_returns_error_without_twist() -> None:
    robot = _G1FakeRobot()
    ecm = NavigateECM(robot=robot)
    skill = _StubProposedSkill(
        "navigation.move_to",
        {"x": "not_a_float"},
    )

    result = await ecm.execute(skill=skill, world_state={})

    assert result["arrived"] is False
    assert "invalid params" in result.get("reason", "")
    assert len(robot.twist_calls) == 0


@pytest.mark.asyncio
async def test_robot_without_apply_twist_falls_through_to_v1() -> None:
    """A backend that lacks apply_twist (Franka, Go2) must NOT be
    routed to the G1 policy path — it falls through to the v1/v2
    dispatcher. We verify by using the existing _FakeRobot (no
    apply_twist) and confirming move_to was called instead."""
    from tests.ecm.test_navigate_v2 import _FakeRobot
    from tests.ecm.test_navigate_v2 import _StubProposedSkill as V2Skill

    robot = _FakeRobot()
    ecm = NavigateECM(robot=robot)
    skill = V2Skill("navigation.move_to", {"x": 1.0, "y": 0.0, "z": 0.3})

    result = await ecm.execute(skill=skill, world_state={})

    # Result has the v1 schema (no policy marker).
    assert "policy" not in result
    # move_to was invoked, not apply_twist.
    assert len(robot.move_calls) >= 1


@pytest.mark.asyncio
async def test_robot_with_has_policy_false_falls_through() -> None:
    """A G1 backend whose policy failed to load at construction time
    (has_policy=False) must fall through to v1 instead of attempting
    apply_twist — the dispatcher would otherwise raise AttributeError
    on a backend that may not even define apply_twist in that path."""
    robot = _G1FakeRobotNoPolicy()
    ecm = NavigateECM(robot=robot)
    skill = _StubProposedSkill(
        "navigation.move_to",
        {"x": 1.0, "y": 0.0, "z": 0.78},
    )

    result = await ecm.execute(skill=skill, world_state={})

    # v1 result schema — no policy marker.
    assert "policy" not in result

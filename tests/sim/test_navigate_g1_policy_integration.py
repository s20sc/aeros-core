"""Live integration: NavigateECM dispatches a real
SimulatedUnitreeG1Robot through ``apply_twist``, not the duck-typed
fake.

Code review flagged that the existing acceptance
(``tests/ecm/test_navigate_g1_policy.py``) covers only the dispatcher
predicate against an in-memory ``_G1FakeRobot`` stub. That isolates
the routing logic but does not prove the live path: a real policy-
loaded ``SimulatedUnitreeG1Robot`` driven through the ECM does in
fact end up calling ``apply_twist`` and walking. This module fills
that gap.

The test is co-located with the other sim integration tests
(``test_g1_locomotion.py``) — it requires MuJoCo + onnxruntime + the
menagerie cache, all of which are excluded from the daemon-friendly
pytest invocation per the test-execution discipline. Run interactively or with
``MUJOCO_GL=egl`` to verify.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[2]
_POLICY_PATH = _REPO_ROOT / "bridge" / "configs" / "g1_policy.onnx"


@dataclass
class _StubProposedSkill:
    skill_id: str
    parameters: dict[str, Any]


@pytest.fixture
def g1_robot():
    if not _POLICY_PATH.exists():
        pytest.skip(f"policy weights missing at {_POLICY_PATH}")

    try:
        from robot_descriptions.g1_mj_description import MJCF_PATH
    except ImportError:
        pytest.skip("robot_descriptions[sim] not installed")

    scene_mjx = Path(MJCF_PATH).parent / "scene_mjx.xml"
    if not scene_mjx.exists():
        pytest.skip(f"scene_mjx.xml missing at {scene_mjx}")

    from aeros.sim.g1_robot import SimulatedUnitreeG1Robot

    robot = SimulatedUnitreeG1Robot(viewer_mode="none")
    yield robot
    robot.shutdown()


@pytest.mark.asyncio
async def test_navigate_ecm_dispatches_real_g1_through_apply_twist(g1_robot) -> None:
    """End-to-end: NavigateECM(robot=real G1) → apply_twist → pelvis advances.

    No mocks. The policy is loaded from
    ``bridge/configs/g1_policy.onnx``, the bipedal
    controller is a real ``G1OnnxController``, the backend
    is a real ``SimulatedUnitreeG1Robot`` against the menagerie
    ``scene_mjx.xml``, and the dispatcher routing is the
    ``_NavigateG1Policy`` path.

    This is the live-bridge / live-sim integration coverage.
    """
    from bridge.app.ecm.navigate import NavigateECM

    assert g1_robot.has_policy is True

    ecm = NavigateECM(robot=g1_robot)
    skill = _StubProposedSkill("navigation.move_to", {"x": 0.5, "y": 0.0, "z": 0.78})

    pos_start = await g1_robot.get_position()
    assert pos_start.z > 0.4, "G1 should start in standing pose"

    result = await ecm.execute(skill=skill, world_state={})

    pos_end = await g1_robot.get_position()
    advanced = pos_end.x - pos_start.x

    # Result was produced by _NavigateG1Policy (the dispatcher
    # path), not by v1's robot.move_to. The 'policy' field is present
    # only on the G1 policy path.
    assert result.get("policy") == "g1_onnx_locomotion", (
        f"NavigateECM did not route through the G1 policy dispatcher; "
        f"result has no 'policy' field: {result!r}"
    )
    assert "linear_speed_ms" in result
    assert "segments" in result
    assert result["target"] == [0.5, 0.0, 0.78]

    # The policy actually drove the actuators — pelvis advanced from
    # the home pose. 0.3 m is a generous floor; the locomotion acceptance run measured ~0.6 m
    # in the same window. Anything ≥0.3 m proves the policy ran.
    assert advanced >= 0.3, (
        f"G1 pelvis x advanced only {advanced:.3f} m through the live "
        f"NavigateECM path; expected ≥0.3 m. Either apply_twist did "
        f"not fire or the policy did not engage."
    )
    # And it did not fall over.
    assert pos_end.z > 0.4, (
        f"G1 pelvis z={pos_end.z:.3f} m at end of NavigateECM dispatch — "
        f"the policy fell over within one segment."
    )


@pytest.mark.asyncio
async def test_navigate_ecm_zero_distance_short_circuits_against_real_g1(
    g1_robot,
) -> None:
    """Live-path zero-distance short-circuit: with target == current pose,
    apply_twist must not fire and the pelvis must not move."""
    from bridge.app.ecm.navigate import NavigateECM

    pos_start = await g1_robot.get_position()
    ecm = NavigateECM(robot=g1_robot)
    skill = _StubProposedSkill(
        "navigation.move_to",
        {"x": pos_start.x, "y": pos_start.y, "z": pos_start.z},
    )

    result = await ecm.execute(skill=skill, world_state={})

    pos_end = await g1_robot.get_position()
    moved = ((pos_end.x - pos_start.x) ** 2 + (pos_end.y - pos_start.y) ** 2) ** 0.5

    assert result["arrived"] is True
    assert result["position_error_m"] == 0.0
    assert result["duration_s"] == 0.0
    assert result["policy"] == "g1_onnx_locomotion"
    assert moved < 1e-3, (
        f"zero-distance dispatch moved pelvis by {moved:.4f} m; apply_twist should not have fired"
    )

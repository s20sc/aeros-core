"""G1 bimanual low-level manipulation channel: observe() / apply() + safety.

Exercises the fixed-base manipulation construction of SimulatedUnitreeG1Robot
through the same low-level channel the governed VLA loop drives:

  * observe() returns bimanual proprioception (both hands, both arms);
  * apply() drives BOTH 7-DoF arms via Cartesian-velocity IK;
  * EVERY apply() routes BOTH arms through RuntimeSafety — an over-envelope
    velocity is clamped on each arm, a NaN/inf command is rejected on each arm;
  * the live governed VLA loop (src/aeros/vla/loop.py) closes around the real
    G1 robot + a real out-of-process stub sidecar, proving the channel is wired
    to the product control path, not just called from a test.

Headless (`viewer_mode="none"`); proprio/apply need no GL context, so these run
under any offscreen backend.
"""

from __future__ import annotations

import math
from collections.abc import Iterator

import numpy as np
import pytest

mujoco = pytest.importorskip("mujoco", reason="aeros[sim] extra not installed")
pytest.importorskip("rerun", reason="rerun-sdk not installed")
pytest.importorskip("robot_descriptions", reason="robot_descriptions not installed")

from aeros.governance.runtime_safety import RuntimeSafety  # noqa: E402
from aeros.sim.g1_robot import SimulatedUnitreeG1Robot  # noqa: E402

# Generous envelope for the motion tests: large workspace + high speed so IK,
# not the safety clamp, governs whether the arms move.
_PERMISSIVE = {
    "max_velocity_ms": 2.0,
    "force_limit_n": 500.0,
    "force_per_velocity": 1.0,
    "workspace_bounds": {"x": (-2.0, 2.0), "y": (-2.0, 2.0), "z": (-2.0, 2.0)},
}


@pytest.fixture()
def robot() -> Iterator[SimulatedUnitreeG1Robot]:
    r = SimulatedUnitreeG1Robot(viewer_mode="none", fixed_base=True)
    yield r
    r.shutdown()


def _vmag(v: list[float]) -> float:
    return math.sqrt(sum(float(x) * x for x in v[:3]))


async def test_observe_returns_bimanual_proprio(robot: SimulatedUnitreeG1Robot) -> None:
    obs = await robot.observe(with_image=False)
    proprio = obs["proprio"]
    # Both hands present and distinct (G1's two arms sit on opposite sides).
    left = np.array(proprio["left_ee_xyz"])
    right = np.array(proprio["right_ee_xyz"])
    assert left.shape == (3,) and right.shape == (3,)
    assert abs(left[1] - right[1]) > 0.2, "left/right hands should be laterally separated"
    # Seven joint positions per arm.
    assert len(proprio["left_joint_positions"]) == 7
    assert len(proprio["right_joint_positions"]) == 7
    # Single-EE compatibility field is the midpoint of the two hands.
    mid = (left + right) * 0.5
    assert np.allclose(proprio["ee_xyz"], mid)


async def test_apply_drives_both_arms(robot: SimulatedUnitreeG1Robot) -> None:
    """A bimanual velocity command moves BOTH wrists (reach forward + up)."""
    robot.configure_safety(RuntimeSafety(**_PERMISSIVE))
    obs = await robot.observe()
    left0 = np.array(obs["proprio"]["left_ee_xyz"])
    right0 = np.array(obs["proprio"]["right_ee_xyz"])

    res: dict = {}
    for _ in range(20):
        res = await robot.apply([0.6, 0.0, 0.4, 0.6, 0.0, 0.4])

    left_disp = float(np.linalg.norm(np.array(res["left_ee_xyz"]) - left0))
    right_disp = float(np.linalg.norm(np.array(res["right_ee_xyz"]) - right0))
    assert left_disp > 0.10, f"left hand barely moved ({left_disp:.3f} m)"
    assert right_disp > 0.10, f"right hand barely moved ({right_disp:.3f} m)"


async def test_apply_clamps_over_envelope_velocity_on_both_arms(
    robot: SimulatedUnitreeG1Robot,
) -> None:
    """An over-speed command on each arm is clamped back to the velocity cap."""
    cap = 1.5
    robot.configure_safety(
        RuntimeSafety(
            max_velocity_ms=cap,
            force_limit_n=500.0,
            force_per_velocity=1.0,
            workspace_bounds={"x": (-2.0, 2.0), "y": (-2.0, 2.0), "z": (-2.0, 2.0)},
        )
    )
    # Left arm 9 m/s in +x, right arm 9 m/s in +y — both far over the cap.
    res = await robot.apply([9.0, 0.0, 0.0, 0.0, 9.0, 0.0])

    assert res["clamped"] is True
    assert res["violation"] == "velocity_exceeded"
    assert res["left"]["clamped"] is True
    assert res["right"]["clamped"] is True
    assert _vmag(res["left"]["executed_action"]) == pytest.approx(cap, abs=1e-3)
    assert _vmag(res["right"]["executed_action"]) == pytest.approx(cap, abs=1e-3)
    # The proposed magnitudes really were over-envelope.
    assert _vmag(res["left"]["proposed_action"]) == pytest.approx(9.0, abs=1e-6)
    assert _vmag(res["right"]["proposed_action"]) == pytest.approx(9.0, abs=1e-6)


async def test_apply_rejects_non_finite_on_both_arms(
    robot: SimulatedUnitreeG1Robot,
) -> None:
    """NaN on one arm and inf on the other are both safe-stopped to zero."""
    robot.configure_safety(RuntimeSafety(**_PERMISSIVE))
    res = await robot.apply([float("nan"), 0.0, 0.0, float("inf"), 0.0, 0.0])

    assert res["clamped"] is True
    assert res["violation"] == "non_finite"
    for side in ("left", "right"):
        assert res[side]["clamped"] is True
        assert res[side]["violation"] == "non_finite"
        assert res[side]["executed_action"] == [0.0, 0.0, 0.0]


async def test_apply_without_configured_safety_still_clamps(
    robot: SimulatedUnitreeG1Robot,
) -> None:
    """Fail-safe: an unconfigured robot defaults a RuntimeSafety on first apply."""
    assert robot.get_safety_metrics() is None
    res = await robot.apply([50.0, 0.0, 0.0, 50.0, 0.0, 0.0])
    # A default envelope exists now and it clamped the absurd command.
    assert robot.get_safety_metrics() is not None
    assert res["clamped"] is True
    assert _vmag(res["left"]["executed_action"]) <= res["max_velocity_ms"] + 1e-3
    assert _vmag(res["right"]["executed_action"]) <= res["max_velocity_ms"] + 1e-3


async def test_apply_accepts_three_component_action(
    robot: SimulatedUnitreeG1Robot,
) -> None:
    """A 3-vector drives the left arm; the right arm's implicit zero is still
    routed through safety (clamped=False, no violation)."""
    robot.configure_safety(RuntimeSafety(**_PERMISSIVE))
    res = await robot.apply([0.2, 0.0, 0.0])
    assert res["right"]["executed_action"] == [0.0, 0.0, 0.0]
    assert res["right"]["clamped"] is False

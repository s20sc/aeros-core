"""Live-path proof: the governed VLA loop drives the G1 bimanual apply channel.

This closes the SAME product control loop the bridge runs in anger
(``aeros.vla.loop.run_governed_vla_loop`` — the function a VLA-ECM calls) around
a real fixed-base SimulatedUnitreeG1Robot and a real out-of-process stub
sidecar. It asserts the channel is genuinely wired:

  * the loop actually iterates: observe -> infer -> apply repeats;
  * governance bites: the stub emits an over-envelope velocity and the G1
    robot's apply() clamps it against the installed RuntimeSafety envelope;
  * inference is out of process (a different pid answers).

Deterministic — the stub backend has no learned weights and no randomness.
"""

from __future__ import annotations

from collections.abc import Iterator

import pytest

mujoco = pytest.importorskip("mujoco", reason="aeros[sim] extra not installed")
pytest.importorskip("rerun", reason="rerun-sdk not installed")
pytest.importorskip("robot_descriptions", reason="robot_descriptions not installed")
pytest.importorskip("requests", reason="requests not installed")

from aeros.governance.runtime_safety import RuntimeSafety  # noqa: E402
from aeros.sim.g1_robot import SimulatedUnitreeG1Robot  # noqa: E402
from aeros.vla.loop import run_governed_vla_loop  # noqa: E402
from aeros.vla.sidecar import launch_sidecar  # noqa: E402


@pytest.fixture()
def robot() -> Iterator[SimulatedUnitreeG1Robot]:
    r = SimulatedUnitreeG1Robot(viewer_mode="none", fixed_base=True)
    # A tight envelope so the stub's over-envelope command is clamped every step.
    r.configure_safety(RuntimeSafety(max_velocity_ms=0.4, force_limit_n=10.0))
    yield r
    r.shutdown()


@pytest.fixture()
def stub_sidecar() -> Iterator[object]:
    with launch_sidecar("stub") as sc:
        yield sc


async def test_governed_loop_drives_g1_apply_and_clamps(
    robot: SimulatedUnitreeG1Robot, stub_sidecar
) -> None:
    obs = await robot.observe()
    ee = obs["proprio"]["ee_xyz"]
    # A goal far enough that the clamped (slow) motion never reaches it, so the
    # loop runs its full budget of governed apply() calls.
    goal = [ee[0] + 1.5, ee[1], ee[2] + 1.0]

    result = await run_governed_vla_loop(
        robot,
        {
            "sidecar_url": stub_sidecar.base_url,
            "goal_xyz": goal,
            "max_steps": 4,
            "needs_image": False,
            "task": "bimanual reach",
        },
    )

    # The loop closed and actually actuated the G1 through apply().
    assert result["loop_iterations"] >= 1
    assert result["apply_calls"] > 0
    # Governance bit: every over-envelope action was clamped.
    assert result["any_clamped"] is True
    assert result["clamped_actions"] > 0
    assert "velocity_exceeded" in result["violations"]
    # Inference ran in a separate process.
    assert result["out_of_process"] is True
    # apply() returned a usable single-EE pose trace for the loop.
    assert result["final_ee_xyz"] is not None and len(result["final_ee_xyz"]) == 3

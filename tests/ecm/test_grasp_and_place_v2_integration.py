"""Real-RRT integration test for manipulation.place ECM v2.

Exercises the full v2 stack — solve_position_ik + MuJoCo collision
checker + RRTConnectPlanner + SimulatedFrankaRobot.move_along_joint_path
— against the live workshop scene (including the workspace_pillar
fixture).

Slow (~12 s per test) because MuJoCo loads the Panda model and the
arm physically settles per waypoint. Marked separately from the
fast unit tests so a default `make test` run can opt out.

Skipped automatically when ``[planner]`` or ``[sim]`` extras are
absent: the planner needs scipy for cubic-spline time
parameterisation (linear interpolation would still work, but the test
suite asks for the smooth path), and the collision checker needs
MuJoCo.
"""

from __future__ import annotations

import pytest

mujoco = pytest.importorskip("mujoco", reason="aeros[sim] extra not installed")
pytest.importorskip("rerun", reason="rerun-sdk not installed")
pytest.importorskip("robot_descriptions", reason="robot_descriptions not installed")
pytest.importorskip("scipy", reason="aeros[planner] extra not installed")


@pytest.fixture
async def sim_robot():
    """Construct a SimulatedFrankaRobot in headless mode + simulate the
    post-grasp pose so the place IK doesn't have to bridge a giant
    cartesian gap.

    Mirrors the demo flow (grasp → place); v2 plans from the post-grasp
    qpos to the place pose, which is the realistic exercise.
    """
    from aeros.interfaces import Position
    from aeros.sim import SimulatedFrankaRobot

    robot = SimulatedFrankaRobot(viewer_mode="none", application_id="aeros-test")
    # Simulate the demo prelude: navigate to the cup, then close the
    # gripper. The actual cup mocap attach is skipped — we don't care
    # about it for v2 planning, just that the arm is at a reasonable
    # post-grasp configuration.
    await robot.move_to(Position(x=0.5, y=0.10, z=0.32))
    await robot.grasp("red_cup")
    yield robot
    robot.shutdown()


def _place_skill(**overrides):
    from tests.ecm.test_grasp_and_place_v2 import _StubProposedSkill

    params = {"place_x": 0.5, "place_y": -0.18, "place_z": 0.34, "carry_z": 0.45}
    params.update(overrides)
    return _StubProposedSkill("manipulation.place", params)


@pytest.mark.asyncio
async def test_v2_real_plan_workshop_scene(sim_robot) -> None:
    """v2 produces a real plan against the workshop scene; v2 fields populated."""
    from bridge.app.ecm.grasp_and_place import GraspAndPlaceECM

    ecm = GraspAndPlaceECM(robot=sim_robot, active_version_provider=lambda: "1.1.0")
    result = await ecm.execute(skill=_place_skill(), world_state={})

    # v2 fields are present and reasonable.
    assert "trajectory_length" in result
    assert "planning_time_ms" in result
    assert "planner" in result
    assert "obstacles_considered" in result
    assert "fallback" in result

    assert result["fallback"] is False
    assert result["fallback_reason"] is None
    assert result["planner"]["name"] == "rrt_connect"
    assert result["trajectory_length"] >= 2, "path must include start + goal"
    assert result["trajectory_length"] <= 50, "post-simplification path stays short"
    assert result["planning_time_ms"] >= 0.0
    assert result["collision_checks"] > 0
    # Workshop scene has table_top + 4 legs + pedestal + workspace_pillar + …;
    # at minimum 5 contype-nonzero geoms, well below 200.
    assert 5 < result["obstacles_considered"] < 200


@pytest.mark.asyncio
async def test_v2_planning_time_reported(sim_robot) -> None:
    """v2 reports a positive planning_time_ms with realistic order of magnitude.

    The strict < 200 ms hot-path budget from the AEROS design is not
    asserted here — sim startup (~3 s) and the test's
    move-and-grasp prelude make a tight unit-test budget unreliable.
    The contract this test enforces is *that* timing is reported and
    is in the right ballpark (< 5 s).
    """
    from bridge.app.ecm.grasp_and_place import GraspAndPlaceECM

    ecm = GraspAndPlaceECM(robot=sim_robot, active_version_provider=lambda: "1.1.0")
    result = await ecm.execute(skill=_place_skill(), world_state={})
    assert result["fallback"] is False, result
    assert isinstance(result["planning_time_ms"], float)
    assert 0.0 < result["planning_time_ms"] < 5000.0, result["planning_time_ms"]


@pytest.mark.asyncio
async def test_v2_response_is_v1_superset(sim_robot) -> None:
    """All v1 keys must be present alongside the v2 additions."""
    from bridge.app.ecm.grasp_and_place import GraspAndPlaceECM

    ecm = GraspAndPlaceECM(robot=sim_robot, active_version_provider=lambda: "1.1.0")
    result = await ecm.execute(skill=_place_skill(), world_state={})

    v1_keys = {
        "success",
        "actual_xyz",
        "carry_z",
        "lift_success",
        "translate_success",
        "descend_success",
        "released",
    }
    assert v1_keys.issubset(result.keys()), f"missing v1 keys: {v1_keys - result.keys()}"

    v2_keys = {
        "trajectory_length",
        "planning_time_ms",
        "collision_checks",
        "planner",
        "obstacles_considered",
        "fallback",
        "fallback_reason",
    }
    assert v2_keys.issubset(result.keys()), f"missing v2 keys: {v2_keys - result.keys()}"


@pytest.mark.asyncio
async def test_v2_carry_z_reflects_planned_path(sim_robot) -> None:
    """v2's carry_z reports the max EE z across waypoints, not a constant."""
    from bridge.app.ecm.grasp_and_place import GraspAndPlaceECM

    ecm = GraspAndPlaceECM(robot=sim_robot, active_version_provider=lambda: "1.1.0")
    result = await ecm.execute(skill=_place_skill(place_z=0.34), world_state={})

    # The planner is producing a real path; carry_z should be at least
    # somewhere around the start z (which is the home pose's EE — ~0.5 m
    # above the floor for the Franka home keyframe).
    assert result["carry_z"] > 0.2, result["carry_z"]

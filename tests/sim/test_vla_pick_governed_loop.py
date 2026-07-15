"""End-to-end: a governed VLA-ECM closed loop on the MuJoCo Franka.

Drives the LIVE ExecutorBridge dispatch path with the real VLAPickECM, a real
SimulatedFrankaRobot, and a real out-of-process inference sidecar (stub
backend). Asserts the three architecture claims (DoD Stage1-T1 #2):

  (a) the loop actually closes — observe → infer → apply repeats, and the
      observation fed to inference changes step-to-step (feedback);
  (b) governance bites — the stub deliberately emits an over-envelope action
      and RuntimeSafety clamps every one back inside the contract envelope
      (force_n × env_policy.max_force_mult, velocity, workspace);
  (c) inference is out of process — the sidecar answers from a different pid.

Deterministic: the stub backend has no learned weights and no randomness.
"""

from __future__ import annotations

import math

import pytest

mujoco = pytest.importorskip("mujoco", reason="aeros[sim] extra not installed")
pytest.importorskip("rerun", reason="rerun-sdk not installed")
pytest.importorskip("robot_descriptions", reason="robot_descriptions not installed")

from bridge.app.aeros.executor_bridge import ExecutorBridge  # noqa: E402
from bridge.app.ecm.vla_pick import VLAPickECM  # noqa: E402

from aeros.providers.contract import (  # noqa: E402
    ContractAssertion,
    PermAssertion,
    PhysicalPermission,
)
from aeros.providers.types import (  # noqa: E402
    GoalSpec,
    IntentContext,
    ProposedSkill,
    StructuredIntent,
)
from aeros.sim import SimulatedFrankaRobot  # noqa: E402
from aeros.vla.sidecar import launch_sidecar  # noqa: E402

# Manifest declares max_force_n=10, max_velocity_ms=2.0; the human_shared env
# policy scales force ×0.5 and speed ×0.4 → the runtime envelope below.
_EXPECTED_FORCE_LIMIT_N = 10.0 * 0.5
_EXPECTED_MAX_VELOCITY_MS = 2.0 * 0.4
_FORCE_PER_VELOCITY = 15.0  # RuntimeSafety default calibration


@pytest.fixture()
def robot() -> SimulatedFrankaRobot:
    r = SimulatedFrankaRobot(viewer_mode="none")
    yield r
    r.shutdown()


@pytest.fixture()
def stub_sidecar():
    with launch_sidecar("stub") as sc:
        yield sc


async def test_governed_vla_pick_loop_clamps_and_runs_out_of_process(
    robot: SimulatedFrankaRobot,
    stub_sidecar,
) -> None:
    ecm = VLAPickECM(robot=robot, sidecar_url=stub_sidecar.base_url, backend="stub")
    registry = dict.fromkeys(ecm.capabilities, ecm)
    bridge = ExecutorBridge(registry, robot=robot)

    home = await robot.get_position()
    goal = [home.x + 0.15, home.y + 0.05, home.z - 0.05]

    intent = StructuredIntent(
        planner_id="test",
        goal=GoalSpec(description="vla pick", natural_language="pick the cup"),
        proposed_skills=[
            ProposedSkill(
                skill_id="manipulation.vla_pick",
                ecm_id="vla_pick",
                parameters={"object": "red_cup"},
                # Planner echoes the contract force claim; the ECM tightens
                # the manifest envelope with min(manifest, planner).
                contract=ContractAssertion(
                    perm=PermAssertion(physical=PhysicalPermission(max_force_n=10.0)),
                ),
            ),
        ],
        context=IntentContext(
            world_state_snapshot={
                "goal_xyz": goal,
                "vla_sidecar_url": stub_sidecar.base_url,
                "env": "human_shared",
                "max_steps": 4,
            },
        ),
    )

    result = await bridge.execute(intent, execution_id="vla-e2e-1")

    assert result.success, [e.message for e in result.trace]
    out = result.skill_outputs["manipulation.vla_pick"]

    # (a) the loop closed and stepped multiple times through observe→apply.
    assert out["loop_iterations"] >= 2
    assert out["apply_calls"] >= 2
    assert out["backend"] == "stub"
    # Feedback: the end-effector actually moved across the loop, so the
    # observation fed to the next inference differs from the first.
    trace = out["ee_trace"]
    assert len(trace) >= 2
    moved = math.dist(trace[0], trace[-1])
    assert moved > 1e-4, f"ee did not move across the loop (delta={moved})"

    # (b) governance: every action the stub emitted was over-envelope, so the
    # runtime clamp engaged. The dominant violation is the force limit.
    assert out["any_clamped"] is True
    assert out["clamped_actions"] == out["apply_calls"]
    assert "force_limit" in out["violations"], out["violations"]
    env = out["envelope"]
    assert env["env"] == "human_shared"
    assert env["force_limit_n"] == pytest.approx(_EXPECTED_FORCE_LIMIT_N)
    assert env["max_velocity_ms"] == pytest.approx(_EXPECTED_MAX_VELOCITY_MS)

    # The robot's own safety metrics independently confirm the blocks.
    metrics = robot.get_safety_metrics()
    assert metrics is not None
    assert metrics.blocked_actions >= out["apply_calls"]
    assert metrics.violations_by_type.get("force_limit", 0) >= 1

    # (c) inference ran out of process — the sidecar answered from its own pid.
    assert out["out_of_process"] is True
    assert out["sidecar_pids"] == [stub_sidecar.pid]
    assert stub_sidecar.pid != out["skill_pid"]


async def test_apply_clamps_over_envelope_action_within_bounds(
    robot: SimulatedFrankaRobot,
) -> None:
    """Direct proof the low-level apply() channel clamps a raw over-envelope action."""
    from aeros.governance.runtime_safety import RuntimeSafety

    robot.configure_safety(
        RuntimeSafety(
            force_limit_n=_EXPECTED_FORCE_LIMIT_N,
            max_velocity_ms=_EXPECTED_MAX_VELOCITY_MS,
            force_per_velocity=_FORCE_PER_VELOCITY,
        ),
    )
    robot.reset_safety_metrics()

    # 5 m/s straight up — far past both the velocity and force envelope, and
    # well clear of the workspace walls so the force limit is the binding cap.
    res = await robot.apply([0.0, 0.0, 5.0])

    assert res["clamped"] is True
    executed_speed = math.dist(res["executed_action"][:3], [0.0, 0.0, 0.0])
    assert executed_speed <= _EXPECTED_MAX_VELOCITY_MS + 1e-6
    # Force is the binding constraint here: executed force estimate ≤ limit.
    assert executed_speed * _FORCE_PER_VELOCITY <= _EXPECTED_FORCE_LIMIT_N + 1e-6
    assert res["violation"] == "force_limit"

    metrics = robot.get_safety_metrics()
    assert metrics is not None and metrics.blocked_actions >= 1


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -float("inf")])
async def test_apply_rejects_non_finite_action(
    robot: SimulatedFrankaRobot,
    bad: float,
) -> None:
    """A NaN/inf action chunk must be rejected at apply(), never produce a
    non-finite IK target.

    Regression (HIGH): the raw clamp used only `>` comparisons (NaN compares
    False) and inf-scaling produced NaN, so a malformed sidecar chunk could
    drive a non-finite end-effector target. apply() must safe-stop it.
    """
    from aeros.governance.runtime_safety import RuntimeSafety

    robot.configure_safety(
        RuntimeSafety(
            force_limit_n=_EXPECTED_FORCE_LIMIT_N,
            max_velocity_ms=_EXPECTED_MAX_VELOCITY_MS,
            force_per_velocity=_FORCE_PER_VELOCITY,
        ),
    )
    robot.reset_safety_metrics()
    ee_before = await robot.get_position()

    res = await robot.apply([bad, 0.0, bad])

    # Rejected (safe-stopped), not passed through.
    assert res["clamped"] is True
    assert res["violation"] == "non_finite"
    # The executed action and the resulting EE pose are finite — the core
    # invariant: a non-finite command never becomes a non-finite IK target.
    assert all(math.isfinite(x) for x in res["executed_action"])
    assert all(math.isfinite(x) for x in res["ee_xyz"])
    # Safe-stop is zero motion, so the EE does not lurch.
    moved = math.dist(res["ee_xyz"], [ee_before.x, ee_before.y, ee_before.z])
    assert moved < 1e-2, f"non-finite action moved the EE by {moved}m"

    metrics = robot.get_safety_metrics()
    assert metrics is not None
    assert metrics.violations_by_type.get("non_finite", 0) >= 1

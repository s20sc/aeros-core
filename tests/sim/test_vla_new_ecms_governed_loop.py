"""End-to-end: the three new Franka VLA-ECMs run the governed closed loop.

Drives the LIVE ExecutorBridge dispatch path for ``vla_pour_water`` /
``vla_place_plate`` / ``vla_place_bowl`` with a real SimulatedFrankaRobot and a
real out-of-process inference sidecar (stub backend). Each ECM is exercised two
ways (DoD Stage1-T2 #1):

  (clamp) the loop closes — observe → infer → apply repeats and the EE moves —
    AND every over-envelope action the stub emits is clamped by RuntimeSafety to
    the ECM's own contract envelope (force_n × env_policy.max_force_mult, etc.),
    with the dominant violation being the force limit; inference runs out of
    process (sidecar pid != skill pid);
  (reject) a NaN action chunk coming back from the sidecar is rejected by the
    governed loop BEFORE any action reaches apply() — apply_calls == 0, the
    episode is not a success.

Deterministic: the stub backend has no learned weights and no randomness.
"""

from __future__ import annotations

import math
from typing import Any

import pytest

mujoco = pytest.importorskip("mujoco", reason="aeros[sim] extra not installed")
pytest.importorskip("rerun", reason="rerun-sdk not installed")
pytest.importorskip("robot_descriptions", reason="robot_descriptions not installed")

from bridge.app.aeros.executor_bridge import ExecutorBridge  # noqa: E402
from bridge.app.ecm.vla_base import result_is_success  # noqa: E402
from bridge.app.ecm.vla_place_bowl import VLAPlaceBowlECM  # noqa: E402
from bridge.app.ecm.vla_place_plate import VLAPlacePlateECM  # noqa: E402
from bridge.app.ecm.vla_pour_water import VLAPourWaterECM  # noqa: E402

from aeros.providers.types import (  # noqa: E402
    GoalSpec,
    IntentContext,
    ProposedSkill,
    StructuredIntent,
)
from aeros.sim import SimulatedFrankaRobot  # noqa: E402
from aeros.vla.client import VLASidecarClient  # noqa: E402
from aeros.vla.sidecar import launch_sidecar  # noqa: E402

# human_shared env policy scales force ×0.5, speed ×0.4 (same as vla_pick e2e).
_FORCE_MULT = 0.5
_SPEED_MULT = 0.4


class _ECMSpec:
    def __init__(
        self,
        ecm_cls: type,
        capability: str,
        ecm_id: str,
        manifest_force_n: float,
        manifest_velocity_ms: float,
    ) -> None:
        self.ecm_cls = ecm_cls
        self.capability = capability
        self.ecm_id = ecm_id
        self.manifest_force_n = manifest_force_n
        self.manifest_velocity_ms = manifest_velocity_ms


_SPECS = [
    _ECMSpec(VLAPourWaterECM, "manipulation.vla_pour_water", "vla_pour_water", 6.0, 0.8),
    _ECMSpec(VLAPlacePlateECM, "manipulation.vla_place_plate", "vla_place_plate", 12.0, 1.2),
    _ECMSpec(VLAPlaceBowlECM, "manipulation.vla_place_bowl", "vla_place_bowl", 10.0, 1.0),
]
_IDS = [s.ecm_id for s in _SPECS]


@pytest.fixture()
def robot() -> SimulatedFrankaRobot:
    r = SimulatedFrankaRobot(viewer_mode="none")
    yield r
    r.shutdown()


@pytest.fixture()
def stub_sidecar():
    with launch_sidecar("stub") as sc:
        yield sc


def _intent(spec: _ECMSpec, goal: list[float], sidecar_url: str) -> StructuredIntent:
    return StructuredIntent(
        planner_id="test",
        goal=GoalSpec(description="vla skill", natural_language="run the governed vla skill"),
        proposed_skills=[
            ProposedSkill(
                skill_id=spec.capability,
                ecm_id=spec.ecm_id,
                parameters={"object": "target"},
            ),
        ],
        context=IntentContext(
            world_state_snapshot={
                "goal_xyz": goal,
                "vla_sidecar_url": sidecar_url,
                "env": "human_shared",
                "max_steps": 4,
            },
        ),
    )


@pytest.mark.parametrize("spec", _SPECS, ids=_IDS)
async def test_governed_loop_clamps_over_envelope(
    spec: _ECMSpec,
    robot: SimulatedFrankaRobot,
    stub_sidecar,
) -> None:
    ecm = spec.ecm_cls(robot=robot, sidecar_url=stub_sidecar.base_url, backend="stub")
    registry = dict.fromkeys(ecm.capabilities, ecm)
    bridge = ExecutorBridge(registry, robot=robot)

    # Aim away from the +x workspace wall (the home EE already sits inside the
    # wall's bound margin): if the workspace clamp zeroed the dominant axis the
    # residual velocity could fall under the force cap and the binding violation
    # would be workspace_bounds, not force. Moving toward -x keeps the full
    # over-envelope command pointed into open space so force is what bites.
    home = await robot.get_position()
    goal = [home.x - 0.15, home.y + 0.05, home.z - 0.05]

    result = await bridge.execute(
        _intent(spec, goal, stub_sidecar.base_url), execution_id=f"{spec.ecm_id}-e2e"
    )

    assert result.success, [e.message for e in result.trace]
    out = result.skill_outputs[spec.capability]

    # (a) the loop closed and stepped multiple times through observe→apply.
    assert out["loop_iterations"] >= 2
    assert out["apply_calls"] >= 2
    assert out["backend"] == "stub"
    trace = out["ee_trace"]
    assert len(trace) >= 2
    moved = math.dist(trace[0], trace[-1])
    assert moved > 1e-4, f"ee did not move across the loop (delta={moved})"

    # (b) governance bit: every over-envelope action was clamped, force dominates.
    assert out["any_clamped"] is True
    assert out["clamped_actions"] == out["apply_calls"]
    assert "force_limit" in out["violations"], out["violations"]
    env = out["envelope"]
    assert env["env"] == "human_shared"
    assert env["manifest_max_force_n"] == pytest.approx(spec.manifest_force_n)
    assert env["force_limit_n"] == pytest.approx(spec.manifest_force_n * _FORCE_MULT)
    assert env["max_velocity_ms"] == pytest.approx(spec.manifest_velocity_ms * _SPEED_MULT)

    metrics = robot.get_safety_metrics()
    assert metrics is not None
    assert metrics.blocked_actions >= out["apply_calls"]
    assert metrics.violations_by_type.get("force_limit", 0) >= 1

    # (c) inference ran out of process.
    assert out["out_of_process"] is True
    assert out["sidecar_pids"] == [stub_sidecar.pid]
    assert stub_sidecar.pid != out["skill_pid"]


@pytest.mark.parametrize("spec", _SPECS, ids=_IDS)
async def test_nan_chunk_rejected_before_apply(
    spec: _ECMSpec,
    robot: SimulatedFrankaRobot,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A NaN action chunk from the sidecar is rejected by the governed loop
    before it can reach the (real) robot's apply() — nothing is actuated, and the
    episode is not scored as a governed success."""
    nan_chunk = {
        "actions": [[float("nan"), 0.0, 0.0]],
        "server_pid": 999999,
        "done": False,
        "backend": "stub",
    }
    monkeypatch.setattr(VLASidecarClient, "infer", lambda self, obs: dict(nan_chunk))

    ecm = spec.ecm_cls(robot=robot, sidecar_url="http://127.0.0.1:0", backend="stub")
    registry = dict.fromkeys(ecm.capabilities, ecm)
    bridge = ExecutorBridge(registry, robot=robot)
    robot.reset_safety_metrics()

    home = await robot.get_position()
    goal = [home.x + 0.1, home.y, home.z]
    result = await bridge.execute(
        _intent(spec, goal, "http://127.0.0.1:0"), execution_id=f"{spec.ecm_id}-nan"
    )

    out: dict[str, Any] = result.skill_outputs[spec.capability]
    assert out["status"] == "failed"
    assert out["reason"] == "non_finite_action"
    # The NaN never reached the motors — rejected at the loop's wire-contract gate.
    assert out["apply_calls"] == 0
    assert out["success"] is False
    assert result_is_success(out) is False
    # And the robot never actuated anything, so no clamp/motion happened.
    metrics = robot.get_safety_metrics()
    assert metrics is None or metrics.blocked_actions == 0

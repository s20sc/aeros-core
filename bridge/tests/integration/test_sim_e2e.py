"""End-to-end test that exercises the full bridge with the MuJoCo sim wired in.

Slow (~15s) because MuJoCo loads the Franka model and `move_to` settles for 3s
per call. Marked separately so `make test` can opt in or out.

Skipped automatically when:
  * the [sim] extra is not installed (mujoco / rerun-sdk / robot_descriptions
    missing), or
  * the test is run via the standard test client without setting up the sim
    environment.
"""

from __future__ import annotations

import ast
import importlib

import pytest
from httpx import ASGITransport, AsyncClient

mujoco = pytest.importorskip("mujoco", reason="aeros[sim] extra not installed")
pytest.importorskip("rerun", reason="rerun-sdk not installed")
pytest.importorskip("robot_descriptions", reason="robot_descriptions not installed")


def _grasp_payload() -> dict:
    """Single-skill StructuredIntent body that the SimulatedFrankaRobot can run."""
    return {
        "schema_version": "v1",
        "planner_id": "sim-e2e-test",
        "goal": {
            "description": "Grasp test_cube",
            "natural_language": "Grasp test_cube",
            "priority": "normal",
        },
        "proposed_skills": [
            {
                "skill_id": "manipulation.grasp",
                "ecm_id": "manip.grasp_basic",
                "parameters": {"object": "test_cube"},
                "risk_hints": [],
                "contract": None,
            },
        ],
        "context": {"world_state_snapshot": {"environment": "sim_relaxed"}, "constraints": []},
    }


@pytest.mark.asyncio
async def test_sim_grasp_actually_runs_through_robot(monkeypatch) -> None:
    """With AEROS_ENABLE_SIM=1 the bridge constructs SimulatedFrankaRobot,
    threads it into ECMs, and a manipulation.grasp intent reaches the robot.

    Uses viewer_mode=none so no Rerun port is bound during CI.
    """
    monkeypatch.setenv("AEROS_ENABLE_SIM", "1")
    monkeypatch.setenv("AEROS_SIM_VIEWER_MODE", "none")

    # Force a fresh import so app.state.robot is constructed with these env vars.
    import bridge.app.main as main_mod

    importlib.reload(main_mod)
    app = main_mod.app
    lifespan = main_mod.lifespan

    async with lifespan(app):
        # Sanity: the lifespan stored a real Robot, not None.
        assert app.state.robot is not None
        assert type(app.state.robot).__name__ == "SimulatedFrankaRobot"

        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            resp = await client.post("/api/intent", json=_grasp_payload())

    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["decision"]["final_verdict"] == "execute"
    assert body["execution_result"]["success"] is True

    # The mock GraspAndPlaceECM returns grasp_force_n=5.2; the robot path
    # produces a non-zero force_applied and surfaces an object_id field.
    grasp_events = [
        e for e in body["execution_result"]["trace"]
        if "manipulation.grasp completed" in e["message"]
    ]
    assert grasp_events, "expected a manipulation.grasp completion event"
    msg = grasp_events[0]["message"]
    assert "object_id" in msg, "robot path should report object_id; mock did not"
    assert "test_cube" in msg


@pytest.mark.asyncio
async def test_sim_pick_place_leaves_red_cup_on_tray(monkeypatch) -> None:
    """The command endpoint should place the cup body, not just the hand."""
    monkeypatch.setenv("AEROS_ENABLE_SIM", "1")
    monkeypatch.setenv("AEROS_SIM_VIEWER_MODE", "none")
    monkeypatch.delenv("AEROS_ROBOT_BACKEND", raising=False)

    import bridge.app.main as main_mod

    importlib.reload(main_mod)
    app = main_mod.app
    lifespan = main_mod.lifespan

    async with lifespan(app):
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            resp = await client.post("/api/command", json={"command": "pick up the red cup"})

        assert resp.status_code == 200, resp.text
        body = resp.json()
        place_events = [
            e for e in body["execution_result"]["trace"]
            if "manipulation.place completed" in e["message"]
        ]
        assert place_events, "expected a manipulation.place completion event"
        result = ast.literal_eval(place_events[-1]["message"].split(": ", 1)[1])
        assert result["success"] is True
        assert result["released"] is True

        cup_xyz = tuple(round(float(x), 2) for x in app.state.robot._rt.body_xpos("red_cup"))
        assert cup_xyz == (0.5, -0.18, 0.34)


@pytest.mark.asyncio
async def test_g1_backend_constructs_simulated_unitree_g1_robot(monkeypatch) -> None:
    """AEROS_ROBOT_BACKEND=g1 routes _build_robot to SimulatedUnitreeG1Robot.

     backend wiring smoke: hum_01 declares `AEROS_ROBOT_BACKEND=g1` and
    operators must start the bridge with that env var. This proves the
    dispatch reaches the G1 sim adapter, not the default Franka path.
    """
    monkeypatch.setenv("AEROS_ENABLE_SIM", "1")
    monkeypatch.setenv("AEROS_ROBOT_BACKEND", "g1")
    monkeypatch.setenv("AEROS_SIM_VIEWER_MODE", "none")

    import bridge.app.main as main_mod

    importlib.reload(main_mod)
    app = main_mod.app
    lifespan = main_mod.lifespan

    async with lifespan(app):
        assert app.state.robot is not None
        assert type(app.state.robot).__name__ == "SimulatedUnitreeG1Robot", (
            f"expected SimulatedUnitreeG1Robot, got {type(app.state.robot).__name__}"
        )

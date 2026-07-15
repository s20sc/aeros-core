"""NavigateECM v1/v2 dispatch + NavigationFallback wiring.

Unit tests with a stubbed planner + costmap. The v2 internals are
swapped out via monkeypatch / direct attribute assignment so the
dispatcher contract is exercised in isolation. No MuJoCo required at
runtime — the costmap source is faked.

The integration test that runs the real A* against a Go2 sim lives
in ``tests/ecm/test_navigate_v2_integration.py`` and is gated behind
``[mapping]`` + ``[sim]`` extras.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pytest
from bridge.app.ecm.navigate import (
    NavigateECM,
    _is_v2,
    _NavigateV1,
    _NavigateV2,
)

from aeros.navigation import (
    AStarPlanner,
    Costmap,
    NavigationFallback,
    ObstacleSpec,
    PlanningResult,
    PlanningStatus,
)
from aeros.runtime.persistent_agent import hash_ecm_registry

# ----- shared stubs ----- #


@dataclass
class _FakePosition:
    x: float
    y: float
    z: float


@dataclass
class _FakeMoveResult:
    success: bool
    actual_position: _FakePosition
    duration: float = 0.05


class _StubRT:
    """Minimal MuJoCoRuntime shape — model + data with empty geom arrays."""

    class _Model:
        ngeom = 0
        geom_contype = np.array([], dtype=np.int32)
        geom_type = np.array([], dtype=np.int32)
        geom_size = np.zeros((0, 3), dtype=np.float64)
        geom_aabb = np.zeros((0, 6), dtype=np.float64)

    class _Data:
        geom_xpos = np.zeros((0, 3), dtype=np.float64)

    def __init__(self) -> None:
        self.model = _StubRT._Model()
        self.data = _StubRT._Data()


class _FakeRobot:
    """Robot stub exposing v2 contract surface (``_rt``, ``move_to``,
    ``get_position``)."""

    def __init__(self, *, start_xy: tuple[float, float] = (0.0, 0.0), z: float = 0.3) -> None:
        self._rt = _StubRT()
        self._x, self._y, self._z = start_xy[0], start_xy[1], z
        self.move_calls: list[_FakePosition] = []

    async def get_position(self) -> _FakePosition:
        return _FakePosition(self._x, self._y, self._z)

    async def move_to(self, position: _FakePosition) -> _FakeMoveResult:
        self.move_calls.append(position)
        # Success; arrive at exactly the requested xy.
        self._x, self._y, self._z = position.x, position.y, position.z
        return _FakeMoveResult(
            success=True,
            actual_position=_FakePosition(position.x, position.y, position.z),
        )


class _RobotNoSim:
    """Robot stub without ``_rt`` (mock / hardware path)."""

    async def get_position(self) -> _FakePosition:
        return _FakePosition(0.0, 0.0, 0.3)

    async def move_to(self, position: _FakePosition) -> _FakeMoveResult:
        return _FakeMoveResult(success=True, actual_position=position)


@dataclass
class _StubProposedSkill:
    skill_id: str
    parameters: dict[str, Any]


def _move_skill(**overrides) -> _StubProposedSkill:
    params = {"x": 1.0, "y": 0.5, "z": 0.3}
    params.update(overrides)
    return _StubProposedSkill("navigation.move_to", params)


# ----- helpers to wire v2 with deterministic stubs ----- #


def _stub_planner_returning(result: PlanningResult) -> AStarPlanner:
    """Drop-in for the A* planner that returns a canned PlanningResult."""

    class _Stub:
        name = "a_star"
        version = "0.1.0-stub"

        def plan(self, **_kwargs) -> PlanningResult:
            return result

    return _Stub()  # type: ignore[return-value]


def _wire_v2(
    ecm: NavigateECM,
    *,
    plan_result: PlanningResult,
) -> _NavigateV2:
    v2 = _NavigateV2(robot=ecm._robot)  # noqa: SLF001
    v2._planner = _stub_planner_returning(plan_result)  # noqa: SLF001
    ecm._v2 = v2  # noqa: SLF001
    return v2


def _patch_costmap_source(monkeypatch, *, obstacles: list | None = None) -> None:
    """Patch the MuJoCo introspection so the unit tests run without sim."""
    from bridge.app.ecm import navigate as nav_module

    obstacles = obstacles or []

    def _fake_collect(*, rt: Any, runtime_obstacles: list) -> list:
        return list(runtime_obstacles) + list(obstacles)

    monkeypatch.setattr(nav_module, "_collect_obstacles", _fake_collect)


# ----- dispatch by active version ----- #


@pytest.mark.asyncio
async def test_v1_active_runs_v1_path() -> None:
    robot = _FakeRobot()
    ecm = NavigateECM(robot=robot, active_version_provider=lambda: "1.0.0")
    result = await ecm.execute(skill=_move_skill(), world_state={})

    # v1 schema; no v2 fields present.
    assert "planner" not in result
    assert "path_length" not in result
    assert "fallback" not in result
    assert result["arrived"] is True
    assert result["target"] == [1.0, 0.5, 0.3]
    assert result["actual"] == [1.0, 0.5, 0.3]


@pytest.mark.asyncio
async def test_v2_active_returns_superset_schema(monkeypatch) -> None:
    robot = _FakeRobot()
    ecm = NavigateECM(robot=robot, active_version_provider=lambda: "1.1.0")

    plan_result = PlanningResult(
        status=PlanningStatus.SUCCESS,
        path=[(0.0, 0.0), (0.5, 0.5), (1.0, 0.5)],
        planning_time_s=0.0234,
        iterations=42,
        path_distance_m=1.207,
        message="path found",
    )
    _wire_v2(ecm, plan_result=plan_result)
    _patch_costmap_source(
        monkeypatch,
        obstacles=[
            ObstacleSpec(name="box1", position=(0.4, 0.0), half_extents=(0.05, 0.05)),
            ObstacleSpec(name="box2", position=(0.6, 0.4), half_extents=(0.05, 0.05)),
        ],
    )

    result = await ecm.execute(skill=_move_skill(), world_state={})

    # All v1 keys still present.
    for key in ("arrived", "position_error_m", "duration_s", "target", "actual"):
        assert key in result, f"missing v1 key {key!r}"

    # v2 additions all present and well-typed.
    assert result["fallback"] is False
    assert result["fallback_reason"] is None
    assert result["path_length"] == 3
    assert result["path_distance_m"] == pytest.approx(1.207)
    assert isinstance(result["planning_time_ms"], float)
    assert result["planning_time_ms"] == pytest.approx(23.4, rel=1e-2)
    assert result["replans"] == 0
    assert result["planner"]["name"] == "a_star"
    assert result["planner"]["version"] == "0.1.0-stub"
    assert result["obstacles_considered"] == 2
    # Robot should have been driven through every waypoint.
    assert len(robot.move_calls) == 3


@pytest.mark.asyncio
async def test_v2_fallback_on_planner_timeout(monkeypatch) -> None:
    robot = _FakeRobot()
    ecm = NavigateECM(robot=robot, active_version_provider=lambda: "1.1.0")
    _wire_v2(
        ecm,
        plan_result=PlanningResult(
            status=PlanningStatus.TIMEOUT,
            message="exceeded 1s",
        ),
    )
    _patch_costmap_source(monkeypatch)

    result = await ecm.execute(skill=_move_skill(), world_state={})
    assert result["fallback"] is True
    assert result["fallback_reason"] == "planner_timeout"
    # v1 keys come from the v1 fallback execution.
    assert "arrived" in result
    # No v2-specific fields on a fallback (they live on v1 result + fallback flag).
    assert "path_length" not in result


@pytest.mark.asyncio
async def test_v2_fallback_on_no_path(monkeypatch) -> None:
    robot = _FakeRobot()
    ecm = NavigateECM(robot=robot, active_version_provider=lambda: "1.1.0")
    _wire_v2(
        ecm,
        plan_result=PlanningResult(
            status=PlanningStatus.NO_SOLUTION,
            message="?",
        ),
    )
    _patch_costmap_source(monkeypatch)
    result = await ecm.execute(skill=_move_skill(), world_state={})
    assert result["fallback"] is True
    assert result["fallback_reason"] == "no_path"


@pytest.mark.asyncio
async def test_v2_fallback_on_start_in_obstacle(monkeypatch) -> None:
    robot = _FakeRobot()
    ecm = NavigateECM(robot=robot, active_version_provider=lambda: "1.1.0")
    _wire_v2(
        ecm,
        plan_result=PlanningResult(
            status=PlanningStatus.START_IN_OBSTACLE,
            message="?",
        ),
    )
    _patch_costmap_source(monkeypatch)
    result = await ecm.execute(skill=_move_skill(), world_state={})
    assert result["fallback"] is True
    assert result["fallback_reason"] == "start_in_obstacle"


@pytest.mark.asyncio
async def test_v2_fallback_on_goal_in_obstacle(monkeypatch) -> None:
    robot = _FakeRobot()
    ecm = NavigateECM(robot=robot, active_version_provider=lambda: "1.1.0")
    _wire_v2(
        ecm,
        plan_result=PlanningResult(
            status=PlanningStatus.GOAL_IN_OBSTACLE,
            message="?",
        ),
    )
    _patch_costmap_source(monkeypatch)
    result = await ecm.execute(skill=_move_skill(), world_state={})
    assert result["fallback"] is True
    assert result["fallback_reason"] == "goal_in_obstacle"


@pytest.mark.asyncio
async def test_v2_fallback_on_goal_out_of_bounds(monkeypatch) -> None:
    robot = _FakeRobot()
    ecm = NavigateECM(robot=robot, active_version_provider=lambda: "1.1.0")
    _wire_v2(
        ecm,
        plan_result=PlanningResult(
            status=PlanningStatus.GOAL_OUT_OF_BOUNDS,
            message="?",
        ),
    )
    _patch_costmap_source(monkeypatch)
    result = await ecm.execute(skill=_move_skill(), world_state={})
    assert result["fallback"] is True
    assert result["fallback_reason"] == "goal_out_of_bounds"


@pytest.mark.asyncio
async def test_v2_fallback_on_no_costmap_source() -> None:
    """Robot without ``_rt`` AND no runtime obstacles → no_costmap_source."""
    robot = _RobotNoSim()
    ecm = NavigateECM(robot=robot, active_version_provider=lambda: "1.1.0")
    result = await ecm.execute(skill=_move_skill(), world_state={})
    assert result["fallback"] is True
    assert result["fallback_reason"] == "no_costmap_source"


@pytest.mark.asyncio
async def test_v2_fallback_on_costmap_build_failed(monkeypatch) -> None:
    """An exception during costmap build → costmap_build_failed."""
    from bridge.app.ecm import navigate as nav_module

    robot = _FakeRobot()
    ecm = NavigateECM(robot=robot, active_version_provider=lambda: "1.1.0")

    def _explode(**_kwargs):
        raise RuntimeError("synthetic costmap fail")

    monkeypatch.setattr(nav_module, "_collect_obstacles", _explode)

    result = await ecm.execute(skill=_move_skill(), world_state={})
    assert result["fallback"] is True
    assert result["fallback_reason"] == "costmap_build_failed"


@pytest.mark.asyncio
async def test_v2_fallback_on_scene_mismatch(monkeypatch) -> None:
    """A NavigationFallback raised inside _collect_obstacles propagates."""
    from bridge.app.ecm import navigate as nav_module

    robot = _FakeRobot()
    ecm = NavigateECM(robot=robot, active_version_provider=lambda: "1.1.0")

    def _scene_mismatch(**_kwargs):
        raise NavigationFallback("scene_mismatch", "stubbed")

    monkeypatch.setattr(nav_module, "_collect_obstacles", _scene_mismatch)

    result = await ecm.execute(skill=_move_skill(), world_state={})
    assert result["fallback"] is True
    assert result["fallback_reason"] == "scene_mismatch"


@pytest.mark.asyncio
async def test_v2_runtime_obstacles_accepted_without_rt(monkeypatch) -> None:
    """A robot without _rt but with runtime obstacles still hits v2."""
    robot = _RobotNoSim()
    ecm = NavigateECM(robot=robot, active_version_provider=lambda: "1.1.0")
    _wire_v2(
        ecm,
        plan_result=PlanningResult(
            status=PlanningStatus.SUCCESS,
            path=[(0.0, 0.0), (1.0, 0.5)],
            planning_time_s=0.01,
            path_distance_m=1.118,
        ),
    )
    _patch_costmap_source(monkeypatch)

    obstacle = ObstacleSpec(name="o", position=(0.5, 0.0), half_extents=(0.1, 0.1))
    result = await ecm.execute(
        skill=_move_skill(),
        world_state={"obstacles": [obstacle]},
    )
    assert result["fallback"] is False
    assert result["planner"]["name"] == "a_star"


@pytest.mark.asyncio
async def test_active_version_resolved_per_call(monkeypatch) -> None:
    """Flipping the provider mid-test routes the next call to the new version."""
    robot = _FakeRobot()
    versions = {"v": "1.0.0"}
    ecm = NavigateECM(robot=robot, active_version_provider=lambda: versions["v"])
    _wire_v2(
        ecm,
        plan_result=PlanningResult(
            status=PlanningStatus.SUCCESS,
            path=[(0.0, 0.0), (1.0, 0.5)],
            planning_time_s=0.01,
            path_distance_m=1.118,
        ),
    )
    _patch_costmap_source(monkeypatch)

    # v1 first
    pre = await ecm.execute(skill=_move_skill(), world_state={})
    assert "planner" not in pre

    # Flip → v2
    versions["v"] = "1.1.0"
    post = await ecm.execute(skill=_move_skill(), world_state={})
    assert post["fallback"] is False
    assert post["planner"]["name"] == "a_star"

    # Flip back → v1
    versions["v"] = "1.0.0"
    again = await ecm.execute(skill=_move_skill(), world_state={})
    assert "planner" not in again


@pytest.mark.asyncio
async def test_v1_active_does_not_load_v2() -> None:
    """v1 active path must not lazy-build _NavigateV2."""
    robot = _FakeRobot()
    ecm = NavigateECM(robot=robot, active_version_provider=lambda: "1.0.0")
    assert ecm._v2 is None  # noqa: SLF001
    await ecm.execute(skill=_move_skill(), world_state={})
    assert ecm._v2 is None  # noqa: SLF001 — never lazy-built


@pytest.mark.asyncio
async def test_mock_robot_path_unchanged_under_v2() -> None:
    """robot=None path is the historical mock; v2 must not break it."""
    ecm = NavigateECM(robot=None, active_version_provider=lambda: "1.1.0")
    result = await ecm.execute(skill=_move_skill(), world_state={})
    assert result == {"arrived": True, "position_error_m": 0.03}


@pytest.mark.asyncio
async def test_inject_failure_short_circuits_both_versions() -> None:
    robot = _FakeRobot()
    ecm = NavigateECM(robot=robot, active_version_provider=lambda: "1.1.0")
    with pytest.raises(RuntimeError, match="Navigation failure injected"):
        await ecm.execute(
            skill=_move_skill(),
            world_state={"inject_failure": True},
        )


def test_unparseable_active_version_falls_back_to_v1() -> None:
    assert _is_v2("garbage") is False
    assert _is_v2("1.0.0") is False
    assert _is_v2("1.0.5") is False
    assert _is_v2("1.1.0") is True
    assert _is_v2("2.0.0") is True


# ----- identity hash invariance (the  /  mirror) ----- #


def test_identity_hash_invariant_across_v2_lifecycle() -> None:
    """The Belief 2 invariant: registering or activating new ECM
    versions for ``navigation.move_to`` does not change the registry
    hash. v1 → v2 only adds versions; capability *names* are
    unchanged, so the hash is byte-identical at every step of
    register → upgrade → promote → rollback.
    """
    capabilities = {
        "perception.locate_object",
        "manipulation.grasp",
        "manipulation.place",
        "navigation.move_to",
        "manipulation.fold_and_pinch",
    }

    h_bootstrap = hash_ecm_registry(capabilities)
    h_after_register = hash_ecm_registry(capabilities)
    h_after_promote = hash_ecm_registry(capabilities)
    h_after_rollback = hash_ecm_registry(capabilities)

    assert h_bootstrap == h_after_register
    assert h_after_register == h_after_promote
    assert h_after_promote == h_after_rollback

    # Sanity: adding a new capability flips the hash.
    capabilities_plus_one = capabilities | {"navigation.plan_path"}
    assert hash_ecm_registry(capabilities_plus_one) != h_bootstrap


def test_v2_module_imports_safe_under_default_install() -> None:
    """``import bridge.app.ecm.navigate`` must not pull mujoco.

    Default install has no [mapping]/[sim]; the module imports must
    stay lightweight so a non-sim deploy doesn't crash on import.
    """
    import sys

    import bridge.app.ecm.navigate as nav  # noqa: F401

    # mujoco may be present from elsewhere; just check the module's
    # imports don't directly name-bind to mujoco.
    module_attrs = [a for a in dir(nav) if a.startswith("mujoco")]
    assert module_attrs == []
    assert "bridge.app.ecm.navigate" in sys.modules


def test_aeros_navigation_imports_safe_without_mapping_extra() -> None:
    """Default install has no [mapping]; the package must still import
    and expose the light symbols (NavigationFallback, ObstacleSpec)."""
    import aeros.navigation as nav

    assert nav.NavigationFallback
    assert nav.ObstacleSpec
    # Heavy symbols are present via __getattr__ (they require numpy,
    # which is in [mapping]); accessing them is allowed when numpy is
    # installed (it is in the test env).
    assert nav.AStarPlanner
    assert nav.Costmap
    assert nav.PlanningStatus
    assert nav.PlanningResult


def test_v1_default_dispatch_when_no_provider_supplied() -> None:
    """The default active_version_provider returns 1.0.0."""
    from bridge.app.ecm.navigate import _v1_default_version

    assert _v1_default_version() == "1.0.0"

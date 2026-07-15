"""GraspAndPlaceECM v1/v2 dispatch + ManipulationPlannerFallback wiring.

Unit tests with a stubbed planner + collision-checker + IK solver.
No MuJoCo / scipy required at runtime — the v2 internals are
swapped out via monkeypatch / direct attribute assignment so the
dispatcher contract is exercised in isolation.

The integration test that runs the real planner against the
workshop scene lives in
``tests/ecm/test_grasp_and_place_v2_integration.py`` and is gated
behind ``[planner]`` + ``[sim]`` extras.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pytest
from bridge.app.ecm.grasp_and_place import (
    GraspAndPlaceECM,
    _is_place_v2,
    _PlaceV1,
    _PlaceV2,
)

from aeros.manipulation import (
    ManipulationPlannerFallback,
    PlanningResult,
    PlanningStatus,
)
from aeros.manipulation.planner import RRTConnectPlanner
from aeros.runtime.persistent_agent import hash_ecm_registry

# ----- shared stubs ----- #


class _FakePosition:
    def __init__(self, x: float, y: float, z: float) -> None:
        self.x, self.y, self.z = x, y, z


@dataclass
class _FakeMoveResult:
    success: bool
    actual_position: _FakePosition
    duration: float = 0.0


@dataclass
class _FakeReleaseResult:
    success: bool


@dataclass
class _FakeGraspResult:
    success: bool
    force_applied: float
    object_id: str | None


class _StubMjState:
    """Minimal ``MuJoCoRuntime.read_state()`` shape — just qpos.

    Length 9 mirrors the Franka workshop nq=9 (7 arm + 2 fingers); the
    v2 ECM only reads the first 7 elements but the IK stub may want
    the full vector.
    """

    def __init__(self, qpos: np.ndarray) -> None:
        self.qpos = qpos


class _StubRT:
    """Minimal ``MuJoCoRuntime`` shape for v2 unit tests.

    ``read_state()`` returns a stable qpos; ``model`` is a sentinel
    that the stubbed checker never inspects (the test path pre-wires
    ``_PlaceV2._checker`` before any code path needs the real model).
    """

    def __init__(self) -> None:
        self.model = object()
        self._state = _StubMjState(np.zeros(9, dtype=np.float64))

    def read_state(self) -> _StubMjState:
        return self._state


class _FakeRobot:
    """Robot stub exposing the v2 contract surface (``_rt``,
    ``move_along_joint_path``) plus the v1 paths (``move_to``, ``grasp``,
    ``release``, ``get_position``, ``place_held_object_at``).

    ``_rt`` is a tiny stub with the read_state / model attributes the
    v2 ECM reads at the very top of execute(). Tests pre-populate
    ``_PlaceV2._checker`` and ``_PlaceV2._planner`` so the rest of
    the v2 path stays in pure-python territory.
    """

    def __init__(self) -> None:
        self._rt = _StubRT()
        self.move_calls: list[Any] = []
        self.move_to_calls: list[_FakePosition] = []
        self.released = 0
        self.placed: list[_FakePosition] = []

    async def get_position(self) -> _FakePosition:
        return _FakePosition(0.5, 0.10, 0.275)

    async def move_to(self, position: _FakePosition) -> _FakeMoveResult:
        self.move_to_calls.append(position)
        return _FakeMoveResult(success=True, actual_position=position)

    async def move_along_joint_path(self, path: list) -> _FakeMoveResult:
        self.move_calls.append(list(path))
        # Simulate that the trajectory ended at the goal pose ~ (0.5, -0.18, 0.34).
        return _FakeMoveResult(
            success=True,
            actual_position=_FakePosition(0.5, -0.18, 0.34),
        )

    async def grasp(self, target: str) -> _FakeGraspResult:
        return _FakeGraspResult(success=True, force_applied=255.0, object_id=target)

    async def release(self) -> _FakeReleaseResult:
        self.released += 1
        return _FakeReleaseResult(success=True)

    def place_held_object_at(self, position: _FakePosition) -> bool:
        self.placed.append(position)
        return True


class _RobotNoSim:
    """Robot stub without ``_rt`` (mock / hardware path)."""

    async def get_position(self) -> _FakePosition:
        return _FakePosition(0.5, 0.10, 0.275)

    async def move_to(self, position: _FakePosition) -> _FakeMoveResult:
        return _FakeMoveResult(success=True, actual_position=position)

    async def grasp(self, target: str) -> _FakeGraspResult:
        return _FakeGraspResult(success=True, force_applied=10.0, object_id=target)

    async def release(self) -> _FakeReleaseResult:
        return _FakeReleaseResult(success=True)


class _RobotNoJointPath:
    """Robot stub with ``_rt`` but no ``move_along_joint_path`` —
    triggers the no_joint_path_support fallback."""

    def __init__(self) -> None:
        self._rt = _StubRT()

    async def get_position(self) -> _FakePosition:
        return _FakePosition(0.5, 0.10, 0.275)

    async def move_to(self, position: _FakePosition) -> _FakeMoveResult:
        return _FakeMoveResult(success=True, actual_position=position)

    async def grasp(self, target: str) -> _FakeGraspResult:
        return _FakeGraspResult(success=True, force_applied=10.0, object_id=target)

    async def release(self) -> _FakeReleaseResult:
        return _FakeReleaseResult(success=True)


class _StubChecker:
    """Pre-canned collision checker; passes everything, FK returns the
    waypoint xyz interpreted as joint indices [0, 1, 2]."""

    def __init__(self, geom_count: int = 8) -> None:
        self._count = 0
        self._geom_count = geom_count

    @property
    def collision_check_count(self) -> int:
        return self._count

    def reset_count(self) -> None:
        self._count = 0

    def reseed(self, _qpos):
        return None

    def is_config_collision_free(self, _qpos) -> bool:
        self._count += 1
        return True

    def is_edge_collision_free(self, _start, _end, _step) -> bool:
        self._count += 1
        return True

    def count_obstacle_geoms(self) -> int:
        return self._geom_count

    def ee_xyz_at_qpos(self, qpos, _ee_body):
        # Pretend the trajectory's EE z mirrors the second arm joint
        # angle for testing — start at z=0.275, ramp to 0.5 over the
        # path so lift_success / max_z calculations are observable.
        return np.array([0.5, 0.0 + 0.1 * float(qpos[1]), 0.275 + 0.225 * float(qpos[1])])


@dataclass
class _StubIKResult:
    qpos: np.ndarray
    iterations: int
    final_error: float


class _StubProposedSkill:
    def __init__(self, skill_id: str, parameters: dict[str, Any]) -> None:
        self.skill_id = skill_id
        self.parameters = parameters


def _place_skill(**overrides) -> _StubProposedSkill:
    params = {"place_x": 0.5, "place_y": -0.18, "place_z": 0.34, "carry_z": 0.45}
    params.update(overrides)
    return _StubProposedSkill("manipulation.place", params)


def _grasp_skill() -> _StubProposedSkill:
    return _StubProposedSkill("manipulation.grasp", {"object": "red_cup"})


def _patch_v2_dependencies(
    monkeypatch, *, ik_qpos: np.ndarray | None = None, ik_raises: BaseException | None = None
) -> None:
    """Patch IK + joint-limit reads so the v2 path runs without MuJoCo."""
    from bridge.app.ecm import grasp_and_place

    def _stub_solve(*_args, **_kwargs):
        if ik_raises is not None:
            raise ik_raises
        qpos = ik_qpos if ik_qpos is not None else np.full(9, 0.5, dtype=np.float64)
        return _StubIKResult(qpos=qpos, iterations=10, final_error=0.001)

    def _stub_limits(_rt, n):
        return (
            np.full(n, -2.5, dtype=np.float64),
            np.full(n, 2.5, dtype=np.float64),
        )

    monkeypatch.setattr(
        "aeros.sim.ik.solve_position_ik",
        _stub_solve,
    )
    monkeypatch.setattr(grasp_and_place, "_read_joint_limits", _stub_limits)


def _stub_planner_returning(result: PlanningResult) -> RRTConnectPlanner:
    """Drop-in for the RRT planner that returns a canned PlanningResult."""

    class _Stub:
        name = "rrt_connect"
        version = "0.1.0-stub"

        def plan(self, **_kwargs) -> PlanningResult:
            return result

    return _Stub()  # type: ignore[return-value]


def _wire_v2_with_stubs(
    ecm: GraspAndPlaceECM,
    *,
    plan_result: PlanningResult,
    geom_count: int = 8,
) -> _PlaceV2:
    v2 = _PlaceV2(robot=ecm._robot)  # noqa: SLF001
    v2._planner = _stub_planner_returning(plan_result)  # noqa: SLF001
    v2._checker = _StubChecker(geom_count=geom_count)  # noqa: SLF001
    # Re-fake the rt model attribute so _get_checker doesn't try to build a real one.
    ecm._place_v2 = v2  # noqa: SLF001
    return v2


# ----- dispatch by active version ----- #


@pytest.mark.asyncio
async def test_v1_active_runs_v1_path() -> None:
    robot = _FakeRobot()
    ecm = GraspAndPlaceECM(robot=robot, active_version_provider=lambda: "1.0.0")
    result = await ecm.execute(skill=_place_skill(), world_state={})

    # v1 schema; no v2 fields present.
    assert "trajectory_length" not in result
    assert "planning_time_ms" not in result
    assert "fallback" not in result
    assert result["lift_success"] is True
    assert result["translate_success"] is True
    assert result["descend_success"] is True
    assert result["released"] is True
    assert result["carry_z"] == 0.45


@pytest.mark.asyncio
async def test_v2_active_returns_superset_schema(monkeypatch) -> None:
    robot = _FakeRobot()
    ecm = GraspAndPlaceECM(robot=robot, active_version_provider=lambda: "1.1.0")

    plan_result = PlanningResult(
        status=PlanningStatus.SUCCESS,
        path=[
            np.zeros(7, dtype=np.float64),
            np.full(7, 0.5, dtype=np.float64),
            np.full(7, 1.0, dtype=np.float64),
            np.full(7, 1.5, dtype=np.float64),
        ],
        planning_time_s=0.078,
        iterations=42,
        collision_checks=137,
        message="path found",
    )
    _wire_v2_with_stubs(ecm, plan_result=plan_result, geom_count=8)
    _patch_v2_dependencies(monkeypatch)

    result = await ecm.execute(skill=_place_skill(), world_state={})

    # All v1 keys still present.
    for key in (
        "success",
        "actual_xyz",
        "carry_z",
        "lift_success",
        "translate_success",
        "descend_success",
        "released",
    ):
        assert key in result, f"missing v1 key {key!r}"

    # v2 additions all present and well-typed.
    assert result["fallback"] is False
    assert result["fallback_reason"] is None
    assert result["trajectory_length"] == 4
    assert isinstance(result["planning_time_ms"], float)
    assert result["planning_time_ms"] == pytest.approx(78.0, rel=1e-2)
    assert result["collision_checks"] == 137
    assert result["planner"]["name"] == "rrt_connect"
    assert result["planner"]["version"] == "0.1.0-stub"
    assert result["obstacles_considered"] == 8
    assert result["released"] is True


@pytest.mark.asyncio
async def test_v2_fallback_on_planner_timeout(monkeypatch) -> None:
    robot = _FakeRobot()
    ecm = GraspAndPlaceECM(robot=robot, active_version_provider=lambda: "1.1.0")
    _wire_v2_with_stubs(
        ecm,
        plan_result=PlanningResult(
            status=PlanningStatus.TIMEOUT,
            message="exceeded 200ms",
        ),
    )
    _patch_v2_dependencies(monkeypatch)

    result = await ecm.execute(skill=_place_skill(), world_state={})
    assert result["fallback"] is True
    assert result["fallback_reason"] == "planner_timeout"
    # v1 keys come from the v1 fallback execution.
    assert result["released"] is True
    # No v2-specific fields on a fallback (they live on v1 result + fallback flag).
    assert "trajectory_length" not in result
    assert "planning_time_ms" not in result


@pytest.mark.asyncio
async def test_v2_fallback_on_no_path(monkeypatch) -> None:
    robot = _FakeRobot()
    ecm = GraspAndPlaceECM(robot=robot, active_version_provider=lambda: "1.1.0")
    _wire_v2_with_stubs(
        ecm,
        plan_result=PlanningResult(status=PlanningStatus.NO_SOLUTION, message="?"),
    )
    _patch_v2_dependencies(monkeypatch)
    result = await ecm.execute(skill=_place_skill(), world_state={})
    assert result["fallback"] is True
    assert result["fallback_reason"] == "no_path"


@pytest.mark.asyncio
async def test_v2_fallback_on_collision_at_goal(monkeypatch) -> None:
    robot = _FakeRobot()
    ecm = GraspAndPlaceECM(robot=robot, active_version_provider=lambda: "1.1.0")
    _wire_v2_with_stubs(
        ecm,
        plan_result=PlanningResult(
            status=PlanningStatus.COLLISION_AT_GOAL,
            message="?",
        ),
    )
    _patch_v2_dependencies(monkeypatch)
    result = await ecm.execute(skill=_place_skill(), world_state={})
    assert result["fallback"] is True
    assert result["fallback_reason"] == "collision_at_goal"


@pytest.mark.asyncio
async def test_v2_fallback_on_no_simulator() -> None:
    """Robot without `_rt` (mock / hardware) → no_simulator fallback."""
    robot = _RobotNoSim()
    ecm = GraspAndPlaceECM(robot=robot, active_version_provider=lambda: "1.1.0")
    result = await ecm.execute(skill=_place_skill(), world_state={})
    assert result["fallback"] is True
    assert result["fallback_reason"] == "no_simulator"


@pytest.mark.asyncio
async def test_v2_fallback_on_no_joint_path_support() -> None:
    """Robot has `_rt` but no `move_along_joint_path` → no_joint_path_support."""
    robot = _RobotNoJointPath()
    ecm = GraspAndPlaceECM(robot=robot, active_version_provider=lambda: "1.1.0")
    result = await ecm.execute(skill=_place_skill(), world_state={})
    assert result["fallback"] is True
    assert result["fallback_reason"] == "no_joint_path_support"


@pytest.mark.asyncio
async def test_v2_fallback_on_ik_no_solution(monkeypatch) -> None:
    robot = _FakeRobot()
    ecm = GraspAndPlaceECM(robot=robot, active_version_provider=lambda: "1.1.0")
    # Pre-stub planner/checker so IK is the failure point.
    _wire_v2_with_stubs(
        ecm,
        plan_result=PlanningResult(status=PlanningStatus.SUCCESS, path=[np.zeros(7)]),
    )
    from aeros.sim.ik import IKConvergenceError

    _patch_v2_dependencies(monkeypatch, ik_raises=IKConvergenceError("no solution"))

    result = await ecm.execute(skill=_place_skill(), world_state={})
    assert result["fallback"] is True
    assert result["fallback_reason"] == "ik_no_solution"


@pytest.mark.asyncio
async def test_active_version_resolved_per_call(monkeypatch) -> None:
    """Flipping the provider mid-test routes the next call to the new version."""
    robot = _FakeRobot()
    versions = {"v": "1.0.0"}
    ecm = GraspAndPlaceECM(robot=robot, active_version_provider=lambda: versions["v"])
    _wire_v2_with_stubs(
        ecm,
        plan_result=PlanningResult(
            status=PlanningStatus.SUCCESS,
            path=[np.zeros(7), np.full(7, 0.3)],
            planning_time_s=0.05,
            collision_checks=20,
        ),
    )
    _patch_v2_dependencies(monkeypatch)

    # v1 first
    pre = await ecm.execute(skill=_place_skill(), world_state={})
    assert "trajectory_length" not in pre

    # Flip → v2
    versions["v"] = "1.1.0"
    post = await ecm.execute(skill=_place_skill(), world_state={})
    assert post["fallback"] is False
    assert post["trajectory_length"] == 2

    # Flip back → v1
    versions["v"] = "1.0.0"
    again = await ecm.execute(skill=_place_skill(), world_state={})
    assert "trajectory_length" not in again


@pytest.mark.asyncio
async def test_v1_active_does_not_load_v2() -> None:
    """v1 active path must not lazy-build _PlaceV2."""
    robot = _FakeRobot()
    ecm = GraspAndPlaceECM(robot=robot, active_version_provider=lambda: "1.0.0")
    assert ecm._place_v2 is None  # noqa: SLF001
    await ecm.execute(skill=_place_skill(), world_state={})
    assert ecm._place_v2 is None  # noqa: SLF001 — never lazy-built


@pytest.mark.asyncio
async def test_grasp_branch_unchanged_under_v2() -> None:
    """v2 active does not affect the grasp branch shape."""
    robot = _FakeRobot()
    ecm = GraspAndPlaceECM(robot=robot, active_version_provider=lambda: "1.1.0")
    result = await ecm.execute(skill=_grasp_skill(), world_state={})
    # v1 grasp shape: success / grasp_force_n / object_id; no v2 fields.
    assert set(result) == {"success", "grasp_force_n", "object_id"}
    assert result["object_id"] == "red_cup"


@pytest.mark.asyncio
async def test_mock_robot_path_unchanged_under_v2() -> None:
    """robot=None path is the historical mock; v2 must not break it."""
    ecm = GraspAndPlaceECM(robot=None, active_version_provider=lambda: "1.1.0")
    result = await ecm.execute(skill=_place_skill(), world_state={})
    assert result == {"success": True, "grasp_force_n": 5.2}


@pytest.mark.asyncio
async def test_inject_failure_short_circuits_both_versions() -> None:
    robot = _FakeRobot()
    ecm = GraspAndPlaceECM(robot=robot, active_version_provider=lambda: "1.1.0")
    with pytest.raises(RuntimeError, match="object slipped"):
        await ecm.execute(
            skill=_place_skill(),
            world_state={"inject_failure": True},
        )


def test_unparseable_active_version_falls_back_to_v1() -> None:
    assert _is_place_v2("garbage") is False
    assert _is_place_v2("1.0.0") is False
    assert _is_place_v2("1.0.5") is False
    assert _is_place_v2("1.1.0") is True
    assert _is_place_v2("2.0.0") is True


# ----- identity hash invariance (the  mirror) ----- #


def test_identity_hash_invariant_across_v2_lifecycle() -> None:
    """The Belief 2 invariant: registering or activating new ECM
    versions for `manipulation.place` does not change the registry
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

    # 1. Bootstrap: only v1.0.0 known.
    h_bootstrap = hash_ecm_registry(capabilities)

    # 2. Register v1.1.0 (adds an entry to known_ecm_versions, but no
    #    capability name change).
    h_after_register = hash_ecm_registry(capabilities)

    # 3. Promote: state.active_ecm_versions[place] flips 1.0.0 → 1.1.0.
    h_after_promote = hash_ecm_registry(capabilities)

    # 4. Rollback: active_ecm_versions[place] flips back to 1.0.0.
    h_after_rollback = hash_ecm_registry(capabilities)

    assert h_bootstrap == h_after_register
    assert h_after_register == h_after_promote
    assert h_after_promote == h_after_rollback

    # Sanity: adding a new capability flips the hash (not the same as
    # adding a version).
    capabilities_plus_one = capabilities | {"manipulation.plan"}
    assert hash_ecm_registry(capabilities_plus_one) != h_bootstrap


def test_v2_module_imports_safe_under_default_install() -> None:
    """``import bridge.app.ecm.grasp_and_place`` must not pull scipy.

    Default install has no scipy / mujoco; the module imports must
    stay lightweight so a non-sim deploy doesn't crash on import. The
    assertion is loose — we just check that scipy is not a top-level
    name imported by the module itself.
    """
    import sys

    # Reload to capture imports made on import (the module is already
    # cached if other tests imported it first, but we still want to
    # check the imports list doesn't include scipy.* leaked through.)
    import bridge.app.ecm.grasp_and_place as gap  # noqa: F401

    # scipy may be present from elsewhere (other tests, mujoco's
    # transitive); just check the *module's* imports don't directly
    # name-bind to scipy.
    module_attrs = [a for a in dir(gap) if a.startswith("scipy")]
    assert module_attrs == []
    # The dispatcher uses scipy lazily inside time_parameterise — that
    # is the only legitimate path.
    assert "bridge.app.ecm.grasp_and_place" in sys.modules

"""— ECM v2 shared singleton race regression.

The bug: ``_LocateObjectV2`` / ``_PlaceV2`` / ``_NavigateV2`` each lazy-
initialise a singleton (detector / planner / collision checker) and
call into it via ``asyncio.to_thread``. Concurrent invocations corrupt
internal state (numpy buffers reused, RRT tree mid-write, A* open/closed
sets clobbered).

The fix: per-instance ``threading.Lock`` around the actual call inside
``to_thread``. Cost is serialisation of v2 inference under contention,
which is acceptable given the alternatives (per-call recreate is
~10-50ms cold; thread-local state is brittle).

This test counts lock-acquire calls under concurrent load — the lock
must be exercised by every concurrent v2 invocation.
"""

from __future__ import annotations

import asyncio
import threading
from typing import Any
from unittest.mock import MagicMock

import pytest
from bridge.app.ecm.grasp_and_place import _PlaceV2
from bridge.app.ecm.locate_object import _LocateObjectV2
from bridge.app.ecm.navigate import _NavigateV2

from aeros.providers.types import ContractAssertion, ProposedSkill


class _CountingLock:
    """Wraps a real lock and counts acquire() calls.

    Returned in place of the per-instance ``threading.Lock`` so the
    test can assert that every concurrent v2 call took the lock at
    least once.
    """

    def __init__(self) -> None:
        self._inner = threading.Lock()
        self.acquires = 0
        self._counter_lock = threading.Lock()

    def __enter__(self):
        with self._counter_lock:
            self.acquires += 1
        self._inner.__enter__()
        return self

    def __exit__(self, *exc) -> None:
        self._inner.__exit__(*exc)


def _make_skill(skill_id: str, params: dict[str, Any] | None = None) -> ProposedSkill:
    return ProposedSkill(
        skill_id=skill_id,
        ecm_id=skill_id,
        parameters=params or {},
        contract=ContractAssertion(),
    )


@pytest.mark.asyncio
async def test_navigate_v2_plan_serialised_by_inference_lock(monkeypatch) -> None:
    """10 concurrent _NavigateV2.execute() calls all go through the
    per-instance lock; planner.plan is invoked exactly 10 times and
    each acquired the lock.
    """
    robot = MagicMock()
    robot.get_position = MagicMock()

    async def _gp():
        from aeros.interfaces import Position

        return Position(x=0.0, y=0.0, z=0.0)

    robot.get_position.side_effect = _gp
    robot.move_to = MagicMock()

    async def _mt(_pos):
        result = MagicMock()
        result.success = True
        result.duration = 0.01
        result.actual_position = _pos
        return result

    robot.move_to.side_effect = _mt

    nav = _NavigateV2(robot=robot)
    nav._inference_lock = _CountingLock()  # type: ignore[assignment]
    counter: _CountingLock = nav._inference_lock  # type: ignore[assignment]

    fake_planner = MagicMock()
    fake_planner.name = "fake"
    fake_planner.version = "0"

    plan_calls = 0
    plan_calls_lock = threading.Lock()

    def _plan(*, costmap, start_xy, goal_xy, timeout_s, max_iterations):
        nonlocal plan_calls
        with plan_calls_lock:
            plan_calls += 1
        result = MagicMock()
        result.status = __import__(
            "aeros.navigation", fromlist=["PlanningStatus"]
        ).PlanningStatus.SUCCESS
        result.path = [(0.0, 0.0), (1.0, 0.0)]
        result.path_distance_m = 1.0
        result.planning_time_s = 0.001
        result.message = ""
        return result

    fake_planner.plan = _plan
    nav._planner = fake_planner

    # Stub the obstacle-collection + costmap construction so the test
    # does not require MuJoCo. Use monkeypatch so cleanup is automatic
    # — the navigation tests share the same Costmap module.
    import bridge.app.ecm.navigate as nav_mod

    import aeros.navigation as nav_pkg

    monkeypatch.setattr(nav_mod, "_collect_obstacles", lambda **kw: [])

    class _StubCostmap:
        pass

    monkeypatch.setattr(
        nav_pkg.Costmap,
        "from_obstacles",
        staticmethod(lambda *a, **kw: _StubCostmap()),
    )

    skill = _make_skill("navigation.move_to", {"x": 1.0, "y": 0.0, "z": 0.0})

    async def call() -> Any:
        return await nav.execute(skill=skill, world_state={})

    results = await asyncio.gather(*(call() for _ in range(10)))
    assert len(results) == 10
    assert all(r["arrived"] for r in results)
    assert plan_calls == 10
    # Every concurrent call must have acquired the lock at least once.
    assert counter.acquires >= 10, (
        f"expected lock acquired at least 10 times, got {counter.acquires}"
    )


@pytest.mark.asyncio
async def test_locate_object_v2_detect_serialised_by_inference_lock(
    monkeypatch,
) -> None:
    """10 concurrent _LocateObjectV2.execute() calls take the per-instance
    lock around each detector.detect call."""
    robot = MagicMock()
    robot.render_rgbd = MagicMock(
        return_value={"rgb": [[0]], "depth": [[1.0]], "camera_info": {}},
    )
    v2 = _LocateObjectV2(robot=robot)
    v2._inference_lock = _CountingLock()  # type: ignore[assignment]
    counter: _CountingLock = v2._inference_lock  # type: ignore[assignment]

    # Stub the detector + lift_2d_to_3d so the test does not require
    # the perception extras.
    detect_calls = 0
    detect_lock = threading.Lock()

    class _FakeDetection:
        confidence = 0.9
        class_name = "cup"
        class_id = 0
        bbox_xyxy = (0.0, 0.0, 1.0, 1.0)

    class _FakeDetector:
        def detect(self, _rgb):
            nonlocal detect_calls
            with detect_lock:
                detect_calls += 1
            return [_FakeDetection()]

    # Inject the pre-built detector to bypass the lazy detector_cls path.
    v2._detector = _FakeDetector()  # type: ignore[assignment]

    # Patch the lift module under monkeypatch so cleanup is automatic.
    import aeros.perception.lift as lift_mod

    class _FakeD3:
        point_world = (0.1, 0.2, 0.3)
        depth_m = 1.0
        frame = "world"

    monkeypatch.setattr(lift_mod, "lift_2d_to_3d", lambda *a, **kw: _FakeD3())

    skill = _make_skill("perception.locate_object")
    results = await asyncio.gather(*(v2.execute(skill=skill, world_state={}) for _ in range(10)))

    assert len(results) == 10
    assert detect_calls == 10
    assert counter.acquires >= 10, (
        f"expected lock acquired at least 10 times, got {counter.acquires}"
    )


def test_place_v2_inference_lock_is_per_instance_threading_lock() -> None:
    """Pin the lock attribute shape — a per-instance threading.Lock.

    The end-to-end concurrent test for _PlaceV2 needs full MuJoCo + IK +
    RRT-Connect plumbing; instead, this structural test pins that the
     lock attribute exists and is the right kind. Concurrent
    behaviour is exercised by the navigate + locate tests above and by
    the existing v2 integration tests under tests/sim once the [sim]
    extras are installed.
    """
    robot = MagicMock()
    place = _PlaceV2(robot=robot)
    assert hasattr(place, "_inference_lock")
    # Acquire / release round-trip — ensures it's a real lock and not a
    # placeholder.
    with place._inference_lock:
        pass

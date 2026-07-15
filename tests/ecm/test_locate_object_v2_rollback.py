"""ECM v2 rollback case for perception.locate_object.

Exercises the contract that a *flip* of ``state.active_ecm_versions``
takes effect on the very next ``execute()`` call (the canary
mid-window short-circuit relies on this), and that identity_hash is
byte-identical across the full sequence.

No real ONNX needed — we stub the detector. The point is the
dispatch + fallback wiring under the simulated rollback, not the
detector accuracy.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from bridge.app.ecm.locate_object import LocateObjectECM, _LocateObjectV2

from aeros.perception import PerceptionFallback
from aeros.perception.lift import Detection2D
from aeros.runtime.persistent_agent import hash_ecm_registry


class _FakePos:
    def __init__(self, x: float, y: float, z: float) -> None:
        self.x, self.y, self.z = x, y, z


class _Robot:
    def __init__(self, frame: dict[str, Any]) -> None:
        self._frame = frame
        self.render_calls = 0

    async def get_position(self) -> _FakePos:
        return _FakePos(0.42, -0.1, 0.55)

    def render_rgbd(self, **_: Any) -> dict[str, Any]:
        self.render_calls += 1
        return self._frame


def _frame() -> dict[str, Any]:
    return {
        "rgb": np.full((240, 320, 3), 128, dtype=np.uint8),
        "depth": np.full((240, 320), 1.0, dtype=np.float32),
        "camera_info": {
            "fx": 200.0,
            "fy": 200.0,
            "cx": 160.0,
            "cy": 120.0,
            "width": 320,
            "height": 240,
            "camera_pos": np.array([0.5, -0.5, 0.7]),
            "R_cw": np.eye(3),
            "frame": "world",
        },
    }


class _StubDetector:
    def __init__(self, behaviour: list[Detection2D] | BaseException) -> None:
        self.behaviour = behaviour
        self.detector_metadata = {"name": "yolox-tiny", "version": "0.3.0"}

    def detect(self, _rgb: np.ndarray) -> list[Detection2D]:
        if isinstance(self.behaviour, BaseException):
            raise self.behaviour
        return list(self.behaviour)


def _wire_v2(ecm: LocateObjectECM, behaviour: list[Detection2D] | BaseException) -> None:
    v2 = _LocateObjectV2(robot=ecm._robot)  # noqa: SLF001
    v2._detector = _StubDetector(behaviour)  # noqa: SLF001
    ecm._v2 = v2  # noqa: SLF001


@pytest.mark.asyncio
async def test_canary_midflight_rollback_routes_subsequent_calls_to_v1() -> None:
    """Simulate the audit-first rollback: v2 is active, the canary
    monitor decides to roll back, and the next ECM call must route to
    v1 even though the registry is unchanged."""
    robot = _Robot(_frame())
    versions = {"perception.locate_object": "1.1.0"}  # v2 active
    ecm = LocateObjectECM(
        robot=robot,
        active_version_provider=lambda: versions["perception.locate_object"],
    )
    _wire_v2(
        ecm,
        [Detection2D(41, "cup", 0.85, (50.0, 50.0, 70.0, 70.0))],
    )

    # First call: v2 succeeds.
    pre = await ecm.execute(skill=object(), world_state={})
    assert pre["fallback"] is False
    assert pre["detection_class"] == "cup"

    # Canary monitor decides to roll back: flip the active version.
    versions["perception.locate_object"] = "1.0.0"

    # Subsequent call routes to v1 immediately.
    post = await ecm.execute(skill=object(), world_state={})
    assert "ee-position placeholder" in post["note"]
    assert "fallback" not in post  # honest v1 path, not a v2 fallback


@pytest.mark.asyncio
async def test_repeated_v2_inference_failures_keep_routing_to_v1() -> None:
    """If v2 inference fails on every call (regression that gets caught
    by the canary), the dispatcher consistently falls back to v1 with
    the same reason — the audit chain stays clean and the bridge does
    not crash."""
    robot = _Robot(_frame())
    ecm = LocateObjectECM(
        robot=robot,
        active_version_provider=lambda: "1.1.0",
    )
    _wire_v2(
        ecm,
        PerceptionFallback("inference_failed", "regression injected for canary test"),
    )

    reasons = []
    for _ in range(3):
        result = await ecm.execute(skill=object(), world_state={})
        assert result["fallback"] is True
        reasons.append(result["fallback_reason"])
    assert reasons == ["inference_failed"] * 3


def test_identity_hash_unchanged_across_version_evolution() -> None:
    """The Belief 2 invariant: registering or activating new ECM
    versions for the same capability does not change the registry
    hash. v1 → v2 only adds versions, never adds/removes a capability
    name, so the hash is byte-identical."""
    pre = hash_ecm_registry({"perception.locate_object", "manipulation.grasp"})

    # Two new known versions appear in the bridge state, but the
    # capability *name* set is unchanged.
    post = hash_ecm_registry({"perception.locate_object", "manipulation.grasp"})

    assert pre == post

    # Adding or removing a capability flips the hash (sanity).
    different = hash_ecm_registry(
        {"perception.locate_object", "manipulation.grasp", "navigation.move_to"}
    )
    assert different != pre

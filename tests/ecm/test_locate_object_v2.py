"""LocateObjectECM v1/v2 dispatch + PerceptionFallback wiring.

Unit tests with a fully mocked detector and a fake robot that exposes
``render_rgbd``. No ONNX / cv2 / MuJoCo required.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from bridge.app.ecm.locate_object import (
    LocateObjectECM,
    _LocateObjectV1,
    _LocateObjectV2,
)

from aeros.perception import PerceptionFallback
from aeros.perception.lift import Detection2D


class _FakePosition:
    def __init__(self, x: float, y: float, z: float) -> None:
        self.x, self.y, self.z = x, y, z


class _FakeRobot:
    """Robot stub that exposes both get_position (v1) and render_rgbd (v2).

    The v2 caller is what wraps render_rgbd so tests can plant a
    canned RGBD frame without running MuJoCo.
    """

    def __init__(self, frame: dict[str, Any] | None = None) -> None:
        self._frame = frame
        self._render_calls = 0

    async def get_position(self) -> _FakePosition:
        return _FakePosition(0.42, -0.1, 0.55)

    def render_rgbd(self, **_: Any) -> dict[str, Any]:
        self._render_calls += 1
        if isinstance(self._frame, BaseException):
            raise self._frame
        if self._frame is None:
            raise RuntimeError("no frame planted")
        return self._frame


class _RobotNoRender:
    """v1-only robot — no render_rgbd attribute."""

    async def get_position(self) -> _FakePosition:
        return _FakePosition(0.1, 0.2, 0.3)


def _canned_frame(rgb_size: tuple[int, int] = (240, 320)) -> dict[str, Any]:
    h, w = rgb_size
    return {
        "rgb": np.full((h, w, 3), 128, dtype=np.uint8),
        "depth": np.full((h, w), 1.0, dtype=np.float32),
        "camera_info": {
            "fx": 200.0,
            "fy": 200.0,
            "cx": w * 0.5,
            "cy": h * 0.5,
            "width": w,
            "height": h,
            "camera_pos": np.array([0.5, -0.5, 0.7]),
            "R_cw": np.eye(3),
            "frame": "world",
        },
    }


class _StubDetector:
    """Drop-in for YoloxTinyDetector inside _LocateObjectV2."""

    def __init__(self, detections: list[Detection2D] | BaseException | None = None) -> None:
        self.detections = detections
        self.detector_metadata = {"name": "yolox-tiny", "version": "0.3.0"}
        self.calls = 0

    def detect(self, _rgb: np.ndarray) -> list[Detection2D]:
        self.calls += 1
        if isinstance(self.detections, BaseException):
            raise self.detections
        return list(self.detections or [])


def _make_v2_with_stub_detector(
    robot: _FakeRobot, detections: list[Detection2D] | BaseException | None
) -> _LocateObjectV2:
    v2 = _LocateObjectV2(robot=robot)
    v2._detector = _StubDetector(detections)  # noqa: SLF001
    return v2


# ---------- dispatch by active version ----------


@pytest.mark.asyncio
async def test_v1_active_routes_to_placeholder_v1() -> None:
    robot = _FakeRobot()
    ecm = LocateObjectECM(robot=robot, active_version_provider=lambda: "1.0.0")
    result = await ecm.execute(skill=object(), world_state={})
    assert result["object_pose"] == [0.42, -0.1, 0.55]
    assert result["confidence"] == pytest.approx(0.5)
    assert "ee-position placeholder" in result["note"]
    assert "fallback" not in result  # v1 path does not stamp fallback fields


@pytest.mark.asyncio
async def test_v2_active_routes_to_perception_path() -> None:
    robot = _FakeRobot(frame=_canned_frame())
    ecm = LocateObjectECM(robot=robot, active_version_provider=lambda: "1.1.0")
    detection = Detection2D(
        class_id=41, class_name="cup", confidence=0.87, bbox_xyxy=(150, 100, 170, 140)
    )
    ecm._v2 = _make_v2_with_stub_detector(robot, [detection])  # noqa: SLF001

    result = await ecm.execute(skill=object(), world_state={})

    # v1 schema preserved
    assert "object_pose" in result and len(result["object_pose"]) == 3
    assert result["confidence"] == pytest.approx(0.87)
    assert result["note"] == "yolox-tiny @ cup, 0.87"
    # v2 additions
    assert result["detection_class"] == "cup"
    assert result["class_id"] == 41
    assert result["bbox_2d"] == [150.0, 100.0, 170.0, 140.0]
    assert result["depth_m"] == pytest.approx(1.0)
    assert result["frame"] == "world"
    assert result["detector"] == {"name": "yolox-tiny", "version": "0.3.0"}
    assert result["fallback"] is False
    assert result["fallback_reason"] is None


@pytest.mark.asyncio
async def test_unparseable_version_falls_back_to_v1() -> None:
    robot = _FakeRobot()
    ecm = LocateObjectECM(robot=robot, active_version_provider=lambda: "garbage-not-a-version")
    result = await ecm.execute(skill=object(), world_state={})
    assert "ee-position placeholder" in result["note"]


@pytest.mark.asyncio
async def test_active_version_resolved_per_call() -> None:
    """Flipping the provider's return value mid-test takes effect on
    the next execute() — the canary mid-window flip relies on this."""
    robot = _FakeRobot(frame=_canned_frame())
    holder = {"version": "1.0.0"}

    ecm = LocateObjectECM(robot=robot, active_version_provider=lambda: holder["version"])
    detection = Detection2D(class_id=41, class_name="cup", confidence=0.9, bbox_xyxy=(0, 0, 32, 32))

    # Pre-stub the v2 detector so when we flip we don't accidentally
    # exercise the lazy-import path.
    ecm._v2 = _make_v2_with_stub_detector(robot, [detection])  # noqa: SLF001

    first = await ecm.execute(skill=object(), world_state={})
    assert "ee-position placeholder" in first["note"]

    holder["version"] = "1.1.0"
    second = await ecm.execute(skill=object(), world_state={})
    assert second["detection_class"] == "cup"


# ---------- fallback wiring ----------


@pytest.mark.asyncio
async def test_no_renderer_raises_perception_fallback_routed_to_v1() -> None:
    robot = _RobotNoRender()
    ecm = LocateObjectECM(robot=robot, active_version_provider=lambda: "1.1.0")
    result = await ecm.execute(skill=object(), world_state={})
    assert result["fallback"] is True
    assert result["fallback_reason"] == "no_renderer"
    assert "ee-position placeholder" in result["note"]


@pytest.mark.asyncio
async def test_no_detection_routes_to_v1_with_reason() -> None:
    robot = _FakeRobot(frame=_canned_frame())
    ecm = LocateObjectECM(robot=robot, active_version_provider=lambda: "1.1.0")
    ecm._v2 = _make_v2_with_stub_detector(robot, [])  # noqa: SLF001

    result = await ecm.execute(skill=object(), world_state={})
    assert result["fallback"] is True
    assert result["fallback_reason"] == "no_detection"


@pytest.mark.asyncio
async def test_inference_error_routes_to_v1() -> None:
    robot = _FakeRobot(frame=_canned_frame())
    ecm = LocateObjectECM(robot=robot, active_version_provider=lambda: "1.1.0")
    ecm._v2 = _make_v2_with_stub_detector(  # noqa: SLF001
        robot,
        PerceptionFallback("inference_failed", "synthetic"),
    )

    result = await ecm.execute(skill=object(), world_state={})
    assert result["fallback"] is True
    assert result["fallback_reason"] == "inference_failed"


@pytest.mark.asyncio
async def test_render_error_routes_to_v1() -> None:
    """Any non-PerceptionFallback exception from render_rgbd is wrapped."""
    robot = _FakeRobot(frame=RuntimeError("simulated EGL failure"))
    ecm = LocateObjectECM(robot=robot, active_version_provider=lambda: "1.1.0")
    # Pre-stub detector so the failure path doesn't try to lazy-load ONNX.
    ecm._v2 = _make_v2_with_stub_detector(robot, [])  # noqa: SLF001

    result = await ecm.execute(skill=object(), world_state={})
    assert result["fallback"] is True
    assert result["fallback_reason"] == "render_failed"


@pytest.mark.asyncio
async def test_perception_fallback_from_render_passes_through() -> None:
    """If render_rgbd itself raises PerceptionFallback (e.g. workshop
    scene missing), the original reason is preserved end-to-end."""
    robot = _FakeRobot(frame=PerceptionFallback("no_renderer", "scene missing perception camera"))
    ecm = LocateObjectECM(robot=robot, active_version_provider=lambda: "1.1.0")
    ecm._v2 = _make_v2_with_stub_detector(robot, [])  # noqa: SLF001

    result = await ecm.execute(skill=object(), world_state={})
    assert result["fallback"] is True
    assert result["fallback_reason"] == "no_renderer"


@pytest.mark.asyncio
async def test_depth_unavailable_routes_to_v1() -> None:
    """Real lift_2d_to_3d failure (NaN depth in bbox) → fallback."""
    frame = _canned_frame()
    frame["depth"][:] = np.nan
    robot = _FakeRobot(frame=frame)
    ecm = LocateObjectECM(robot=robot, active_version_provider=lambda: "1.1.0")
    detection = Detection2D(
        class_id=41, class_name="cup", confidence=0.9, bbox_xyxy=(50, 50, 70, 70)
    )
    ecm._v2 = _make_v2_with_stub_detector(robot, [detection])  # noqa: SLF001

    result = await ecm.execute(skill=object(), world_state={})
    assert result["fallback"] is True
    assert result["fallback_reason"] == "depth_unavailable"


# ---------- legacy parity ----------


@pytest.mark.asyncio
async def test_world_state_inject_failure_raises_in_v1() -> None:
    ecm = LocateObjectECM(robot=None, active_version_provider=lambda: "1.0.0")
    with pytest.raises(RuntimeError, match="Object not found"):
        await ecm.execute(skill=object(), world_state={"inject_failure": True})


@pytest.mark.asyncio
async def test_world_state_inject_failure_raises_in_v2_too() -> None:
    """v2 honours the same inject_failure contract as v1 so existing
    tests / failure-injection demos keep working under the new
    default-active version."""
    robot = _FakeRobot(frame=_canned_frame())
    ecm = LocateObjectECM(robot=robot, active_version_provider=lambda: "1.1.0")
    ecm._v2 = _make_v2_with_stub_detector(  # noqa: SLF001
        robot, [Detection2D(0, "person", 0.9, (1, 1, 2, 2))]
    )
    with pytest.raises(RuntimeError, match="Object not found"):
        await ecm.execute(skill=object(), world_state={"inject_failure": True})


@pytest.mark.asyncio
async def test_v1_path_with_no_robot_returns_static_response() -> None:
    """Mock-backend deploy: no robot = synthetic placeholder values."""
    ecm = LocateObjectECM(robot=None, active_version_provider=lambda: "1.0.0")
    result = await ecm.execute(skill=object(), world_state={})
    assert result["object_pose"] == [0.3, 0.1, 0.8]
    assert result["confidence"] == pytest.approx(0.92)


@pytest.mark.asyncio
async def test_legacy_constructor_signature_still_works() -> None:
    """Pre-Phase-B callers passing only ``robot=`` continue to work
    (mock backends, ad-hoc tests) — the version provider defaults to v1."""
    robot = _FakeRobot()
    ecm = LocateObjectECM(robot=robot)
    result = await ecm.execute(skill=object(), world_state={})
    assert "ee-position placeholder" in result["note"]

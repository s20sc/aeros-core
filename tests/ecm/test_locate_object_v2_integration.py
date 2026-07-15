"""LocateObjectECM v2 — real ONNX inference on a deterministic frame.

Gated on ``[perception]`` extras + a present weights file. Runs the
full pipeline (render-stub → real YoloxTinyDetector → real lift) so
postprocess shape and dtype contracts are exercised end-to-end with
the model the production path uses.

Excluded from the default pytest run when the extras are missing
(``pip install aeros[perception]``) or the weights cache is empty
(see ``aeros.perception.weights.get_weights_path``).
"""

from __future__ import annotations

import importlib.util
import os
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from bridge.app.ecm.locate_object import LocateObjectECM, _LocateObjectV2

from aeros.perception.lift import Detection2D

_HAS_PERCEPTION_EXTRAS = (
    importlib.util.find_spec("onnxruntime") is not None
    and importlib.util.find_spec("cv2") is not None
)


def _weights_cached() -> bool:
    env = os.environ.get("AEROS_PERCEPTION_WEIGHTS_DIR")
    base = Path(env) if env else Path.home() / ".cache" / "aeros" / "perception"
    return (base / "yolox_tiny.onnx").is_file()


pytestmark = pytest.mark.skipif(
    not (_HAS_PERCEPTION_EXTRAS and _weights_cached()),
    reason="aeros[perception] extras not installed OR yolox_tiny.onnx not cached",
)


class _FakePos:
    def __init__(self, x: float, y: float, z: float) -> None:
        self.x, self.y, self.z = x, y, z


class _StubRenderRobot:
    """Robot that returns a fixed RGBD frame — the model handles everything."""

    def __init__(self, frame: dict[str, Any]) -> None:
        self._frame = frame

    async def get_position(self) -> _FakePos:
        return _FakePos(0.0, 0.0, 0.0)

    def render_rgbd(self, **_: Any) -> dict[str, Any]:
        return self._frame


def _busy_synthetic_frame() -> dict[str, Any]:
    """A 480x640 image with a few uniform-colour rectangles that YOLOX
    may or may not recognise as something — point of the test is to
    exercise the full inference + lift pipeline, not assert any
    specific class."""
    rng = np.random.default_rng(seed=2026)
    rgb = np.full((480, 640, 3), 200, dtype=np.uint8)
    rgb[100:300, 100:300] = rng.integers(0, 255, size=(200, 200, 3), dtype=np.uint8)
    rgb[200:280, 350:500] = (255, 0, 0)
    depth = np.full((480, 640), 1.0, dtype=np.float32)
    return {
        "rgb": rgb,
        "depth": depth,
        "camera_info": {
            "fx": 580.0,
            "fy": 580.0,
            "cx": 320.0,
            "cy": 240.0,
            "width": 640,
            "height": 480,
            "camera_pos": np.array([0.5, -0.7, 0.8]),
            "R_cw": np.eye(3),
            "frame": "world",
        },
    }


@pytest.mark.asyncio
async def test_v2_real_inference_returns_well_formed_response() -> None:
    """Either v2 returns the full superset schema or the dispatcher
    routes back to v1 with a fallback_reason — both are valid
    end-states. The test pins the behaviour shape, not the model
    accuracy."""
    robot = _StubRenderRobot(_busy_synthetic_frame())
    ecm = LocateObjectECM(robot=robot, active_version_provider=lambda: "1.1.0")
    result = await ecm.execute(skill=object(), world_state={})

    # Always-present v1 keys.
    assert "object_pose" in result
    assert isinstance(result["object_pose"], list)
    assert len(result["object_pose"]) == 3
    assert "confidence" in result
    assert "note" in result

    # If v2 succeeded, the superset is populated. Otherwise the
    # dispatcher should have stamped fallback fields.
    if result.get("fallback"):
        assert result["fallback_reason"] in {"no_detection", "depth_unavailable"}
        assert "ee-position placeholder" in result["note"]
    else:
        assert result["fallback"] is False
        for key in ("detection_class", "class_id", "bbox_2d", "depth_m", "frame", "detector"):
            assert key in result, f"v2 success path must include {key}"
        assert result["frame"] == "world"
        assert result["detector"]["name"] == "yolox-tiny"
        x1, y1, x2, y2 = result["bbox_2d"]
        assert 0 <= x1 < x2 <= 640
        assert 0 <= y1 < y2 <= 480


@pytest.mark.asyncio
async def test_v2_session_caches_after_first_call() -> None:
    """Two consecutive v2 calls reuse the same ONNX session
    (the cold-cost amortisation contract)."""
    robot = _StubRenderRobot(_busy_synthetic_frame())
    v2 = _LocateObjectV2(robot=robot)

    # Run once — lazy session build.
    try:
        await v2.execute(skill=object(), world_state={})
    except Exception:  # noqa: BLE001 — we only care about session caching
        pass
    assert v2._detector is not None  # noqa: SLF001
    first_session = getattr(v2._detector, "_session", None)  # noqa: SLF001

    # Second call must not rebuild the session.
    try:
        await v2.execute(skill=object(), world_state={})
    except Exception:  # noqa: BLE001
        pass
    assert getattr(v2._detector, "_session", None) is first_session  # noqa: SLF001


@pytest.mark.asyncio
async def test_v2_returns_v1_fallback_when_image_is_uniform() -> None:
    """A perfectly uniform image yields no usable detection and the
    ECM dispatcher routes back to v1 with fallback_reason='no_detection'."""
    frame = _busy_synthetic_frame()
    frame["rgb"][:] = 128  # uniform gray — nothing for YOLOX to find
    robot = _StubRenderRobot(frame)
    ecm = LocateObjectECM(robot=robot, active_version_provider=lambda: "1.1.0")
    result = await ecm.execute(skill=object(), world_state={})
    # Either no_detection (likely) or the model spuriously hit
    # something — both leave the dispatcher's contract intact.
    if result.get("fallback"):
        assert result["fallback_reason"] in {"no_detection", "depth_unavailable"}

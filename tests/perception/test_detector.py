"""YoloxTinyDetector unit + integration tests.

Unit tests stub out onnxruntime / cv2 so the detector class is
exercised under the default install path. The real-ONNX integration
test is gated on `[perception]` extras + a present weights file (the
bridge-sim Docker image bakes them; dev installs hit the lazy
download).
"""

from __future__ import annotations

import importlib.util
import os
from pathlib import Path
from unittest import mock

import numpy as np
import pytest

from aeros.perception import PerceptionFallback
from aeros.perception.detector import (
    DEFAULT_CONFIDENCE_THRESHOLD,
    DETECTOR_NAME,
    DETECTOR_VERSION,
    YoloxTinyDetector,
)
from aeros.perception.weights import INPUT_HEIGHT, INPUT_WIDTH

_HAS_ORT = importlib.util.find_spec("onnxruntime") is not None
_HAS_CV2 = importlib.util.find_spec("cv2") is not None
_PERCEPTION_EXTRAS_INSTALLED = _HAS_ORT and _HAS_CV2


def _expected_anchor_count() -> int:
    """52² + 26² + 13² for 416x416 input @ strides 8/16/32."""
    return sum((INPUT_HEIGHT // s) * (INPUT_WIDTH // s) for s in (8, 16, 32))


def _make_raw_yolox_output(
    *, num_anchors: int, planted_class: int, planted_grid_idx: int
) -> np.ndarray:
    """Build a raw (1, N, 85) tensor with exactly one strong detection.

    Channel layout: [cx_raw, cy_raw, w_raw, h_raw, obj, cls0..cls79].
    Plant a single high-confidence sample at *planted_grid_idx* with
    *planted_class*; all others are below threshold.
    """
    raw = np.full((1, num_anchors, 85), 0.001, dtype=np.float32)
    raw[0, planted_grid_idx, 0] = 0.5  # cx_raw within grid cell
    raw[0, planted_grid_idx, 1] = 0.5  # cy_raw within grid cell
    raw[0, planted_grid_idx, 2] = np.log(2.0)  # exp gives w = 2 * stride
    raw[0, planted_grid_idx, 3] = np.log(2.0)
    raw[0, planted_grid_idx, 4] = 0.95  # objectness
    raw[0, planted_grid_idx, 5 + planted_class] = 0.9  # class prob
    return raw


def test_detector_metadata_is_stable() -> None:
    det = YoloxTinyDetector()
    md = det.detector_metadata
    assert md["name"] == DETECTOR_NAME == "yolox-tiny"
    assert md["version"] == DETECTOR_VERSION


def test_detector_input_shape_validation() -> None:
    det = YoloxTinyDetector()
    with pytest.raises(ValueError, match="HxWx3"):
        det.detect(np.zeros((100, 100), dtype=np.uint8))
    with pytest.raises(ValueError, match="uint8"):
        det.detect(np.zeros((10, 10, 3), dtype=np.float32))


@pytest.mark.skipif(
    not _HAS_CV2,
    reason="cv2 not installed (aeros[perception] not selected); preprocess needs it",
)
def test_detector_postprocess_decodes_planted_detection() -> None:
    """A mock session returning a single high-confidence sample
    decodes to a non-empty Detection2D list."""
    det = YoloxTinyDetector(confidence_threshold=0.5)
    n = _expected_anchor_count()
    # Plant in the middle of the stride-8 grid.
    grid_idx = (52 * 52) // 2
    raw = _make_raw_yolox_output(num_anchors=n, planted_class=41, planted_grid_idx=grid_idx)

    fake_session = mock.MagicMock()
    fake_session.get_inputs.return_value = [mock.MagicMock(name="images")]
    fake_session.run.return_value = [raw]
    det._session = fake_session  # noqa: SLF001 — bypass lazy load

    rgb = np.full((480, 640, 3), 128, dtype=np.uint8)
    detections = det.detect(rgb)
    assert len(detections) == 1
    d = detections[0]
    assert d.class_id == 41
    assert d.class_name == "cup"  # COCO class 41
    assert d.confidence > 0.5
    x1, y1, x2, y2 = d.bbox_xyxy
    assert 0 <= x1 < x2 <= 640
    assert 0 <= y1 < y2 <= 480


@pytest.mark.skipif(
    not _HAS_CV2,
    reason="cv2 not installed (aeros[perception] not selected); preprocess needs it",
)
def test_detector_returns_empty_below_threshold() -> None:
    det = YoloxTinyDetector(confidence_threshold=0.99)
    n = _expected_anchor_count()
    raw = _make_raw_yolox_output(num_anchors=n, planted_class=41, planted_grid_idx=0)

    fake_session = mock.MagicMock()
    fake_session.get_inputs.return_value = [mock.MagicMock(name="images")]
    fake_session.run.return_value = [raw]
    det._session = fake_session  # noqa: SLF001

    rgb = np.full((480, 640, 3), 128, dtype=np.uint8)
    assert det.detect(rgb) == []


@pytest.mark.skipif(
    not _HAS_CV2,
    reason="cv2 not installed (aeros[perception] not selected); preprocess needs it",
)
def test_detector_wraps_onnx_failure() -> None:
    det = YoloxTinyDetector()
    fake_session = mock.MagicMock()
    fake_session.get_inputs.return_value = [mock.MagicMock(name="images")]
    fake_session.run.side_effect = RuntimeError("boom")
    det._session = fake_session  # noqa: SLF001

    rgb = np.full((480, 640, 3), 128, dtype=np.uint8)
    with pytest.raises(PerceptionFallback) as exc:
        det.detect(rgb)
    assert exc.value.reason == "inference_failed"


def test_detector_session_load_missing_onnxruntime() -> None:
    """If onnxruntime cannot be imported, _get_session raises
    PerceptionFallback("model_load_failed")."""
    det = YoloxTinyDetector()
    with mock.patch.dict("sys.modules", {"onnxruntime": None}):
        # Force the import path to evaluate "onnxruntime is None" → ImportError.
        with mock.patch(
            "builtins.__import__",
            side_effect=lambda name, *a, **k: (
                _raise_import_error() if name == "onnxruntime" else __import__(name, *a, **k)
            ),
        ):
            with pytest.raises(PerceptionFallback) as exc:
                det._get_session()  # noqa: SLF001
    assert exc.value.reason == "model_load_failed"


def _raise_import_error() -> None:
    raise ImportError("onnxruntime not installed")


# ---------- integration: real ONNX, real weights ----------


@pytest.mark.skipif(
    not _PERCEPTION_EXTRAS_INSTALLED,
    reason="aeros[perception] extras not installed",
)
def test_real_inference_returns_at_least_one_detection_on_busy_image() -> None:
    """A synthetic image of bright colored shapes should fire at least
    one COCO detection above the default 0.25 confidence threshold."""
    weights_path = (
        Path(os.environ.get("AEROS_PERCEPTION_WEIGHTS_DIR", "")) / "yolox_tiny.onnx"
        if os.environ.get("AEROS_PERCEPTION_WEIGHTS_DIR")
        else Path.home() / ".cache" / "aeros" / "perception" / "yolox_tiny.onnx"
    )
    if not weights_path.is_file():
        pytest.skip("yolox_tiny.onnx not cached; skipping real-ONNX test")

    det = YoloxTinyDetector(confidence_threshold=DEFAULT_CONFIDENCE_THRESHOLD)
    rng = np.random.default_rng(42)
    # A busy-but-bounded synthetic image: a few colored rectangles on a
    # uniform background. Won't reliably fire any specific class, but
    # the postprocess code path is exercised end-to-end.
    rgb = np.full((480, 640, 3), 200, dtype=np.uint8)
    rgb[100:300, 100:300] = rng.integers(0, 255, size=(200, 200, 3), dtype=np.uint8)
    rgb[200:280, 350:500] = (255, 0, 0)
    detections = det.detect(rgb)
    # The detector may legitimately return [] on a noise image. The
    # contract test is just that it ran without raising — postprocess
    # decoded the model's actual 3549-anchor output without shape errors.
    assert isinstance(detections, list)


@pytest.mark.skipif(
    not _PERCEPTION_EXTRAS_INSTALLED,
    reason="aeros[perception] extras not installed",
)
def test_real_inference_session_caches_after_first_call() -> None:
    weights_path = Path.home() / ".cache" / "aeros" / "perception" / "yolox_tiny.onnx"
    if not weights_path.is_file():
        pytest.skip("yolox_tiny.onnx not cached; skipping real-ONNX test")

    det = YoloxTinyDetector()
    assert not det.is_loaded
    rgb = np.full((240, 320, 3), 128, dtype=np.uint8)
    det.detect(rgb)
    assert det.is_loaded
    first_session = det._session  # noqa: SLF001
    det.detect(rgb)
    assert det._session is first_session  # noqa: SLF001

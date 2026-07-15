"""YoloxTinyDetector — ONNX Runtime wrapper around YOLOX-tiny.

Re-authored from upstream YOLOX (Apache-2.0, see NOTICE) — preprocess,
post-decode and per-class NMS are written fresh against the model's
documented I/O contract (input ``[1, 3, 416, 416]`` float32, output
``[1, 3549, 85]`` for the COCO-pretrained tiny variant). cv2 and
onnxruntime are imported lazily inside the constructor so the
default ``import aeros.perception`` is free of these heavy deps.

Failure modes raise :class:`PerceptionFallback` with a stable reason
string; the ECM dispatcher routes to v1 and the audit chain records
``fallback_reason``.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray

from aeros.perception.coco import COCO_CLASSES
from aeros.perception.fallback import PerceptionFallback
from aeros.perception.lift import Detection2D
from aeros.perception.weights import (
    INPUT_HEIGHT,
    INPUT_WIDTH,
    get_weights_path,
)

if TYPE_CHECKING:
    import onnxruntime as ort

logger = logging.getLogger(__name__)


# Stable detector revision string. Bump when inference behaviour
# changes (model swap, postprocess change, NMS tweak) so audit
# consumers can group events independently of the wheel version.
DETECTOR_NAME = "yolox-tiny"
DETECTOR_VERSION = "0.3.0"

DEFAULT_CONFIDENCE_THRESHOLD = 0.25  # YOLOX upstream default
DEFAULT_NMS_IOU_THRESHOLD = 0.45  # YOLOX upstream default


@dataclass(frozen=True)
class _Preprocessed:
    """Padded, NCHW-ed image plus the resize ratio for back-projection."""

    tensor: NDArray[np.float32]  # (1, 3, H, W) float32
    ratio: float  # original_image / model_input scale


class YoloxTinyDetector:
    """Lazy-loading YOLOX-tiny ONNX detector.

    The ONNX session is built on the first :meth:`detect` call; cold
    cost is ~3-8 s on CPU, hot calls are ~30-50 ms / frame. Constructed
    once per ECM v2 instance and reused across requests.

    Parameters:
      weights_path: optional override pointing at a local
        ``yolox_tiny.onnx``; default uses
        :func:`aeros.perception.weights.get_weights_path` with lazy
        download.
      confidence_threshold: per-class score floor (post sigmoid * obj).
        Detections below this drop out before NMS.
      nms_iou_threshold: per-class NMS IoU threshold.
      providers: ONNX Runtime execution providers, in order of
        preference. Default is CPU-only for portability.
    """

    def __init__(
        self,
        *,
        weights_path: Path | None = None,
        confidence_threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
        nms_iou_threshold: float = DEFAULT_NMS_IOU_THRESHOLD,
        providers: list[str] | None = None,
    ) -> None:
        self._weights_path = weights_path
        self._confidence_threshold = float(confidence_threshold)
        self._nms_iou_threshold = float(nms_iou_threshold)
        self._providers = providers or ["CPUExecutionProvider"]
        self._session: ort.InferenceSession | None = None  # lazy

    # ----- public API ----- #

    def detect(self, rgb: NDArray[np.uint8]) -> list[Detection2D]:
        """Run the detector on a single RGB frame.

        Empty list = nothing above the confidence threshold (caller
        decides whether to raise ``PerceptionFallback("no_detection")``
        — this method is the inference primitive, not the policy).

        Raises ``PerceptionFallback`` for setup-side failures
        (weights missing, model load failed, etc.).
        """
        if rgb.ndim != 3 or rgb.shape[2] != 3:
            raise ValueError(f"detect expects HxWx3 RGB, got {rgb.shape}")
        if rgb.dtype != np.uint8:
            raise ValueError(f"detect expects uint8, got {rgb.dtype}")

        session = self._get_session()
        pre = self._preprocess(rgb)
        try:
            ort_outputs = session.run(None, {session.get_inputs()[0].name: pre.tensor})
        except Exception as exc:  # noqa: BLE001 — wrap any ORT failure
            raise PerceptionFallback(
                "inference_failed",
                f"{type(exc).__name__}: {exc}",
            ) from exc

        return self._postprocess(
            ort_outputs[0],
            ratio=pre.ratio,
            original_height=int(rgb.shape[0]),
            original_width=int(rgb.shape[1]),
        )

    @property
    def is_loaded(self) -> bool:
        """True iff the ONNX session has been built (post first detect)."""
        return self._session is not None

    @property
    def detector_metadata(self) -> dict[str, str]:
        """Stable identity stamped onto every detection (audit grouping)."""
        return {"name": DETECTOR_NAME, "version": DETECTOR_VERSION}

    # ----- internals ----- #

    def _get_session(self) -> ort.InferenceSession:
        if self._session is not None:
            return self._session
        try:
            import onnxruntime as ort
        except ImportError as exc:
            raise PerceptionFallback(
                "model_load_failed",
                "onnxruntime is not installed; install with `pip install aeros[perception]`",
            ) from exc

        weights = self._weights_path or get_weights_path()
        try:
            self._session = ort.InferenceSession(str(weights), providers=self._providers)
        except Exception as exc:  # noqa: BLE001 — ONNX raises a wide range
            raise PerceptionFallback(
                "model_load_failed",
                f"{type(exc).__name__}: {exc}",
            ) from exc
        logger.info(
            "perception: ONNX session ready for %s (providers=%s)",
            weights,
            self._providers,
        )
        return self._session

    @staticmethod
    def _preprocess(rgb: NDArray[np.uint8]) -> _Preprocessed:
        """Resize-and-pad RGB to YOLOX input geometry.

        Aspect-preserving resize into a 416x416 canvas padded with
        gray (114). Returns NCHW float32 tensor + the resize ratio
        used to back-project bboxes to original image coords.
        """
        try:
            import cv2
        except ImportError as exc:
            raise PerceptionFallback(
                "model_load_failed",
                "opencv-python-headless is not installed; install with "
                "`pip install aeros[perception]`",
            ) from exc

        h, w = rgb.shape[:2]
        ratio = min(INPUT_HEIGHT / h, INPUT_WIDTH / w)
        rh, rw = int(h * ratio), int(w * ratio)
        resized = cv2.resize(rgb, (rw, rh), interpolation=cv2.INTER_LINEAR)
        canvas = np.full((INPUT_HEIGHT, INPUT_WIDTH, 3), 114, dtype=np.uint8)
        canvas[:rh, :rw] = resized
        # HWC → CHW, add batch dim, cast to float32 (no normalisation —
        # YOLOX trains on raw 0..255 pixel values).
        tensor = canvas.transpose(2, 0, 1)[None].astype(np.float32, copy=False)
        return _Preprocessed(tensor=np.ascontiguousarray(tensor), ratio=float(ratio))

    def _postprocess(
        self,
        raw: NDArray[np.float32],
        *,
        ratio: float,
        original_height: int,
        original_width: int,
    ) -> list[Detection2D]:
        """Decode the raw (1, N, 85) tensor into NMS'd Detection2Ds.

        YOLOX postprocess shape (re-authored from upstream demo):

        1. Decode (cx, cy) by adding grid offsets and multiplying by
           the per-anchor stride; decode (w, h) via exp(raw) * stride.
        2. Compose score = objectness * per-class probability.
        3. Filter by confidence threshold per class.
        4. Per-class NMS at the configured IoU threshold.
        5. Pick the single highest-confidence detection across all
           classes (v2 returns one detection — multi-object tracking
           is out of scope).
        """
        outputs = raw.copy()
        if outputs.ndim != 3 or outputs.shape[-1] != 85:
            raise PerceptionFallback(
                "inference_failed",
                f"unexpected YOLOX output shape {outputs.shape}",
            )
        outputs = outputs[0]  # (N, 85), single batch

        outputs = self._decode_grids(outputs)

        # Class score: objectness * class_prob (both already sigmoid'd by
        # the ONNX export). Pick the best class per anchor.
        obj = outputs[:, 4:5]
        cls_scores = outputs[:, 5:]
        scores = obj * cls_scores  # (N, 80)
        class_ids = scores.argmax(axis=1)
        class_confidences = scores.max(axis=1)

        keep = class_confidences >= self._confidence_threshold
        if not np.any(keep):
            return []

        boxes_cxcywh = outputs[keep, :4]
        boxes_xyxy = self._cxcywh_to_xyxy(boxes_cxcywh) / ratio
        # Clip to original image bounds.
        boxes_xyxy[:, 0::2] = np.clip(boxes_xyxy[:, 0::2], 0, original_width)
        boxes_xyxy[:, 1::2] = np.clip(boxes_xyxy[:, 1::2], 0, original_height)
        confidences = class_confidences[keep]
        class_ids = class_ids[keep]

        # Per-class NMS, then pick the global best.
        best: tuple[float, int, NDArray[np.float32]] | None = None
        for cls in np.unique(class_ids):
            mask = class_ids == cls
            kept_idx = self._nms_indices(
                boxes_xyxy[mask], confidences[mask], self._nms_iou_threshold
            )
            for i in kept_idx:
                conf = float(confidences[mask][i])
                if best is None or conf > best[0]:
                    best = (conf, int(cls), boxes_xyxy[mask][i])
        if best is None:
            return []
        confidence, class_id, bbox = best
        x1, y1, x2, y2 = (float(v) for v in bbox)
        if not (0 <= class_id < len(COCO_CLASSES)):
            class_name = f"class_{class_id}"
        else:
            class_name = COCO_CLASSES[class_id]
        return [
            Detection2D(
                class_id=class_id,
                class_name=class_name,
                confidence=confidence,
                bbox_xyxy=(x1, y1, x2, y2),
            )
        ]

    @staticmethod
    def _decode_grids(outputs: NDArray[np.float32]) -> NDArray[np.float32]:
        """Apply YOLOX's anchor-free grid decoding in-place.

        YOLOX-tiny exports use strides [8, 16, 32]. For 416x416 input
        the grid sizes are 52, 26, 13 → 52² + 26² + 13² = 3549 anchors.
        The first two output channels are ``(cx_raw, cy_raw)`` relative
        to the grid cell, the next two are ``(log(w/stride),
        log(h/stride))``. Decode:

            cx = (cx_raw + grid_x) * stride
            cy = (cy_raw + grid_y) * stride
            w  = exp(w_raw) * stride
            h  = exp(h_raw) * stride
        """
        strides = (8, 16, 32)
        grids: list[NDArray[np.float32]] = []
        expanded_strides: list[NDArray[np.float32]] = []
        for stride in strides:
            hsize = INPUT_HEIGHT // stride
            wsize = INPUT_WIDTH // stride
            xv, yv = np.meshgrid(np.arange(wsize), np.arange(hsize))
            grid = np.stack((xv, yv), axis=-1).reshape(-1, 2).astype(np.float32)
            grids.append(grid)
            expanded_strides.append(np.full((grid.shape[0], 1), stride, dtype=np.float32))
        grid_stack = np.concatenate(grids, axis=0)
        stride_stack = np.concatenate(expanded_strides, axis=0)
        if grid_stack.shape[0] != outputs.shape[0]:
            raise PerceptionFallback(
                "inference_failed",
                f"YOLOX anchor count mismatch: model emitted "
                f"{outputs.shape[0]} but grid expects {grid_stack.shape[0]}",
            )
        outputs[:, :2] = (outputs[:, :2] + grid_stack) * stride_stack
        outputs[:, 2:4] = np.exp(outputs[:, 2:4]) * stride_stack
        return outputs

    @staticmethod
    def _cxcywh_to_xyxy(boxes: NDArray[np.float32]) -> NDArray[np.float32]:
        out = np.empty_like(boxes)
        out[:, 0] = boxes[:, 0] - boxes[:, 2] * 0.5
        out[:, 1] = boxes[:, 1] - boxes[:, 3] * 0.5
        out[:, 2] = boxes[:, 0] + boxes[:, 2] * 0.5
        out[:, 3] = boxes[:, 1] + boxes[:, 3] * 0.5
        return out

    @staticmethod
    def _nms_indices(
        boxes: NDArray[np.float32],
        scores: NDArray[np.float32],
        iou_threshold: float,
    ) -> list[int]:
        """Greedy IoU non-maximum suppression. Returns indices in
        descending-score order with overlapping detections suppressed.
        Pure numpy — fine for the ~hundreds-of-anchors regime YOLOX
        produces post-confidence filter."""
        if len(boxes) == 0:
            return []
        x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
        areas = (x2 - x1) * (y2 - y1)
        order = scores.argsort()[::-1].tolist()
        kept: list[int] = []
        while order:
            i = order.pop(0)
            kept.append(i)
            if not order:
                break
            xx1 = np.maximum(x1[i], x1[order])
            yy1 = np.maximum(y1[i], y1[order])
            xx2 = np.minimum(x2[i], x2[order])
            yy2 = np.minimum(y2[i], y2[order])
            inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
            iou = inter / (areas[i] + areas[order] - inter + 1e-9)
            order = [j for k, j in enumerate(order) if iou[k] <= iou_threshold]
        return kept

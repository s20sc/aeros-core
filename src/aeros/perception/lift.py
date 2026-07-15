"""2D bbox + depth → 3D position in world frame.

Pure numpy. No onnxruntime / opencv dependency, so this module is
importable and testable under the default install (without the
`[perception]` extra).

The lift heuristic (25th-percentile depth inside the bbox, instead of
the central pixel) was borrowed in spirit from dimos
(``dimos/perception/object_tracker_3d.py:_get_depth_from_bbox``,
Apache-2.0 — see NOTICE). The reason: cup edges and table seams in
the workshop scene generate depth-discontinuity outliers that bias a
naïve mean toward "the table behind the cup". 25th percentile pulls
toward the **closer** half of the bbox, which is where the object
actually is.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

from aeros.perception.fallback import PerceptionFallback


@dataclass(frozen=True)
class Detection2D:
    """A single 2D detection from the YOLOX wrapper.

    Attributes:
      class_id: COCO class index (0-79).
      class_name: Human-readable label (cup, bottle, ...).
      confidence: post-NMS detector score in [0, 1].
      bbox_xyxy: (x1, y1, x2, y2) in pixel coordinates of the captured
        frame — (0, 0) is top-left, x increases right, y increases down.
    """

    class_id: int
    class_name: str
    confidence: float
    bbox_xyxy: tuple[float, float, float, float]

    @property
    def bbox_center(self) -> tuple[float, float]:
        x1, y1, x2, y2 = self.bbox_xyxy
        return (0.5 * (x1 + x2), 0.5 * (y1 + y2))

    @property
    def bbox_width(self) -> float:
        return float(self.bbox_xyxy[2] - self.bbox_xyxy[0])

    @property
    def bbox_height(self) -> float:
        return float(self.bbox_xyxy[3] - self.bbox_xyxy[1])


@dataclass(frozen=True)
class Detection3D:
    """A 2D detection lifted to a 3D world-frame point + depth."""

    detection_2d: Detection2D
    point_world: tuple[float, float, float]
    depth_m: float
    frame: str = "world"


def lift_2d_to_3d(
    detection: Detection2D,
    *,
    depth: NDArray[np.float32],
    camera_info: dict[str, Any],
) -> Detection3D:
    """Project a 2D bbox into a single 3D world-frame point.

    Steps:

    1. Crop the depth image to the bbox.
    2. Compute the 25th-percentile of finite, positive samples.
    3. Unproject the bbox centre at that depth using the pinhole
       intrinsics (``fx, fy, cx, cy``).
    4. Apply the camera-to-world rotation ``R_cw`` and add
       ``camera_pos`` to land in world frame.

    Raises ``PerceptionFallback("depth_unavailable")`` when the bbox
    contains no usable depth samples.
    """
    if depth.ndim != 2:
        raise ValueError(f"depth must be 2D, got shape {depth.shape}")

    height, width = depth.shape
    fx = float(camera_info["fx"])
    fy = float(camera_info["fy"])
    cx = float(camera_info["cx"])
    cy = float(camera_info["cy"])
    R_cw: NDArray[np.float64] = np.asarray(camera_info["R_cw"], dtype=np.float64)
    camera_pos: NDArray[np.float64] = np.asarray(camera_info["camera_pos"], dtype=np.float64)

    x1, y1, x2, y2 = detection.bbox_xyxy
    # Clip bbox to the image. After clipping the bbox can still be
    # zero-area if the detector returned coords entirely off-frame —
    # that path also fails the depth-sample check below.
    xi1 = max(0, int(np.floor(x1)))
    yi1 = max(0, int(np.floor(y1)))
    xi2 = min(width, int(np.ceil(x2)))
    yi2 = min(height, int(np.ceil(y2)))

    roi = depth[yi1:yi2, xi1:xi2]
    valid = roi[np.isfinite(roi) & (roi > 0)]
    if valid.size == 0:
        raise PerceptionFallback(
            "depth_unavailable",
            f"no finite positive depth in bbox ({x1:.1f},{y1:.1f},{x2:.1f},{y2:.1f})",
        )
    depth_m = float(np.percentile(valid, 25.0))

    u, v = detection.bbox_center
    x_cam = (u - cx) * depth_m / fx
    y_cam = (v - cy) * depth_m / fy
    z_cam = depth_m
    point_world = R_cw @ np.array([x_cam, y_cam, z_cam], dtype=np.float64) + camera_pos

    return Detection3D(
        detection_2d=detection,
        point_world=(
            float(point_world[0]),
            float(point_world[1]),
            float(point_world[2]),
        ),
        depth_m=depth_m,
        frame=str(camera_info.get("frame", "world")),
    )

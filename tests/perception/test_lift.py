"""Pure-numpy lift_2d_to_3d — no MuJoCo, no ONNX."""

from __future__ import annotations

import numpy as np
import pytest

from aeros.perception import (
    Detection2D,
    PerceptionFallback,
    lift_2d_to_3d,
)


def _camera_info_axis_aligned() -> dict:
    """Camera at world origin looking down +x with image-y mapped to -z.

    R_cw is OpenCV optical: x_cam right = world +y,
    y_cam down = world -z, z_cam forward = world +x. Columns
    correspond to the three optical-frame axes expressed in world.
    """
    return {
        "fx": 100.0,
        "fy": 100.0,
        "cx": 50.0,
        "cy": 50.0,
        "width": 100,
        "height": 100,
        "camera_pos": np.array([0.0, 0.0, 0.0]),
        "R_cw": np.array(
            [
                # row 0 (world x): [right_x, down_x, forward_x] = [0, 0, 1]
                [0.0, 0.0, 1.0],
                # row 1 (world y): [right_y, down_y, forward_y] = [1, 0, 0]
                [1.0, 0.0, 0.0],
                # row 2 (world z): [right_z, down_z, forward_z] = [0, -1, 0]
                [0.0, -1.0, 0.0],
            ]
        ),
        "frame": "world",
    }


def test_lift_centre_pixel_with_uniform_depth() -> None:
    ci = _camera_info_axis_aligned()
    depth = np.full((100, 100), 1.0, dtype=np.float32)
    det = Detection2D(class_id=0, class_name="thing", confidence=0.9, bbox_xyxy=(48, 48, 52, 52))
    lifted = lift_2d_to_3d(det, depth=depth, camera_info=ci)
    # Centre pixel + 1m depth → (0,0,1) in camera optical → R_cw @ that
    # gives world +x at distance 1.
    assert lifted.point_world == pytest.approx((1.0, 0.0, 0.0), abs=1e-6)
    assert lifted.depth_m == pytest.approx(1.0)
    assert lifted.frame == "world"


def test_lift_off_centre_pixel_unprojects_correctly() -> None:
    ci = _camera_info_axis_aligned()
    depth = np.full((100, 100), 2.0, dtype=np.float32)
    # Bbox centred at (60, 50): u-cx=10, v-cy=0 → x_cam=10*2/100=0.2,
    # y_cam=0. With R_cw mapping x_cam → world +y, the world point is
    # (forward*depth + right*x_cam) = (2.0, 0.2, 0).
    det = Detection2D(class_id=0, class_name="thing", confidence=0.9, bbox_xyxy=(58, 48, 62, 52))
    lifted = lift_2d_to_3d(det, depth=depth, camera_info=ci)
    assert lifted.point_world == pytest.approx((2.0, 0.2, 0.0), abs=1e-6)


def test_lift_uses_25th_percentile_for_depth_outliers() -> None:
    """A bbox where most samples are at the object depth picks the
    object, even with a thin background ring (table behind the cup)."""
    ci = _camera_info_axis_aligned()
    depth = np.full((100, 100), 5.0, dtype=np.float32)  # far background
    # 8x8 bbox with a 6x6 inner patch at 1m. 36 close samples vs. 28
    # far → 25th percentile lands in the close half.
    depth[47:53, 47:53] = 1.0
    det = Detection2D(class_id=0, class_name="thing", confidence=0.9, bbox_xyxy=(46, 46, 54, 54))
    lifted = lift_2d_to_3d(det, depth=depth, camera_info=ci)
    assert lifted.depth_m == pytest.approx(1.0, abs=0.01)


def test_lift_raises_on_no_valid_depth() -> None:
    ci = _camera_info_axis_aligned()
    depth = np.full((100, 100), np.nan, dtype=np.float32)
    det = Detection2D(class_id=0, class_name="thing", confidence=0.9, bbox_xyxy=(48, 48, 52, 52))
    with pytest.raises(PerceptionFallback) as exc:
        lift_2d_to_3d(det, depth=depth, camera_info=ci)
    assert exc.value.reason == "depth_unavailable"


def test_lift_raises_on_zero_depth() -> None:
    """All-zero depth is not "valid" — only positive finite values count."""
    ci = _camera_info_axis_aligned()
    depth = np.zeros((100, 100), dtype=np.float32)
    det = Detection2D(class_id=0, class_name="thing", confidence=0.9, bbox_xyxy=(48, 48, 52, 52))
    with pytest.raises(PerceptionFallback) as exc:
        lift_2d_to_3d(det, depth=depth, camera_info=ci)
    assert exc.value.reason == "depth_unavailable"


def test_lift_clips_bbox_to_image_bounds() -> None:
    """A bbox spilling off the image edge is clipped, not erroring."""
    ci = _camera_info_axis_aligned()
    depth = np.full((100, 100), 1.0, dtype=np.float32)
    det = Detection2D(class_id=0, class_name="thing", confidence=0.9, bbox_xyxy=(-10, -10, 50, 50))
    lifted = lift_2d_to_3d(det, depth=depth, camera_info=ci)
    assert lifted.depth_m == pytest.approx(1.0)


def test_lift_rejects_3d_depth_array() -> None:
    ci = _camera_info_axis_aligned()
    bad_depth = np.zeros((100, 100, 3), dtype=np.float32)
    det = Detection2D(class_id=0, class_name="thing", confidence=0.9, bbox_xyxy=(0, 0, 1, 1))
    with pytest.raises(ValueError, match="depth must be 2D"):
        lift_2d_to_3d(det, depth=bad_depth, camera_info=ci)

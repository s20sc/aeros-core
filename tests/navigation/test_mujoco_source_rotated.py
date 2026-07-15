"""Rotated MuJoCo geom AABB enumeration.

Pre-: ``obstacles_from_mujoco`` read ``model.geom_size`` directly
as the planar half-extents, ignoring ``data.geom_xmat``. A 45°-rotated
box in the workshop scene was reported as a smaller axis-aligned
footprint than its actual rotated extent — so the costmap had a free
corridor where the rotated geom physically protrudes, and A* could plan
through what looked empty but was occupied.

These tests synthesise a tiny MuJoCo scene with a known rotation and
assert the world-frame planar AABB encloses the rotated geom's actual
projection. The tests are gated behind ``mujoco`` being importable —
that's already in the [sim] extra and present in the dev venv.
"""

from __future__ import annotations

import math

import pytest

mujoco = pytest.importorskip("mujoco")  # [sim] extra

from aeros.navigation.mujoco_source import obstacles_from_mujoco  # noqa: E402


class _RT:
    """Minimal MuJoCoRuntime shape: just (model, data) attributes."""

    def __init__(self, xml: str) -> None:
        self.model = mujoco.MjModel.from_xml_string(xml)
        self.data = mujoco.MjData(self.model)
        mujoco.mj_forward(self.model, self.data)


def _box_xml(*, euler: str, hx: float, hy: float, hz: float) -> str:
    """Workshop-scene-shaped XML with one box geom rotated by ``euler``."""
    return f"""
<mujoco>
  <worldbody>
    <geom name="floor" type="plane" size="2 2 0.1"/>
    <geom name="rot_box"
          type="box"
          size="{hx} {hy} {hz}"
          pos="0 0 {hz}"
          euler="{euler}"/>
  </worldbody>
</mujoco>
"""


def test_rotated_box_extends_to_diagonal() -> None:
    """A 45°-rotated 0.10×0.20 (planar) box has diagonal half-extents
    of (0.10+0.20)/sqrt(2) ≈ 0.2121 in BOTH x and y after rotation.

    Pre- the reported half-extents would still be (0.10, 0.20),
    so 21 cm × 21 cm of physical occupancy was treated as 10 cm × 20 cm.
    """
    rt = _RT(xml=_box_xml(euler="0 0 45", hx=0.10, hy=0.20, hz=0.30))

    obstacles = obstacles_from_mujoco(rt)
    assert len(obstacles) == 1, [o.name for o in obstacles]

    obs = obstacles[0]
    assert obs.name == "rot_box"

    expected = (0.10 + 0.20) / math.sqrt(2.0)
    assert obs.half_extents[0] == pytest.approx(expected, abs=1e-6)
    assert obs.half_extents[1] == pytest.approx(expected, abs=1e-6)


def test_axis_aligned_box_unchanged() -> None:
    """An unrotated box reports its native half-extents — guard against
    accidentally over-inflating the axis-aligned workshop scene."""
    rt = _RT(xml=_box_xml(euler="0 0 0", hx=0.15, hy=0.25, hz=0.30))

    obstacles = obstacles_from_mujoco(rt)
    assert len(obstacles) == 1
    assert obstacles[0].half_extents == pytest.approx((0.15, 0.25), abs=1e-9)


def test_rotated_cylinder_lying_down_projects_full_length() -> None:
    """A cylinder rotated 90° around x lies flat: its body-z (length)
    axis now points along world-y, so the planar y half-extent must
    equal the cylinder's half-length, not the radius.

    Pre- the lying-down cylinder reported (radius, radius) for
    both axes — a long pipe across the workshop floor would be invisible
    to the costmap beyond a small disc around its centre.
    """
    xml = """
<mujoco>
  <worldbody>
    <geom name="floor" type="plane" size="2 2 0.1"/>
    <geom name="pipe"
          type="cylinder"
          size="0.05 0.40"
          pos="0 0 0.05"
          euler="90 0 0"/>
  </worldbody>
</mujoco>
"""
    rt = _RT(xml=xml)

    obstacles = obstacles_from_mujoco(rt)
    pipes = [o for o in obstacles if o.name == "pipe"]
    assert len(pipes) == 1
    pipe = pipes[0]

    # x is still the cylinder radius (perpendicular to the axis).
    assert pipe.half_extents[0] == pytest.approx(0.05, abs=1e-6)
    # y is now the cylinder's half-length, not its radius.
    assert pipe.half_extents[1] == pytest.approx(0.40, abs=1e-6)


def test_rotated_box_45_around_z_with_unequal_xy() -> None:
    """Cross-check: at 45° around z, an asymmetric box's planar AABB is
    symmetric in x and y (the projection is a square)."""
    rt = _RT(xml=_box_xml(euler="0 0 45", hx=0.30, hy=0.10, hz=0.20))

    obstacles = obstacles_from_mujoco(rt)
    box = next(o for o in obstacles if o.name == "rot_box")
    expected = (0.30 + 0.10) / math.sqrt(2.0)
    assert box.half_extents[0] == pytest.approx(expected, abs=1e-6)
    assert box.half_extents[1] == pytest.approx(expected, abs=1e-6)

"""Independent checks for the offline example, using one fixture clock and pose frame."""

import math
from dataclasses import dataclass
from sys import float_info

from aeros.interfaces import Position

_MAX_AGE_MS = 100
_MAX_DISTANCE_M = 0.010
_MIN_ABS_DOT = math.cos(math.radians(5) / 2)


@dataclass(frozen=True)
class Reading:
    """A fixture observation tied to the command receipt, separate from its outcome."""

    task_id: str
    seq: int
    source: str
    pose: Position
    captured_ms: int
    stable: bool
    holding: bool


def _validated_orientation(pose: Position) -> tuple[float, ...] | None:
    """Validate all pose components and return the unit quaternion, if defined."""
    if not isinstance(pose, Position):
        return None
    q = (pose.qx, pose.qy, pose.qz, pose.qw)
    for value in (pose.x, pose.y, pose.z, *q):
        if type(value) not in (int, float) or not -float_info.max <= value <= float_info.max:
            return None
    # Scale first so even extreme finite inputs cannot overflow or underflow the norm.
    scale = max(map(abs, q))
    if not scale:
        return None
    scaled = tuple(v / scale for v in q)
    norm = math.hypot(*scaled)
    return tuple(v / norm for v in scaled)


def within_pose(target: Position, actual: Position) -> str | None:
    """Return a rejection reason unless the poses agree within 10 mm and 5 degrees."""
    a, b = _validated_orientation(target), _validated_orientation(actual)
    if a is None or b is None:
        return "invalid_pose"
    distance = math.dist((target.x, target.y, target.z), (actual.x, actual.y, actual.z))
    # Allow roundoff at both inclusive boundaries, e.g. 0.51 - 0.50 > 0.01 in binary.
    if distance > _MAX_DISTANCE_M + 1e-15:
        return "position_miss"
    # q and -q describe the same rotation. The dot product gives the half-angle cosine.
    dot = math.fsum(x * y for x, y in zip(a, b, strict=True))
    if abs(dot) < _MIN_ABS_DOT - 1e-15:
        return "rotation_miss"
    return None


def check_arrival(
    reading: Reading | None,
    *,
    task_id: str,
    seq: int,
    target: Position,
    after_ms: int,
    now_ms: int,
    holding: bool,
) -> str | None:
    """Require a fresh, stable reading captured strictly after the matching receipt."""
    if not isinstance(reading, Reading):
        return "missing_reading"
    if type(reading.source) is not str or reading.source != "fixture-sensor":
        return "wrong_source"
    if (
        type(task_id) is not str
        or not task_id.strip()
        or type(reading.task_id) is not str
        or reading.task_id != task_id
    ):
        return "wrong_task"
    if type(seq) is not int or seq < 0 or type(reading.seq) is not int or reading.seq != seq:
        return "wrong_sequence"
    if any(type(t) is not int or t < 0 for t in (after_ms, reading.captured_ms, now_ms)):
        return "invalid_time"
    if reading.captured_ms <= after_ms:
        return "before_receipt"
    if reading.captured_ms > now_ms:
        return "future"
    if now_ms - reading.captured_ms > _MAX_AGE_MS:
        return "stale"
    if reading.stable is not True:
        return "unstable"
    if type(holding) is not bool or reading.holding is not holding:
        return "holding_mismatch"
    return within_pose(target, reading.pose)

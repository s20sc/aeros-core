"""Prewritten sensor records. The arm cannot write to this timeline."""

from dataclasses import dataclass, replace

from aeros.interfaces import Position
from aeros.offline.arrival import Reading

GOAL = "put the cube in the tray"
TASK = "cube-to-tray-1"
SCENARIOS = (
    "success",
    "grasp-miss",
    "release-miss",
    "release-rotated",
    "release-stale",
    "holding-lost",
    "missing-stop",
    "result-failed",
    "result-missing",
    "hang",
    "disconnect",
)


@dataclass(frozen=True)
class Placement:
    """A separate view of the object, independent of wrist pose and driver replies."""

    task_id: str
    seq: int
    source: str
    object_id: str
    pose: Position
    captured_ms: int


@dataclass(frozen=True)
class Replay:
    readings: tuple[Reading | None, ...]
    result: Placement | None


def replay(scenario: str) -> Replay:
    """Virtual clock: receipts at 1,000 ms intervals, checks 150 ms later."""
    if scenario not in SCENARIOS:
        raise ValueError("Unknown fixture")
    # Sensor samples are declared independently of the commanded targets.
    approach = Reading(TASK, 1, "fixture-sensor", Position(0.20, 0, 0.1), 1100, True, False)
    closed = Reading(TASK, 2, "fixture-sensor", Position(0.20, 0, 0.1), 2100, True, True)
    carried = Reading(TASK, 3, "fixture-sensor", Position(0.50, 0, 0.1), 3100, True, True)
    opened = Reading(TASK, 4, "fixture-sensor", Position(0.50, 0, 0.1), 4100, True, False)
    result: Placement | None = Placement(
        TASK, 4, "fixture-judge", "cube", Position(0.50, 0, 0.1), 4110
    )

    if scenario == "grasp-miss":
        approach = replace(approach, pose=Position(0.15, 0, 0.1))
    elif scenario == "release-miss":
        carried = replace(carried, pose=Position(0.45, 0, 0.1))
    elif scenario == "release-rotated":
        carried = replace(carried, pose=Position(0.50, 0, 0.1, qz=1, qw=0))
    elif scenario == "release-stale":
        carried = replace(carried, captured_ms=3010)
    elif scenario == "holding-lost":
        carried = replace(carried, holding=False)
    elif scenario == "missing-stop":
        closed = replace(closed, stable=False)
    elif scenario == "result-failed":
        result = Placement(TASK, 4, "fixture-judge", "cube", Position(0.40, 0, 0.1), 4110)
    elif scenario == "result-missing":
        result = None
    return Replay((approach, closed, carried, opened), result)

"""Pure checks of the offline observation and pose boundaries."""

import math
import unittest
from dataclasses import replace
from functools import partial
from typing import cast

from aeros.interfaces import Position
from aeros.offline.arrival import Reading, check_arrival, within_pose

_READING = Reading("pick", 1, "fixture-sensor", Position(), 11, stable=True, holding=False)


class ArrivalTests(unittest.TestCase):
    def setUp(self) -> None:
        self.check = partial(
            check_arrival,
            task_id="pick",
            seq=1,
            target=Position(),
            after_ms=10,
            now_ms=20,
            holding=False,
        )

    def test_only_independent_evidence_for_this_receipt(self) -> None:
        self.assertEqual(self.check(None), "missing_reading")
        self.assertEqual(self.check(replace(_READING, source="planner")), "wrong_source")
        self.assertEqual(self.check(replace(_READING, task_id="other")), "wrong_task")
        self.assertEqual(self.check(replace(_READING, seq=2)), "wrong_sequence")
        self.assertEqual(self.check(replace(_READING, seq=True)), "wrong_sequence")
        self.assertEqual(self.check(_READING, seq=True), "wrong_sequence")

    def test_strictly_after_receipt_and_fresh_at_decision_time(self) -> None:
        for captured_ms, reason in (
            (9, "before_receipt"),
            (10, "before_receipt"),
            (11, None),
            (20, None),
            (21, "future"),
        ):
            with self.subTest(captured_ms=captured_ms):
                self.assertEqual(self.check(replace(_READING, captured_ms=captured_ms)), reason)
        self.assertIsNone(self.check(_READING, now_ms=111))
        self.assertEqual(self.check(_READING, now_ms=112), "stale")
        self.assertEqual(self.check(_READING, after_ms=False), "invalid_time")
        self.assertEqual(self.check(_READING, now_ms=cast(int, math.nan)), "invalid_time")
        self.assertEqual(
            self.check(replace(_READING, captured_ms=True), after_ms=0), "invalid_time"
        )

    def test_pose_alone_cannot_confirm_stability_or_grasp(self) -> None:
        self.assertIsNone(self.check(_READING))
        self.assertIsNone(self.check(replace(_READING, holding=True), holding=True))
        self.assertEqual(self.check(_READING, holding=True), "holding_mismatch")
        self.assertEqual(self.check(replace(_READING, holding=True)), "holding_mismatch")
        self.assertEqual(self.check(replace(_READING, stable=False)), "unstable")
        self.assertEqual(self.check(replace(_READING, stable=cast(bool, 1))), "unstable")
        forged = replace(_READING, holding=cast(bool, 0))
        self.assertEqual(self.check(forged), "holding_mismatch")
        self.assertEqual(self.check(forged, holding=cast(bool, 0)), "holding_mismatch")

    def test_pose_failure_reaches_caller(self) -> None:
        self.assertEqual(self.check(_READING, target=Position(z=0.02)), "position_miss")
        self.assertEqual(self.check(_READING, target=Position(qy=1)), "rotation_miss")


class PoseTests(unittest.TestCase):
    def test_euclidean_distance_in_metres(self) -> None:
        self.assertIsNone(within_pose(Position(z=0.5), Position(z=0.51)))
        self.assertEqual(within_pose(Position(), Position(x=0.0100001)), "position_miss")
        self.assertEqual(within_pose(Position(), Position(x=0.008, y=0.008)), "position_miss")

    def test_rotation_is_relative_and_sign_invariant(self) -> None:
        def yaw(degrees: float) -> Position:
            half = math.radians(degrees / 2)
            return Position(qz=math.sin(half), qw=math.cos(half))

        self.assertIsNone(within_pose(yaw(135), yaw(140)))
        self.assertEqual(within_pose(yaw(135), yaw(140.0001)), "rotation_miss")
        self.assertIsNone(within_pose(Position(qx=2, qw=2), Position(qx=-3, qw=-3)))
        self.assertEqual(within_pose(Position(qw=2), Position(qx=1, qw=2)), "rotation_miss")

    def test_norm_does_not_overflow_or_underflow(self) -> None:
        for scale in (1.5e308, 5e-324):
            scaled = Position(qy=scale, qw=scale)
            self.assertIsNone(within_pose(Position(qy=1), scaled))
            self.assertEqual(within_pose(Position(), scaled), "rotation_miss")

    def test_invalid_components_in_either_pose(self) -> None:
        for invalid in (
            Position(x=math.nan),
            Position(y=math.inf),
            Position(z=10**400),
            Position(qw=0),
            Position(qx=-math.inf),
            Position(qy=math.nan),
            Position(z=False),
            Position(qw=True),
        ):
            with self.subTest(invalid=invalid):
                self.assertEqual(within_pose(Position(), invalid), "invalid_pose")
                self.assertEqual(within_pose(invalid, Position()), "invalid_pose")

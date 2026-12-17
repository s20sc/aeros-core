"""Integration tests for the public Agent, planner, ECM and fixture timeline."""

import asyncio
import json
import sqlite3
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from dataclasses import replace
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from aeros.core.planner import ReactivePlanner
from aeros.interfaces import Agent, ECMBase, PlannerABC, Position
from aeros.offline.agent import LocalCoreAgent
from aeros.offline.fixtures import GOAL, TASK, Replay, replay
from aeros.offline.plugin import Command, FixtureArm, Specialist

ACTIONS = ["approach", "grasp", "carry", "release"]


class AlternateArm(FixtureArm):
    """A second implementation checks the targets it actually receives."""

    def execute(self, command: Command) -> bool:
        target = 0.2 if command.action in ("approach", "grasp") else 0.5
        return command.target == Position(target, 0, 0.1) and super().execute(command)


class StuckClose(FixtureArm):
    def deactivate(self) -> None:
        time.sleep(5)


class BrokenPlanner(PlannerABC):
    async def plan(
        self, goal: str, observation: dict[str, Any], context: dict[str, Any]
    ) -> list[dict[str, Any]]:
        raise ValueError("fixture")


def execute(agent: Agent) -> dict[str, Any]:
    return asyncio.run(agent.run(GOAL))


class AgentTests(unittest.TestCase):
    def test_core_uses_the_public_contract_and_can_swap_the_arm(self) -> None:
        for factory in (FixtureArm, AlternateArm):
            self.assertTrue(issubclass(factory, ECMBase))
            self.assertTrue(issubclass(factory, Specialist))
            agent = LocalCoreAgent(replay("success"), factory)
            report = execute(agent)
            self.assertEqual(report["commands"], ACTIONS)
            self.assertEqual(report["acknowledged"], ACTIONS)
            self.assertEqual([x["seq"] for x in report["checks"]], [1, 2, 3, 4])
            self.assertEqual(report["status"], "verified")
            self.assertIs(report["task_success"], True)
            self.assertIsNone(report["physical_effect_ms"])
            self.assertEqual(execute(agent)["commands"], [])

    def test_no_contact_after_bad_observation(self) -> None:
        for scenario, count, reason in (
            ("grasp-miss", 1, "position_miss"),
            ("release-miss", 3, "position_miss"),
            ("release-rotated", 3, "rotation_miss"),
            ("release-stale", 3, "stale"),
            ("holding-lost", 3, "holding_mismatch"),
            ("missing-stop", 2, "unstable"),
        ):
            with self.subTest(scenario=scenario):
                report = execute(LocalCoreAgent(replay(scenario), FixtureArm))
                self.assertEqual(report["reason"], reason)
                self.assertEqual(report["commands"], ACTIONS[:count])
                self.assertEqual(report["acknowledged"], ACTIONS[:count])
                self.assertEqual(report["resource"], "unknown")
                self.assertIsNone(report["task_success"])
                if reason == "position_miss":
                    self.assertEqual(report["checks"][-1]["error_mm"], 50.0)

    def test_plugin_ack_cannot_substitute_for_sensor(self) -> None:
        report = execute(LocalCoreAgent(Replay((), None), FixtureArm))
        self.assertEqual(report["acknowledged"], ["approach"])
        self.assertEqual(report["reason"], "missing_reading")

    def test_negative_and_unknown_are_distinct(self) -> None:
        for scenario, outcome in (("result-failed", False), ("result-missing", None)):
            report = execute(LocalCoreAgent(replay(scenario), FixtureArm))
            self.assertEqual(report["acknowledged"], ACTIONS)
            self.assertIs(report["task_success"], outcome)
            self.assertEqual(report["status"], "failed_no_retry")

    def test_object_evidence_must_follow_release_and_belong_to_this_task(self) -> None:
        data = replay("success")
        result = data.result
        assert result is not None
        for bad in (
            replace(result, task_id="wrong"),
            replace(result, object_id="other"),
            replace(result, source="fixture-sensor"),
            replace(result, seq=3),
            replace(result, pose=Position(float("nan"))),
        ):
            report = execute(LocalCoreAgent(replace(data, result=bad), FixtureArm))
            self.assertIsNone(report["task_success"])
        for ms in (4099, 4100, 4101, 4150, 4151):
            with self.subTest(captured_ms=ms):
                changed = replace(data, result=replace(result, captured_ms=ms))
                report = execute(LocalCoreAgent(changed, FixtureArm))
                self.assertIs(report["task_success"], True if 4100 < ms <= 4150 else None)

    def test_earlier_object_sample_fails_if_wrist_evidence_moves_later(self) -> None:
        data = replay("success")
        opened = data.readings[-1]
        assert opened is not None
        changed = replace(data, readings=(*data.readings[:-1], replace(opened, captured_ms=4120)))
        self.assertIsNone(execute(LocalCoreAgent(changed, FixtureArm))["task_success"])

    def test_driver_fault_never_triggers_a_retry(self) -> None:
        for fault, reason in (("hang", "timeout"), ("disconnect", "disconnected")):
            core = LocalCoreAgent(replay(fault), partial(FixtureArm, fault), timeout_s=0.25)
            report = execute(core)
            self.assertEqual(report["commands"], ["approach"])
            self.assertEqual(report["acknowledged"], [])
            self.assertEqual(report["checks"], [])
            self.assertEqual(report["reason"], reason)
            self.assertIsNone(report["task_success"])
            self.assertEqual(report["resource"], "unknown")

    def test_shutdown_timeout_prevents_success(self) -> None:
        report = execute(LocalCoreAgent(replay("success"), StuckClose, timeout_s=0.25))
        self.assertEqual(report["acknowledged"], ACTIONS)
        self.assertEqual(report["reason"], "timeout")
        self.assertIsNone(report["task_success"])

    def test_planner_cannot_skip_a_gate_or_supply_a_target(self) -> None:
        for proposal in ([{"action": "release"}], [{"action": "approach", "x": 99}], []):
            planner = ReactivePlanner({GOAL: lambda *_, p=proposal: p})
            report = execute(LocalCoreAgent(replay("success"), FixtureArm, planner=planner))
            self.assertEqual(report["commands"], [])
            self.assertEqual(report["reason"], "proposal_denied")
        broken = LocalCoreAgent(replay("success"), FixtureArm, planner=BrokenPlanner())
        self.assertEqual(execute(broken)["reason"], "planner_error")

    def test_cooperative_planner_timeout_dispatches_nothing(self) -> None:
        class WaitingPlanner(PlannerABC):
            async def plan(
                self, goal: str, observation: dict[str, Any], context: dict[str, Any]
            ) -> list[dict[str, Any]]:
                await asyncio.sleep(10)
                return [{"action": "approach"}]

        core = LocalCoreAgent(replay("success"), FixtureArm, planner=WaitingPlanner())
        report = execute(core)
        self.assertEqual(report["reason"], "planner_error")
        self.assertEqual(report["commands"], [])
        self.assertIsNone(report["task_success"])

    def test_restart_after_claim_without_report_stays_blocked(self) -> None:
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "journal.sqlite"
            with closing(sqlite3.connect(path)) as db, db:
                db.execute("CREATE TABLE attempts(task TEXT PRIMARY KEY, report TEXT)")
                db.execute("INSERT INTO attempts(task) VALUES (?)", (TASK,))
            report = execute(LocalCoreAgent(replay("success"), FixtureArm, journal=path))
            self.assertEqual(report["reason"], "already_attempted")
            self.assertEqual(report["commands"], [])
            self.assertEqual(report["resource"], "unknown")
            with closing(sqlite3.connect(path)) as db:
                self.assertEqual(db.execute("SELECT * FROM attempts").fetchall(), [(TASK, None)])

    def test_invalid_goal_does_not_acquire_or_start(self) -> None:
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "journal.sqlite"
            agent = LocalCoreAgent(replay("success"), FixtureArm, journal=path)
            self.assertEqual(asyncio.run(agent.run("release now"))["status"], "blocked")
            self.assertFalse(path.exists())

    def test_restart_cannot_overwrite_failure(self) -> None:
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "journal.sqlite"
            first = execute(LocalCoreAgent(replay("grasp-miss"), FixtureArm, journal=path))
            next_try = execute(LocalCoreAgent(replay("success"), AlternateArm, journal=path))
            self.assertEqual(next_try["commands"], [])
            self.assertEqual(next_try["reason"], "already_attempted")
            with closing(sqlite3.connect(path)) as db:
                self.assertEqual(
                    json.loads(db.execute("SELECT report FROM attempts").fetchone()[0]), first
                )

    def test_concurrent_cores_only_one_claims_the_same_task(self) -> None:
        with TemporaryDirectory() as tmp, ThreadPoolExecutor(2) as pool:
            path = Path(tmp) / "journal.sqlite"
            agents = [LocalCoreAgent(replay("success"), FixtureArm, journal=path) for _ in range(2)]
            reports = list(pool.map(execute, agents))
            self.assertCountEqual([r["status"] for r in reports], ["verified", "blocked"])
            self.assertCountEqual([r["commands"] for r in reports], [ACTIONS, []])

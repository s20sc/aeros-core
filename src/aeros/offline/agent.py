"""One local core owns the task, its targets and the independent success check."""

from __future__ import annotations

import asyncio
import json
import math
import sqlite3
from collections.abc import Callable
from contextlib import closing
from pathlib import Path
from typing import Any

from aeros.core.planner import ReactivePlanner
from aeros.interfaces import Agent, PlannerABC, Position
from aeros.offline.arrival import check_arrival, within_pose
from aeros.offline.fixtures import GOAL, TASK, Placement, Replay
from aeros.offline.plugin import Command, Specialist
from aeros.offline.supervisor import SupervisionError, Supervisor

_PICK = Position(0.20, 0, 0.10)
_TRAY = Position(0.50, 0, 0.10)
# Each approved action requires a fresh witness before the next transition.
_STEPS = (
    ("approach", _PICK, False),
    ("grasp", _PICK, True),
    ("carry", _TRAY, True),
    ("release", _TRAY, False),
)


def _propose(observation: dict[str, Any], context: dict[str, Any]) -> list[dict[str, Any]]:
    if observation["holding"]:
        action = "release" if observation["at_tray"] else "carry"
    else:
        action = "grasp" if observation["at_pick"] else "approach"
    return [{"action": action}]


def _verified_placement(result: Placement | None, opened_ms: int, now_ms: int) -> bool | None:
    if (
        not isinstance(result, Placement)
        or result.task_id != TASK
        or type(result.seq) is not int
        or result.seq != 4
        or result.source != "fixture-judge"
        or result.object_id != "cube"
        or type(result.captured_ms) is not int
        or not opened_ms < result.captured_ms <= now_ms
        or now_ms - result.captured_ms > 100
    ):
        return None
    reason = within_pose(_TRAY, result.pose)
    return None if reason == "invalid_pose" else reason is None


class LocalCoreAgent(Agent):
    """Bounded, single-task example. The fixture planner only proposes action names."""

    def __init__(
        self,
        replay: Replay,
        factory: Callable[[], Specialist],
        *,
        planner: PlannerABC | None = None,
        journal: Path | None = None,
        timeout_s: float = 1.0,
    ) -> None:
        self.replay = replay
        self.factory = factory
        self.planner = planner if planner is not None else ReactivePlanner({GOAL: _propose})
        self.journal = journal
        self.timeout_s = timeout_s
        self._used = False

    async def run(self, goal: str) -> dict[str, Any]:
        report: dict[str, Any] = {
            "task_id": TASK,
            "mode": "software_fixture",
            "commands": [],
            "acknowledged": [],
            "checks": [],
            "task_success": None,
            "status": "blocked",
            "resource": "unknown",
            "physical_effect_ms": None,
        }
        if goal != GOAL or self._used:
            return dict(report, reason="invalid_goal" if goal != GOAL else "already_attempted")
        self._used = True
        # Commit ownership before starting a worker. A crash leaves a blocking record.
        path = self.journal.absolute() if self.journal is not None else ":memory:"
        with closing(sqlite3.connect(path, timeout=1)) as db:
            db.execute("CREATE TABLE IF NOT EXISTS attempts(task TEXT PRIMARY KEY, report TEXT)")
            with db:
                claim = db.execute("INSERT OR IGNORE INTO attempts(task) VALUES (?)", (TASK,))
            if claim.rowcount != 1:
                return dict(report, reason="already_attempted")
            report["status"] = "failed_no_retry"
            opened_ms: int | None = None
            try:
                with Supervisor(self.factory, timeout_s=self.timeout_s) as channel:
                    opened_ms = await self._execute(goal, channel, report)
            except SupervisionError as exc:
                report["reason"] = exc.reason
            if opened_ms is not None and "reason" not in report:
                # Defer success until the worker has also shut down cleanly.
                result = _verified_placement(
                    self.replay.result, opened_ms, len(_STEPS) * 1000 + 150
                )
                report["task_success"] = result
                if result is None:
                    report["reason"] = "result_unverified"
                else:
                    report["resource"] = "available"
                    report["status"] = "verified" if result else "failed_no_retry"
                    report["reason"] = "object_at_target" if result else "object_off_target"
            with db:
                db.execute("UPDATE attempts SET report=? WHERE task=?", (json.dumps(report), TASK))
        return report

    async def _execute(self, goal: str, channel: Supervisor, report: dict[str, Any]) -> int | None:
        observation = {"holding": False, "at_pick": False, "at_tray": False}
        for seq, (action, target, holding) in enumerate(_STEPS, start=1):
            try:
                async with asyncio.timeout(1.0):
                    proposal = await self.planner.plan(goal, observation.copy(), {"task_id": TASK})
            except Exception:
                report["reason"] = "planner_error"
                return None
            if proposal != [{"action": action}]:
                report["reason"] = "proposal_denied"
                return None
            report["commands"].append(action)
            channel.execute(Command(action, target))
            report["acknowledged"].append(action)
            sample = self.replay.readings[seq - 1] if len(self.replay.readings) >= seq else None
            receipt_ms = 1000 * seq
            reason = check_arrival(
                sample,
                task_id=TASK,
                seq=seq,
                target=target,
                after_ms=receipt_ms,
                now_ms=receipt_ms + 150,
                holding=holding,
            )
            check: dict[str, Any] = {"after": action, "seq": seq, "decision": reason or "pass"}
            if sample is not None and reason in (None, "position_miss"):
                check["captured_ms"] = sample.captured_ms
                p = sample.pose
                distance = math.dist((p.x, p.y, p.z), (target.x, target.y, target.z))
                check["error_mm"] = (
                    round(1000 * distance, 6) if math.isfinite(1000 * distance) else None
                )
            report["checks"].append(check)
            if reason is not None or sample is None:
                report["reason"] = reason or "missing_reading"
                return None
            if action == "release":
                return sample.captured_ms
            observation = {"holding": sample.holding, "at_pick": seq == 1, "at_tray": seq == 3}
        raise RuntimeError("Missing release step")

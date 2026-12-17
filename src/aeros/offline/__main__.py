"""Run an offline scenario with a deterministic local planner and fake arm."""

import argparse
import asyncio
import json
import sqlite3
from functools import partial
from pathlib import Path

from aeros.offline.agent import LocalCoreAgent
from aeros.offline.fixtures import GOAL, SCENARIOS, replay
from aeros.offline.plugin import FixtureArm


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scenario", choices=SCENARIOS, nargs="?", default="success")
    parser.add_argument("--journal", type=Path, help="Use a persistent single-attempt SQLite file")
    args = parser.parse_args()
    core = LocalCoreAgent(
        replay(args.scenario), partial(FixtureArm, args.scenario), journal=args.journal
    )
    try:
        report = asyncio.run(core.run(GOAL))
    except sqlite3.Error:
        parser.exit(2, "Journal unavailable. Check ownership before running again.\n")
    print(json.dumps(report, indent=2, allow_nan=False))
    return 0 if report["task_success"] is True else 1


if __name__ == "__main__":
    raise SystemExit(main())

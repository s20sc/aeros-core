"""AEROS CLI entry point."""

from __future__ import annotations

import argparse
import asyncio
import logging
import signal
import sys
from pathlib import Path
from typing import Any

import yaml

from aeros.config import load_settings
from aeros.core.agent import AsyncAgent
from aeros.core.planner import ReactivePlanner
from aeros.interfaces import Robot
from aeros.runtime.robot import MockRobot
from aeros.runtime.world_state import WorldStateStore

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

SUPPORTED_BACKENDS = ("mock", "ros2", "real")


def _load_robot_config(config_path: str) -> Any:
    """Load a RealRobotConfig from a YAML file.

    Returns a RealRobotConfig populated from the top-level fields in the YAML.
    Extra keys (ros2, waypoints) are silently ignored.
    """
    from aeros.runtime.real_robot import RealRobotConfig, RealRobotTopics

    raw: dict[str, Any] = yaml.safe_load(Path(config_path).read_text())

    # Extract nested ros2 topics if present
    topics_data: dict[str, Any] = raw.pop("ros2", {})
    # Remove keys not in RealRobotConfig (e.g. waypoints)
    raw.pop("waypoints", None)

    # Remove extra arm-specific keys not in RealRobotTopics
    known_topic_fields = {f.name for f in RealRobotTopics.__dataclass_fields__.values()}
    filtered_topics = {k: v for k, v in topics_data.items() if k in known_topic_fields}
    topics = RealRobotTopics(**filtered_topics) if filtered_topics else RealRobotTopics()

    known_config_fields = set(RealRobotConfig.__dataclass_fields__)
    filtered_raw = {k: v for k, v in raw.items() if k in known_config_fields}

    return RealRobotConfig(topics=topics, **filtered_raw)


def _create_robot(backend: str, config_path: str | None = None) -> Robot:
    """Create a robot instance for the given backend.

    Parameters
    ----------
    backend:
        One of ``mock``, ``ros2``, or ``real``.
    config_path:
        Path to a YAML robot config file.  Only used for the ``real`` backend.
    """
    if backend == "mock":
        return MockRobot()
    if backend == "ros2":
        try:
            from aeros.runtime.ros2_robot import ROS2Robot
        except ImportError as exc:
            raise SystemExit(
                "ROS 2 backend requires rclpy. Install with: pip install aeros[ros]"
            ) from exc
        robot = ROS2Robot()
        robot.start()
        return robot
    if backend == "real":
        from aeros.runtime.real_robot import RealRobot, RealRobotConfig

        cfg: RealRobotConfig = _load_robot_config(config_path) if config_path else RealRobotConfig()
        robot_real = RealRobot(cfg)
        robot_real.start()
        return robot_real
    raise SystemExit(f"Unknown robot backend: {backend!r}. Supported: {SUPPORTED_BACKENDS}")


def _make_demo_skills(
    world_state: WorldStateStore,
) -> dict[str, Any]:
    """Build a minimal keyword-to-skill map so common goals terminate with success.

    Each skill sets ``goal_achieved`` in world state, which ``_goal_achieved``
    checks after every turn, so the agent exits cleanly instead of exhausting
    max_turns.
    """

    def _done_observe(obs: dict[str, Any], ctx: dict[str, Any]) -> list[dict[str, Any]]:
        world_state.update("goal_achieved", True)
        return [{"type": "observe"}]

    def _done_move(obs: dict[str, Any], ctx: dict[str, Any]) -> list[dict[str, Any]]:
        world_state.update("goal_achieved", True)
        return [{"type": "move", "target": {"x": 1.0, "y": 0.0, "z": 0.0}}]

    def _done_grasp(obs: dict[str, Any], ctx: dict[str, Any]) -> list[dict[str, Any]]:
        world_state.update("goal_achieved", True)
        return [{"type": "grasp", "target": "object"}]

    return {
        "dumpling": _done_observe,
        "cook": _done_observe,
        "make": _done_observe,
        "move": _done_move,
        "go": _done_move,
        "navigate": _done_move,
        "pick": _done_grasp,
        "place": _done_grasp,
        "clean": _done_observe,
        "grasp": _done_grasp,
    }


async def _run_agent(goal: str, robot: Robot, max_turns: int) -> dict[str, Any]:
    """Create and run an AEROS agent, handling Ctrl+C gracefully."""
    world_state = WorldStateStore()
    planner = ReactivePlanner(skill_library=_make_demo_skills(world_state))
    agent = AsyncAgent(
        planner=planner,
        robot=robot,
        world_state=world_state,
        max_turns=max_turns,
    )

    loop = asyncio.get_running_loop()
    loop.add_signal_handler(signal.SIGINT, lambda: asyncio.ensure_future(agent.shutdown()))

    return await agent.run(goal)


def _register_mcp_stub(subparsers: argparse._SubParsersAction[Any]) -> None:
    parser = subparsers.add_parser(
        "mcp",
        help="MCP server (requires: pip install aeros[mcp])",
    )
    parser.add_argument("verb", nargs="?")
    parser.add_argument("rest", nargs=argparse.REMAINDER)

    def _print_install_hint(_args: argparse.Namespace) -> int:
        sys.stderr.write(
            "aeros mcp: the [mcp] extra is not installed.\n"
            "Install it with: pip install 'aeros[mcp]'\n"
        )
        return 2

    parser.set_defaults(func=_print_install_hint)


def main() -> None:
    parser = argparse.ArgumentParser(description="AEROS — Agent Execution Runtime")
    subparsers = parser.add_subparsers(dest="command")

    # Register ECM lifecycle sub-commands.
    from aeros.cli.ecm import register_ecm_commands

    register_ecm_commands(subparsers)

    # Register migration sub-commands (migration layer 3).
    from aeros.cli.migrate import register_migrate_commands

    register_migrate_commands(subparsers)

    # Register operator review CLIs.
    from aeros.cli.agent import register_agent_commands

    register_agent_commands(subparsers)

    # MCP server CLI is in the [mcp] extra. Keep `aeros --help` working
    # for `pip install aeros` (no extras) by registering a stub when the
    # SDK is missing.
    try:
        from aeros.cli.mcp import register_mcp_commands

        register_mcp_commands(subparsers)
    except ImportError:
        _register_mcp_stub(subparsers)

    # Register first-run workspace scaffold CLI.
    from aeros.cli.init import register_init_commands

    register_init_commands(subparsers)

    # Legacy agent run command (backwards-compatible).
    run_parser = subparsers.add_parser("run", help="Run the AEROS agent with a goal")
    run_parser.add_argument("goal", help="Task goal for the agent")
    run_parser.add_argument(
        "--robot",
        default="mock",
        choices=SUPPORTED_BACKENDS,
        help="Robot backend (default: mock)",
    )
    run_parser.add_argument(
        "--config",
        default=None,
        metavar="FILE",
        help="Path to robot config YAML (used with --robot real)",
    )
    run_parser.add_argument("--max-turns", type=int, default=20)

    # Also keep the top-level 'goal' positional for direct invocation.
    parser.add_argument("goal", nargs="?", help="Task goal for the agent (legacy positional)")
    parser.add_argument(
        "--robot",
        default="mock",
        choices=SUPPORTED_BACKENDS,
        help="Robot backend (default: mock)",
    )
    parser.add_argument(
        "--config",
        default=None,
        metavar="FILE",
        help="Path to robot config YAML (used with --robot real)",
    )
    parser.add_argument("--max-turns", type=int, default=20)

    args = parser.parse_args()

    if args.command == "ecm":
        # ECM subcommands (package / install / list / inspect) all attach a
        # `.func` to args via set_defaults(func=...). The `required=True` on
        # the sub-subparser guarantees we always have one.
        rc = args.func(args)
        if rc:
            sys.exit(rc)
        return

    if args.command == "migrate":
        rc = args.func(args)
        if rc:
            sys.exit(rc)
        return

    if args.command == "agent":
        rc = args.func(args)
        if rc:
            sys.exit(rc)
        return

    if args.command == "mcp":
        rc = args.func(args)
        if rc:
            sys.exit(rc)
        return

    if args.command == "init":
        rc = args.func(args)
        if rc:
            sys.exit(rc)
        return

    # Fall back to agent run when a goal is provided directly.
    goal = getattr(args, "goal", None)
    if not goal:
        parser.print_help()
        return

    _ = load_settings()
    robot = _create_robot(args.robot, getattr(args, "config", None))
    result = asyncio.run(_run_agent(goal, robot, args.max_turns))
    logger.info("Result: %s", result)


if __name__ == "__main__":
    main()

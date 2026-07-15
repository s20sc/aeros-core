"""``aeros init`` — first-run workspace scaffold + bridge probe.

Light-touch onboarding command for new operators:

1. Ensure ``~/.aeros/`` exists (key directory + episodic db path).
2. Probe the configured bridge URL and report status.
3. Print copy-pasteable next steps (start MCP server, verify, list tools).

Deliberately does NOT auto-start the bridge or the MCP server — the
the design mandates the operator invoke them explicitly so the wedge is
visible. The hint output is the operator's contract with the rest of
v0.12.0 (cold-install → init → mcp serve).

The bridge probe uses ``httpx`` directly (a base dependency) rather than
``aeros.mcp.bridge_client`` so a barebones ``pip install aeros`` (without
the ``[mcp]`` extra) can still run ``aeros init`` against an existing
bridge.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Any

import httpx

DEFAULT_BRIDGE_URL = "http://127.0.0.1:8000"
DEFAULT_WORKSPACE_DIR = Path("~/.aeros").expanduser()
_PROBE_TIMEOUT_S = 2.0


def register_init_commands(subparsers: argparse._SubParsersAction[Any]) -> None:
    """Wire ``aeros init`` into the parent argparse instance."""
    parser = subparsers.add_parser(
        "init",
        help="Scaffold ~/.aeros, probe the bridge, and print the MCP next steps.",
        description=(
            "Initialise the local AEROS workspace at ~/.aeros (key store + "
            "episodic db path), probe the configured bridge, and print the "
            "exact commands to start the MCP server. Idempotent — running "
            "twice is safe and reports 'already initialised'. Pass "
            "--minimal to skip the workspace scaffold (use this when you "
            "only need the bridge probe + next-step hints, e.g. on a "
            "shared host where ~/.aeros is provisioned by config "
            "management). Does NOT auto-start the bridge or the MCP "
            "server — those are explicit operator actions."
        ),
    )
    parser.add_argument(
        "--workspace",
        default=str(DEFAULT_WORKSPACE_DIR),
        help=f"Workspace directory (default: {DEFAULT_WORKSPACE_DIR}).",
    )
    parser.add_argument(
        "--bridge-url",
        default=os.environ.get("AEROS_BRIDGE_URL", DEFAULT_BRIDGE_URL),
        help=(
            f"Bridge URL probed for readiness (default: $AEROS_BRIDGE_URL or {DEFAULT_BRIDGE_URL})."
        ),
    )
    parser.add_argument(
        "--minimal",
        action="store_true",
        help=(
            "Skip the ~/.aeros workspace scaffold; only probe the bridge "
            "and print the next-step hints."
        ),
    )
    parser.set_defaults(func=_cmd_init)


def _cmd_init(args: argparse.Namespace) -> int:
    workspace = Path(args.workspace).expanduser()
    minimal = getattr(args, "minimal", False)

    if minimal:
        print(f"aeros init: --minimal — skipping workspace scaffold at {workspace}")
    else:
        already = workspace.is_dir() and (workspace / "keys").is_dir()
        workspace.mkdir(parents=True, exist_ok=True)
        (workspace / "keys").mkdir(exist_ok=True)
        if already:
            print(f"aeros init: workspace already initialised at {workspace}")
        else:
            print(f"aeros init: workspace created at {workspace}")

    bridge_status, bridge_err = _probe_bridge(args.bridge_url)
    if bridge_status is None:
        print(
            f"aeros init: bridge at {args.bridge_url} is NOT reachable\n"
            f"            ({bridge_err}).\n"
            "  Start one with any of these:\n"
            f"    aeros mcp serve --transport http   # if you only need the MCP server\n"
            "    uvicorn bridge.app.main:app --host 127.0.0.1 --port 8000   # source checkout\n"
            "    make bridge-up                                             # systemd-user, source checkout\n"
            "  Then re-run: aeros init"
        )
    else:
        identity = bridge_status.get("identity_hash")
        backend = bridge_status.get("backend")
        print(f"aeros init: bridge reachable — identity_hash={identity!r} backend={backend!r}")

    # The next-step banner is the operator contract — even if the
    # bridge probe failed, surface the MCP-server hint so the user
    # knows what to do after fixing the bridge.
    print()
    print("aeros init: next steps")
    print("  1. Start MCP server:  aeros mcp serve")
    print("  2. Verify readiness:  aeros mcp ping")
    print("  3. List tool surface: aeros mcp tools list")
    return 0


def _probe_bridge(url: str) -> tuple[dict[str, Any] | None, str | None]:
    """Best-effort sync probe of ``GET /api/agent/identity``.

    Returns ``(payload, None)`` on success or ``(None, reason)`` on any
    failure. The reason string is suitable for direct display.
    """
    endpoint = f"{url.rstrip('/')}/api/agent/identity"
    try:
        resp = httpx.get(endpoint, timeout=_PROBE_TIMEOUT_S)
        resp.raise_for_status()
        return resp.json(), None
    except httpx.ConnectError:
        return None, "connection refused — bridge not running"
    except httpx.TimeoutException:
        return None, f"timeout after {_PROBE_TIMEOUT_S}s"
    except httpx.HTTPStatusError as exc:
        return None, f"HTTP {exc.response.status_code} from {endpoint}"
    except Exception as exc:  # noqa: BLE001 — probe failure ≠ init failure
        return None, f"{type(exc).__name__}: {exc}"


__all__ = ["register_init_commands"]

"""``aeros mcp`` CLI.

Three subcommands:

    * ``aeros mcp serve`` — boot the MCP server.
      Default transport: stdio. ``--transport http`` starts the
      streamable-http preview transport on ``--host``/``--port``.
      Refuses to bind a non-localhost interface without ``--token``
      (the admission gate against flooding and unauthenticated
      remote clients).

    * ``aeros mcp tools list`` — print the v1 tool surface
      (``DEFAULT_TOOLS``) so an operator can sanity-check the build.

    * ``aeros mcp ping`` — synchronous probe of the bridge
      ``/api/agent/identity`` endpoint and a ``list_tools`` round-trip
      against the in-process server. Used by ``smoke-mcp`` in CI.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import sys
from typing import Any

from aeros.mcp.bridge_client import DEFAULT_BRIDGE_URL, HttpBridgeTransport
from aeros.mcp.server import (
    HttpTransportConfig,
    _is_localhost_bind,
    build_server,
)

logger = logging.getLogger(__name__)

_DEFAULT_HTTP_PORT = 8421


def register_mcp_commands(subparsers: argparse._SubParsersAction[Any]) -> None:
    """Wire ``aeros mcp <verb>`` into the parent argparse instance."""
    parser = subparsers.add_parser(
        "mcp",
        help="Run the AEROS MCP server / inspect its tool surface",
        description=(
            "Model Context Protocol surface for AEROS. v0.12.0 ships "
            "stdio (default) and streamable-http (preview). See RFC "
            "."
        ),
    )
    sub = parser.add_subparsers(dest="mcp_verb", required=True)

    serve = sub.add_parser(
        "serve",
        help=(
            "Boot the MCP server. PREVIEW: streamable-http transport. "
            "Non-localhost binds require --token."
        ),
    )
    serve.add_argument(
        "--transport",
        choices=("stdio", "http"),
        default="stdio",
        help="Transport (default: stdio).",
    )
    serve.add_argument(
        "--host",
        default="127.0.0.1",
        help="Bind host for --transport http (default: 127.0.0.1).",
    )
    serve.add_argument(
        "--port",
        type=int,
        default=_DEFAULT_HTTP_PORT,
        help=f"Bind port for --transport http (default: {_DEFAULT_HTTP_PORT}).",
    )
    serve.add_argument(
        "--token",
        default=None,
        help=(
            "Required when --host resolves to a non-localhost interface. "
            "Read by the streamable-http transport."
        ),
    )
    serve.add_argument(
        "--bridge-url",
        default=os.environ.get("AEROS_BRIDGE_URL", DEFAULT_BRIDGE_URL),
        help=(f"Bridge URL (default: $AEROS_BRIDGE_URL or {DEFAULT_BRIDGE_URL})."),
    )
    serve.add_argument(
        "--no-capability-refresh",
        action="store_true",
        help=(
            "Skip the boot-time GET /api/capabilities refresh. Useful "
            "for offline smoke tests; production deployments should "
            "leave this off so the perception whitelist is populated."
        ),
    )
    serve.set_defaults(func=_cmd_serve)

    tools = sub.add_parser("tools", help="Inspect the v1 tool surface")
    tools_sub = tools.add_subparsers(dest="tools_verb", required=True)
    tools_list = tools_sub.add_parser("list", help="Print the v1 tool names")
    tools_list.set_defaults(func=_cmd_tools_list)

    ping = sub.add_parser(
        "ping",
        help=(
            "Probe the bridge + the MCP server tool registry. Exits 0 "
            "on success; non-zero on failure (used by smoke-mcp in CI)."
        ),
    )
    ping.add_argument(
        "--bridge-url",
        default=os.environ.get("AEROS_BRIDGE_URL", DEFAULT_BRIDGE_URL),
    )
    ping.set_defaults(func=_cmd_ping)


# ----------------------------- handlers ----------------------------- #


def _cmd_serve(args: argparse.Namespace) -> int:
    """``aeros mcp serve`` entrypoint."""
    if args.transport == "http":
        if not _is_localhost_bind(args.host) and not args.token:
            sys.stderr.write(
                f"aeros mcp serve: refusing to bind {args.host!r} without --token "
                "(the streamable-http preview requires a token on "
                "non-localhost interfaces). Pass --token <secret> or use "
                "--host 127.0.0.1.\n"
            )
            return 2

    logging.basicConfig(
        level=os.environ.get("AEROS_MCP_LOG_LEVEL", "WARNING"),
        stream=sys.stderr,
        format="%(asctime)s [aeros-mcp] %(levelname)s %(message)s",
    )

    server = build_server(bridge_url=args.bridge_url)

    if not args.no_capability_refresh:
        try:
            asyncio.run(server.refresh_capabilities())
        except Exception as exc:  # noqa: BLE001 — best-effort
            sys.stderr.write(
                f"aeros mcp serve: capability refresh failed ({exc}); "
                "perception whitelist will be empty.\n"
            )

    if args.transport == "stdio":
        server.run_stdio()
        return 0

    config = HttpTransportConfig(host=args.host, port=args.port, token=args.token)
    sys.stderr.write(f"aeros mcp serve: streamable-http (PREVIEW) on {config.host}:{config.port}\n")
    server.run_http(config)
    return 0


def _cmd_tools_list(args: argparse.Namespace) -> int:
    """Print the v1 tool surface with 1-line descriptions."""
    server = build_server()
    for tool in sorted(server.mcp._tool_manager.list_tools(), key=lambda t: t.name):
        desc = (tool.description or "").split("\n")[0].strip()
        print(f"{tool.name:28} — {desc}")
    return 0


def _cmd_ping(args: argparse.Namespace) -> int:
    """Round-trip the bridge + the in-process MCP tool registry."""

    async def _ping() -> dict[str, Any]:
        transport = HttpBridgeTransport(args.bridge_url)
        try:
            return await transport.get("/api/agent/identity")
        finally:
            await transport.aclose()

    try:
        payload = asyncio.run(_ping())
    except Exception as exc:  # noqa: BLE001
        sys.stderr.write(f"aeros mcp ping: bridge unreachable: {exc}\n")
        return 1

    server = build_server(bridge_url=args.bridge_url)
    tools = sorted(t.name for t in server.mcp._tool_manager.list_tools())

    print(
        json.dumps(
            {
                "bridge_identity_hash": payload.get("identity_hash"),
                "bridge_backend": payload.get("backend"),
                "tools": tools,
            },
            indent=2,
        )
    )
    return 0


__all__ = ["register_mcp_commands"]

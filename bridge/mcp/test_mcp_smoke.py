"""Smoke test for the AEROS MCP server.

Spawns `python -m bridge.mcp.aeros_mcp_server` as a subprocess and drives it
with a minimal MCP JSON-RPC handshake (initialize → tools/list → tools/call).
Asserts the tools/list reports both registered tools and that aeros_request
proxies through to the bridge end-to-end.

Run while a bridge is up on localhost:8000:

    .venv/bin/uvicorn bridge.app.main:app --port 8000   # other terminal
    .venv/bin/python -m bridge.mcp.test_mcp_smoke
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[2]


async def _read_message(stream: asyncio.StreamReader) -> dict[str, Any]:
    """Read one JSON-RPC line-delimited message from the MCP server's stdout."""
    line = await stream.readline()
    if not line:
        raise RuntimeError("MCP server closed stdout before responding")
    return json.loads(line.decode("utf-8"))


async def _send_request(
    proc: asyncio.subprocess.Process,
    method: str,
    params: dict[str, Any] | None = None,
    *,
    msg_id: int,
) -> dict[str, Any]:
    """Send a JSON-RPC request and wait for the matching response."""
    payload = {"jsonrpc": "2.0", "id": msg_id, "method": method}
    if params is not None:
        payload["params"] = params
    assert proc.stdin is not None
    proc.stdin.write(json.dumps(payload).encode("utf-8") + b"\n")
    await proc.stdin.drain()

    while True:
        assert proc.stdout is not None
        msg = await _read_message(proc.stdout)
        if msg.get("id") == msg_id:
            if "error" in msg:
                raise RuntimeError(f"MCP error for {method}: {msg['error']}")
            return msg.get("result", {})
        # Skip notifications and unrelated messages.


async def _send_notification(
    proc: asyncio.subprocess.Process, method: str, params: dict[str, Any] | None = None
) -> None:
    payload = {"jsonrpc": "2.0", "method": method}
    if params is not None:
        payload["params"] = params
    assert proc.stdin is not None
    proc.stdin.write(json.dumps(payload).encode("utf-8") + b"\n")
    await proc.stdin.drain()


async def main() -> int:
    env = os.environ.copy()
    # Make sure the spawned Python can import bridge.mcp.aeros_mcp_server.
    env["PYTHONPATH"] = str(REPO_ROOT)
    env.setdefault("AEROS_MCP_LOG_LEVEL", "WARNING")

    proc = await asyncio.create_subprocess_exec(
        sys.executable,
        "-m",
        "bridge.mcp.aeros_mcp_server",
        cwd=str(REPO_ROOT),
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
        env=env,
    )

    try:
        # 1. initialize
        init_result = await _send_request(
            proc,
            "initialize",
            params={
                "protocolVersion": "2024-11-05",
                "capabilities": {},
                "clientInfo": {"name": "aeros-mcp-smoke", "version": "0.1"},
            },
            msg_id=1,
        )
        server_name = init_result.get("serverInfo", {}).get("name")
        assert server_name == "aeros", f"unexpected serverInfo: {init_result.get('serverInfo')}"
        print(f"✓ initialize → server={server_name}")

        # 2. notify initialized
        await _send_notification(proc, "notifications/initialized")

        # 3. tools/list
        tools_result = await _send_request(proc, "tools/list", msg_id=2)
        tool_names = sorted(tool["name"] for tool in tools_result.get("tools", []))
        expected_tools = sorted([
            "aeros_request",
            "aeros_quick_command",
            "aeros_query_identity",
            "aeros_query_persona",
            "aeros_query_evolution",
            "aeros_upgrade_capability",
            "aeros_get_trace",
            "aeros_approve_review",
            "aeros_list_capabilities",
        ])
        assert tool_names == expected_tools, f"got: {tool_names}"
        print(f"✓ tools/list → {tool_names}")

        # 4. tools/call → aeros_request (full path through the bridge)
        call_result = await _send_request(
            proc,
            "tools/call",
            params={
                "name": "aeros_request",
                "arguments": {
                    "goal": "Pick up the red cup",
                    "skills": [
                        {
                            "skill_id": "perception.locate_object",
                            "ecm_id": "perception.object_detect",
                            "parameters": {"target": "red_cup"},
                            "risk_level": "medium",
                        },
                        {
                            "skill_id": "manipulation.grasp",
                            "ecm_id": "manip.grasp_basic",
                            "parameters": {"object": "red_cup"},
                            "risk_level": "medium",
                            "max_force_n": 5.0,
                        },
                    ],
                    "world_state": {"object": "red_cup", "target": "tray"},
                },
            },
            msg_id=3,
        )
        contents = call_result.get("content") or []
        assert contents, "tools/call returned no content"
        text = contents[0].get("text", "")
        assert "AEROS verdict: **EXECUTE**" in text, "expected EXECUTE verdict in output"
        assert "Audit trace" in text, "expected audit trace section"
        print("✓ tools/call aeros_request → verdict EXECUTE")

        print("\nrendered output preview:")
        print("─" * 72)
        print(text)
        print("─" * 72)

        return 0
    finally:
        proc.stdin.close() if proc.stdin else None
        try:
            await asyncio.wait_for(proc.wait(), timeout=5)
        except asyncio.TimeoutError:
            proc.kill()
            await proc.wait()


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))

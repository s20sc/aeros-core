"""Bridge transport for the AEROS MCP server.

The MCP server is a sibling process of the bridge; the HTTP boundary is
a hard wall in the AEROS design. Tools never import any
bridge-internal persistent-agent / identity type — they talk to the
bridge only through ``BridgeTransport``.

``BridgeTransport`` is a Protocol so a future ``InProcessBridgeTransport``
can be added (a deliberate future-proof seam) without touching tool code.
The shipped implementation is ``HttpBridgeTransport`` (httpx async).
"""

from __future__ import annotations

from typing import Any, Protocol, runtime_checkable

import httpx

from aeros.mcp.errors import McpProtocolError, transient_bridge

DEFAULT_BRIDGE_URL = "http://127.0.0.1:8000"
DEFAULT_TIMEOUT_S = 30.0


@runtime_checkable
class BridgeTransport(Protocol):
    """Minimal async surface the MCP tools depend on.

    Each method raises ``McpProtocolError`` on infrastructure failures
    (connect, timeout, 5xx). 4xx is returned as a raw response dict so
    tool code can map it to a governance_denied envelope where that is
    the right read.
    """

    async def get(self, path: str, *, params: dict[str, Any] | None = None) -> dict[str, Any]: ...

    async def post(self, path: str, body: dict[str, Any]) -> dict[str, Any]: ...

    async def aclose(self) -> None: ...


class HttpBridgeTransport:
    """httpx-backed ``BridgeTransport`` (v1 shipped implementation)."""

    def __init__(
        self,
        bridge_url: str = DEFAULT_BRIDGE_URL,
        *,
        timeout_s: float = DEFAULT_TIMEOUT_S,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self._bridge_url = bridge_url.rstrip("/")
        self._timeout_s = timeout_s
        # The connection pool stays open for the lifetime of the MCP
        # server; bridge calls happen on every tool invocation, so
        # per-call AsyncClient construction is wasteful.
        self._client = client or httpx.AsyncClient(timeout=timeout_s)
        self._owns_client = client is None

    @property
    def bridge_url(self) -> str:
        return self._bridge_url

    async def get(
        self,
        path: str,
        *,
        params: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        url = self._bridge_url + path
        try:
            resp = await self._client.get(url, params=params)
        except httpx.ConnectError as exc:
            raise transient_bridge(
                f"could not connect to bridge at {self._bridge_url}: {exc}",
            ) from exc
        except httpx.TimeoutException as exc:
            raise transient_bridge(
                f"bridge timed out after {self._timeout_s:.1f}s: {exc}",
            ) from exc
        return self._handle_response(resp)

    async def post(self, path: str, body: dict[str, Any]) -> dict[str, Any]:
        url = self._bridge_url + path
        try:
            resp = await self._client.post(url, json=body)
        except httpx.ConnectError as exc:
            raise transient_bridge(
                f"could not connect to bridge at {self._bridge_url}: {exc}",
            ) from exc
        except httpx.TimeoutException as exc:
            raise transient_bridge(
                f"bridge timed out after {self._timeout_s:.1f}s: {exc}",
            ) from exc
        return self._handle_response(resp)

    def _handle_response(self, resp: httpx.Response) -> dict[str, Any]:
        if resp.status_code >= 500:
            raise transient_bridge(
                f"bridge returned HTTP {resp.status_code}: {resp.text[:200]}",
                status_code=resp.status_code,
            )
        # 4xx is left to the caller — tool code maps it to
        # governance_denied / capability_not_found where applicable.
        try:
            payload = resp.json()
        except ValueError as exc:
            raise transient_bridge(
                f"bridge returned non-JSON body (status {resp.status_code}): {resp.text[:100]}",
                status_code=resp.status_code,
            ) from exc
        if not isinstance(payload, dict):
            # The audit endpoint returns a list at the top level — wrap
            # so the contract stays "dict[str, Any]" everywhere.
            payload = {"_aeros_mcp_envelope": payload}
        if resp.status_code >= 400:
            payload = {**payload, "_aeros_http_status": resp.status_code}
        return payload

    async def aclose(self) -> None:
        if self._owns_client:
            await self._client.aclose()


__all__ = [
    "BridgeTransport",
    "DEFAULT_BRIDGE_URL",
    "DEFAULT_TIMEOUT_S",
    "HttpBridgeTransport",
    "McpProtocolError",
]

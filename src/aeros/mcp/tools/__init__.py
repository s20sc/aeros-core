"""MCP tool registry.

The v1 tool surface:

    * ``aeros_perception_locate``      (perception.py)
    * ``aeros_navigation_move_to``     (navigation.py)
    * ``aeros_manipulation_grasp``     (manipulation.py)
    * ``aeros_manipulation_place``     (manipulation.py)
    * ``aeros_governance_status``      (governance.py)
    * ``aeros_audit_chain_query``      (audit.py)
    * ``aeros_identity_hash``          (identity.py)

Tools are registered into the FastMCP instance via ``register_tools``
(below). Each tool module exposes a ``register(server)`` function that
attaches its callable(s) under the convention ``aeros_<family>_<action>``.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from aeros.mcp.server import AerosMcpServer


_REGISTRARS: list[Callable[[AerosMcpServer], None]] = []


def add_registrar(fn: Callable[[AerosMcpServer], None]) -> None:
    """Append a tool registrar (called from tool modules at import time)."""
    _REGISTRARS.append(fn)


def register_tools(server: AerosMcpServer) -> None:
    """Attach every registered tool to ``server.mcp``.

    Each tool module imports this function only at registration time
    (avoiding import-order cycles with FastMCP). The tool
    modules append their registrar via :func:`add_registrar` at import
    time; this function dispatches them all against ``server``.
    """
    # Import tool modules lazily here so the ``add_registrar`` calls
    # fire only once (idempotent: registrars are appended, but FastMCP
    # tool registration is overwrite-by-name so re-running is safe).
    from aeros.mcp.tools import audit as _audit  # noqa: F401
    from aeros.mcp.tools import governance as _gov  # noqa: F401
    from aeros.mcp.tools import identity as _id  # noqa: F401
    from aeros.mcp.tools import manipulation as _man  # noqa: F401
    from aeros.mcp.tools import navigation as _nav  # noqa: F401
    from aeros.mcp.tools import perception as _per  # noqa: F401

    for registrar in _REGISTRARS:
        registrar(server)


# v1 tool surface — the full 7-tool list.
DEFAULT_TOOLS: tuple[str, ...] = (
    "aeros_perception_locate",
    "aeros_navigation_move_to",
    "aeros_manipulation_grasp",
    "aeros_manipulation_place",
    "aeros_governance_status",
    "aeros_audit_chain_query",
    "aeros_identity_hash",
)


__all__ = ["DEFAULT_TOOLS", "add_registrar", "register_tools"]

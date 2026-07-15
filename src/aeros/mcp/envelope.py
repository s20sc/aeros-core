"""Unified ToolResult envelope.

Every MCP tool returns the same shape:

    {
      "status": "executed" | "governance_denied" | "modified",
      "data": { ... },              # absent when status != executed
      "explanation": "...",         # required when status != executed
      "alternative_hints": [...],   # optional
    }

The split between business outcomes (this envelope) and infrastructure
failures (protocol errors in errors.py) is load-bearing — a
governance veto must never look like an infrastructure failure to the
LLM client, or the client cannot re-plan correctly.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

ToolStatus = Literal["executed", "governance_denied", "modified"]


@dataclass(frozen=True)
class ToolResult:
    """Envelope shared by every MCP tool."""

    status: ToolStatus
    data: dict[str, Any] | None = None
    explanation: str = ""
    alternative_hints: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        if self.status != "executed" and not self.explanation:
            raise ValueError(
                f"explanation is required when status={self.status!r}; got empty string"
            )

    def to_dict(self) -> dict[str, Any]:
        """Render the envelope as plain JSON the FastMCP layer can serialise.

        ``data`` is omitted (rather than emitted as null) when ``status``
        is not ``executed`` so the wire shape matches the RFC examples
        verbatim. ``alternative_hints`` is omitted when empty for the
        same reason.
        """
        out: dict[str, Any] = {"status": self.status}
        if self.status == "executed":
            out["data"] = self.data if self.data is not None else {}
        if self.explanation:
            out["explanation"] = self.explanation
        if self.alternative_hints:
            out["alternative_hints"] = list(self.alternative_hints)
        return out


def executed(data: dict[str, Any]) -> ToolResult:
    """Shortcut for the happy path."""
    return ToolResult(status="executed", data=data)


def governance_denied(
    explanation: str,
    *,
    alternative_hints: list[str] | None = None,
) -> ToolResult:
    """Shortcut for the governance-veto path.

    ``alternative_hints`` lets the LLM client re-plan without scraping
    the explanation — e.g. a stale object handle returns
    ``["re-run aeros_perception_locate"]``.
    """
    return ToolResult(
        status="governance_denied",
        explanation=explanation,
        alternative_hints=list(alternative_hints or []),
    )


def modified(
    explanation: str,
    data: dict[str, Any] | None = None,
) -> ToolResult:
    """Shortcut for the modified-by-governance path.

    The bridge accepted the intent but clamped a parameter; ``data``
    carries the post-clamp outcome so the LLM client can confirm.
    """
    return ToolResult(
        status="modified",
        data=data,
        explanation=explanation,
    )


__all__ = [
    "ToolResult",
    "ToolStatus",
    "executed",
    "governance_denied",
    "modified",
]

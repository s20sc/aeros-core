"""Shared helpers for MCP tool modules.

Centralises the small bits every tool needs:

* Mapping a bridge ``/api/intent`` response onto the unified envelope.
* Drilling into ``execution_result.skill_outputs`` to pull a single
  capability's structured dict.
* A guard that converts a 4xx envelope into a ``governance_denied``
  result with a stable explanation.
"""

from __future__ import annotations

from typing import Any

from aeros.mcp.envelope import ToolResult, executed, governance_denied, modified

_VERDICT_EXECUTE = "execute"
_VERDICT_EXECUTE_MODIFIED = "execute_modified"
_VERDICT_DENY = "deny"
_VERDICT_REVIEW = "require_human_review"


def skill_output(response: dict[str, Any], capability: str) -> dict[str, Any]:
    """Pull a capability's ECM output dict from the bridge response.

    Returns an empty dict when the bridge didn't surface a structured
    output (older bridge build, no execution, capability not run).
    Callers should treat absence as "no data" rather than failure.
    """
    exec_result = response.get("execution_result") or {}
    outputs = exec_result.get("skill_outputs") or {}
    raw = outputs.get(capability) or {}
    if isinstance(raw, dict):
        return raw
    return {}


def envelope_from_intent_response(
    response: dict[str, Any],
    *,
    capability: str,
    success_data: dict[str, Any] | None = None,
    fallback_explanation: str = "",
) -> ToolResult:
    """Project a ``CommandResponse`` onto the unified ToolResult envelope.

    The bridge's verdict vocabulary (``execute`` / ``execute_modified`` /
    ``deny`` / ``require_human_review``) maps directly onto the
    envelope's status set:

        * ``execute``                → ``executed``
        * ``execute_modified``       → ``modified`` (post-clamp params)
        * ``deny``                   → ``governance_denied``
        * ``require_human_review``   → ``governance_denied`` (held pending review)

    ``success_data`` is the tool-shaped dict to embed under ``data``
    when the verdict is ``execute``; for ``execute_modified`` the
    bridge's verdict_reason is surfaced in ``explanation``.

    The capability arg is informational — embedded in fallback
    explanations so the LLM client knows which call was rejected.
    """
    decision = response.get("decision") or {}
    verdict = decision.get("final_verdict")
    reason = decision.get("verdict_reason") or fallback_explanation
    if verdict == _VERDICT_EXECUTE:
        return executed(success_data or {})
    if verdict == _VERDICT_EXECUTE_MODIFIED:
        return modified(
            explanation=reason or f"{capability} executed with governance modifications",
            data=success_data,
        )
    if verdict == _VERDICT_DENY:
        return governance_denied(
            explanation=reason or f"{capability} denied by governance",
        )
    if verdict == _VERDICT_REVIEW:
        return governance_denied(
            explanation=(reason or f"{capability} held pending human review"),
            alternative_hints=[
                "operator can approve via aeros agent review",
            ],
        )
    # Unknown verdict — surface the raw shape so the operator can debug.
    return governance_denied(
        explanation=(
            f"unrecognised bridge verdict '{verdict}' for {capability}; "
            "fall back to aeros_audit_chain_query for context"
        ),
    )


__all__ = [
    "envelope_from_intent_response",
    "skill_output",
]

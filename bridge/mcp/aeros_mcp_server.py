"""AEROS MCP server (stdio transport).

Runs as a subprocess of an MCP-aware LLM client (OpenClaw, Claude Code, Codex, ...).
Each MCP `tools/call` is forwarded to the AEROS bridge HTTP API; the AEROSDecision
returned by the bridge is rendered to Markdown and shipped back as the tool result.

Configure OpenClaw to spawn this server:

    openclaw mcp set aeros '{
      "command": "/path/to/aeros-main/.venv/bin/python",
      "args": ["-m", "bridge.mcp.aeros_mcp_server"]
    }'

The bridge URL defaults to http://localhost:8000 and can be overridden with
the AEROS_BRIDGE_URL environment variable in the MCP server config.
"""

from __future__ import annotations

import logging
import os
import sys
import uuid
from datetime import UTC, datetime
from typing import Any

import httpx
from mcp.server.fastmcp import FastMCP
from pydantic import BaseModel, Field

# stderr is the only safe channel for logs in a stdio MCP server (stdout is the
# JSON-RPC transport). Default to WARNING so a normal session is quiet.
logging.basicConfig(
    level=os.environ.get("AEROS_MCP_LOG_LEVEL", "WARNING"),
    stream=sys.stderr,
    format="%(asctime)s [aeros-mcp] %(levelname)s %(message)s",
)
logger = logging.getLogger(__name__)

DEFAULT_BRIDGE_URL = os.environ.get("AEROS_BRIDGE_URL", "http://localhost:8000")
DEFAULT_TIMEOUT_S = float(os.environ.get("AEROS_MCP_TIMEOUT_S", "30"))

mcp = FastMCP("aeros")


# ----------------------------- pydantic input models ----------------------------- #


class SkillArg(BaseModel):
    """One step the planner is proposing for governance + execution."""

    skill_id: str = Field(
        description=(
            "Namespaced capability the AEROS bridge knows, e.g. 'manipulation.grasp', "
            "'navigation.move_to', 'perception.locate_object'."
        ),
    )
    ecm_id: str = Field(
        description="Versioned ECM package supplying the skill, e.g. 'manip.grasp_basic'.",
    )
    parameters: dict[str, str | int | float | bool] = Field(
        default_factory=dict,
        description="Skill arguments (primitives only).",
    )
    risk_level: str | None = Field(
        default=None,
        description="Perm-dimension risk: low / medium / high / critical.",
    )
    human_proximity_m: float | None = Field(
        default=None,
        description="Closest expected distance to a human in meters (<1.5 → 'human nearby').",
    )
    max_force_n: float | None = Field(
        default=None,
        description="Maximum force this skill is permitted to apply, in newtons.",
    )
    risk_hints: list[str] = Field(
        default_factory=list,
        description=(
            "Free-form risk tags consumed by the bridge audit log, "
            "e.g. 'fragility:high', 'environment:outdoor'."
        ),
    )


# ------------------------------ helpers ------------------------------ #


def _build_perm(skill: SkillArg) -> dict[str, Any] | None:
    if skill.risk_level is None and skill.human_proximity_m is None and skill.max_force_n is None:
        return None
    physical: dict[str, Any] | None = None
    if skill.human_proximity_m is not None or skill.max_force_n is not None:
        physical = {
            "human_proximity_m": skill.human_proximity_m,
            "max_force_n": skill.max_force_n,
        }
    return {"risk_level": skill.risk_level, "physical": physical}


def _build_skill(skill: SkillArg) -> dict[str, Any]:
    perm = _build_perm(skill)
    contract = {"perm": perm} if perm is not None else None
    return {
        "skill_id": skill.skill_id,
        "ecm_id": skill.ecm_id,
        "parameters": skill.parameters,
        "risk_hints": skill.risk_hints,
        "contract": contract,
    }


def _build_intent(
    *,
    goal: str,
    goal_natural_language: str | None,
    skills: list[SkillArg],
    world_state: dict[str, str | int | float | bool] | None,
    planner_id: str,
) -> dict[str, Any]:
    intent: dict[str, Any] = {
        "schema_version": "v1",
        "intent_id": str(uuid.uuid4()),
        "planner_id": planner_id,
        "timestamp": datetime.now(UTC).isoformat(),
        "goal": {
            "description": goal,
            "natural_language": goal_natural_language or goal,
            "priority": "normal",
        },
        "proposed_skills": [_build_skill(s) for s in skills],
    }
    if world_state:
        intent["context"] = {
            "world_state_snapshot": dict(world_state),
            "constraints": [],
        }
    return intent


def _render(response: dict[str, Any]) -> str:
    """Render the bridge's CommandResponse as compact Markdown for the LLM/user."""
    decision = response.get("decision") or {}
    verdict = decision.get("final_verdict", "?")
    label = {"execute": "EXECUTE", "deny": "DENY", "require_human_review": "REQUIRE HUMAN REVIEW"}.get(
        verdict, verdict
    )
    lines: list[str] = []
    lines.append(f"## AEROS verdict: **{label}**")
    lines.append("")
    lines.append(f"**Reason:** {decision.get('verdict_reason', '')}")

    admission = decision.get("admission") or {}
    lines.append("")
    lines.append("### Admission")
    lines.append(f"- admitted: `{admission.get('admitted')}` — {admission.get('reason', '')}")
    missing = admission.get("missing_capabilities") or []
    if missing:
        lines.append(f"- missing capabilities: {', '.join('`'+c+'`' for c in missing)}")

    policy_decisions = decision.get("policy_decisions") or []
    if policy_decisions:
        lines.append("")
        lines.append("### Policy decisions")
        for pd in policy_decisions:
            lines.append(
                f"- `{pd.get('action')}` rule **{pd.get('rule_name')}** — {pd.get('reason', '')}"
            )

    contract_results = decision.get("contract_results") or []
    if contract_results:
        lines.append("")
        lines.append("### Contract checks")
        for cr in contract_results:
            flag = "✓" if cr.get("compatible") else "✗"
            lines.append(
                f"- {flag} `{cr.get('capability')}` (ecm: {cr.get('ecm_name')}) — {cr.get('reason', '')}"
            )

    trace = decision.get("trace") or []
    if trace:
        lines.append("")
        lines.append("### Audit trace")
        for evt in trace:
            stage = (evt.get("stage") or "").ljust(9)
            type_ = (evt.get("event_type") or "").ljust(5)
            lines.append(f"- `[{stage}] {type_}` {evt.get('message', '')}")

    exec_result = response.get("execution_result")
    exec_id = response.get("execution_id")
    if exec_result is not None:
        success = exec_result.get("success")
        lines.append("")
        lines.append(f"### Execution{' ✓ success' if success else ' ✗ failed'}")
        if exec_id:
            lines.append(f"- execution_id: `{exec_id}`")
        for evt in exec_result.get("trace") or []:
            stage = (evt.get("stage") or "").ljust(9)
            type_ = (evt.get("event_type") or "").ljust(5)
            lines.append(f"- `[{stage}] {type_}` {evt.get('message', '')}")
    elif verdict == "require_human_review" and exec_id:
        lines.append("")
        lines.append("### Pending human review")
        lines.append(f"- execution_id: `{exec_id}`")

    return "\n".join(lines)


async def _post(path: str, body: dict[str, Any]) -> dict[str, Any]:
    url = DEFAULT_BRIDGE_URL.rstrip("/") + path
    async with httpx.AsyncClient(timeout=DEFAULT_TIMEOUT_S) as client:
        try:
            resp = await client.post(url, json=body)
        except httpx.ConnectError as exc:
            return {
                "_aeros_mcp_error": (
                    f"Could not connect to AEROS bridge at {DEFAULT_BRIDGE_URL}: {exc}. "
                    "Is the bridge running? Start it with: "
                    "`uvicorn bridge.app.main:app --port 8000`"
                )
            }
        except httpx.TimeoutException as exc:
            return {
                "_aeros_mcp_error": (
                    f"AEROS bridge timed out after {DEFAULT_TIMEOUT_S}s ({exc})."
                )
            }
    if resp.status_code != 200:
        return {
            "_aeros_mcp_error": f"AEROS bridge returned HTTP {resp.status_code}: {resp.text}",
        }
    return resp.json()


async def _get(path: str) -> dict[str, Any]:
    url = DEFAULT_BRIDGE_URL.rstrip("/") + path
    async with httpx.AsyncClient(timeout=DEFAULT_TIMEOUT_S) as client:
        try:
            resp = await client.get(url)
        except httpx.ConnectError as exc:
            return {
                "_aeros_mcp_error": (
                    f"Could not connect to AEROS bridge at {DEFAULT_BRIDGE_URL}: {exc}."
                )
            }
        except httpx.TimeoutException as exc:
            return {"_aeros_mcp_error": f"AEROS bridge timed out after {DEFAULT_TIMEOUT_S}s ({exc})."}
    if resp.status_code != 200:
        return {
            "_aeros_mcp_error": f"AEROS bridge returned HTTP {resp.status_code}: {resp.text}",
        }
    return resp.json()


def _format_error(payload: dict[str, Any]) -> str:
    return f"## AEROS bridge error\n\n{payload['_aeros_mcp_error']}"


# ------------------------------ MCP tools ------------------------------ #


@mcp.tool()
async def aeros_request(
    goal: str,
    skills: list[SkillArg],
    goal_natural_language: str | None = None,
    world_state: dict[str, str | int | float | bool] | None = None,
) -> str:
    """Submit a structured robot-action intent to AEROS for governance + execution.

    Use this when the user asks the robot to do something physical. AEROS runs
    admission (capability registry), policy (YAML rules), contract (per-ECM
    compatibility), and (if approved) executes the skills in order. The response
    is the verdict and full audit trace as Markdown.

    Args:
        goal: Short imperative description of the user's goal,
            e.g. "Pick up the red cup and place it into the tray".
        skills: Ordered list of skill invocations to submit for governance.
        goal_natural_language: Original wording of the user's request;
            defaults to `goal` if omitted.
        world_state: Salient world-state hints the bridge's policy may key on
            (e.g. {"zone": "restricted", "object": "red_cup"}).
    """
    intent = _build_intent(
        goal=goal,
        goal_natural_language=goal_natural_language,
        skills=skills,
        world_state=world_state,
        planner_id="openclaw-mcp",
    )
    logger.info("submitting intent intent_id=%s skills=%d", intent["intent_id"], len(skills))
    response = await _post("/api/intent", intent)
    if "_aeros_mcp_error" in response:
        return _format_error(response)
    return _render(response)


@mcp.tool()
async def aeros_quick_command(command: str) -> str:
    """Send a raw natural-language command to AEROS for server-side parsing + governance.

    For quick smoke-testing the bridge from the LLM. Prefer `aeros_request` for
    real planning since this path uses the bridge's in-tree mock parser.

    Args:
        command: Natural-language command, e.g. "pick up the red cup".
    """
    logger.info("submitting quick command: %s", command)
    response = await _post("/api/command", {"command": command})
    if "_aeros_mcp_error" in response:
        return _format_error(response)
    return _render(response)


@mcp.tool()
async def aeros_query_identity() -> str:
    """Return the bridge's PersistentAgent identity hash, drift, and episodic memory size.

    Useful for verifying belief 2 (identity stays frozen, capabilities evolve)
    before/after an ECM upgrade. `identity_hash` should not change across a
    same-name ECM version bump; it WILL change if env_policies / policy_rules
    are edited or a capability is renamed/added/removed.

    `identity_drift` is 0.0 by construction; non-zero means a callsite
    mutated the manifest in place (a bug — surface it to the user).
    """
    response = await _get("/api/agent/identity")
    if "_aeros_mcp_error" in response:
        return _format_error(response)

    lines = ["## AEROS Persistent Agent identity"]
    lines.append(f"- identity_hash: `{response.get('identity_hash', '?')}`")
    lines.append(f"- identity_drift: `{response.get('identity_drift', '?')}`")
    lines.append(f"- episodic memory size: {response.get('episodic_count', '?')} events")
    manifest = response.get("manifest") or {}
    if manifest:
        lines.append("")
        lines.append("### Manifest")
        for k, v in manifest.items():
            lines.append(f"- `{k}`: `{v}`")
    return "\n".join(lines)


@mcp.tool()
async def aeros_get_trace(execution_id: str) -> str:
    """Retrieve the full audit trace for a previously-processed intent or override.

    Pass the `execution_id` returned in an earlier `aeros_request` /
    `aeros_quick_command` response. The bridge replays its decision_trace
    and execution_trace verbatim — useful for explaining a deny / review
    verdict, or for showing a human reviewer the evidence chain.

    Args:
        execution_id: The id returned by a prior bridge call.
    """
    response = await _get(f"/api/execution/{execution_id}/trace")
    if "_aeros_mcp_error" in response:
        return _format_error(response)

    lines = [f"## Audit trace for `{execution_id}`"]
    lines.append(f"- status: `{response.get('status', '?')}`")
    combined = response.get("combined_trace") or []
    if not combined:
        lines.append("- (trace is empty)")
        return "\n".join(lines)
    lines.append("")
    lines.append("### Events")
    for evt in combined:
        stage = (evt.get("stage") or "").ljust(9)
        type_ = (evt.get("event_type") or "").ljust(18)
        lines.append(f"- `[{stage}] {type_}` {evt.get('message', '')}")
    return "\n".join(lines)


@mcp.tool()
async def aeros_approve_review(execution_id: str, action: str = "approve") -> str:
    """Resolve a pending `require_human_review` verdict on an execution.

    The bridge holds intents that exceed env-policy approval thresholds or
    contract review signals; this tool lets the operator (or an LLM acting
    on their behalf) approve / abort / retry that hold.

    Args:
        execution_id: The execution id that returned require_human_review.
        action: One of "approve", "abort", "retry".
    """
    if action not in {"approve", "abort", "retry"}:
        return f"## Invalid action `{action}` — must be one of approve / abort / retry."
    response = await _post(
        f"/api/execution/{execution_id}/override",
        {"action": action},
    )
    if "_aeros_mcp_error" in response:
        return _format_error(response)

    accepted = response.get("accepted")
    icon = "✓" if accepted else "✗"
    return (
        f"## Review action `{action}` {icon}\n"
        f"- execution_id: `{execution_id}`\n"
        f"- accepted: `{accepted}`\n"
        f"- message: {response.get('message', '')}"
    )


@mcp.tool()
async def aeros_query_persona() -> str:
    """Return the bridge's PersonaProfile — the robot's "soul" / temperament.

    Persona shapes how the robot behaves above the governance floor:
    risk appetite (conservative / balanced / aggressive), when it
    requests human check (never / on_uncertainty / on_high_risk /
    always), value ordering, communication verbosity, ECM-evolution
    acceptance window. Editing bridge/configs/persona.yaml flips
    identity by design — the soul is part of who the robot is.
    """
    response = await _get("/api/agent/persona")
    if "_aeros_mcp_error" in response:
        return _format_error(response)

    lines = ["## AEROS persona"]
    lines.append(f"- name: `{response.get('name', '?')}`")
    desc = response.get("description") or ""
    if desc:
        lines.append(f"- description: {desc}")
    lines.append(f"- risk_appetite: `{response.get('risk_appetite', '?')}`")
    lines.append(f"- human_check: `{response.get('human_check', '?')}`")
    lines.append(f"- value_ordering: `{response.get('value_ordering', '?')}`")
    lines.append(f"- verbosity: `{response.get('verbosity', '?')}`")
    lines.append(f"- accept_unsoaked_ecm: `{response.get('accept_unsoaked_ecm', '?')}`")
    lines.append(f"- min_ecm_soak_days: {response.get('min_ecm_soak_days', '?')}")
    tags = response.get("tags") or []
    if tags:
        lines.append(f"- tags: {', '.join('`'+t+'`' for t in tags)}")
    return "\n".join(lines)


@mcp.tool()
async def aeros_query_evolution() -> str:
    """Show the bridge's ECM version state and evolution audit chain.

    Returns the active version per capability, the full set of known
    versions, and a summary of the most recent evolution actions
    (register / upgrade / rollback). Useful for verifying belief 2
    invariance: the identity_hash above the table should be unchanged
    across upgrades — only adding/removing a capability NAME flips it.
    """
    active = await _get("/api/evolution/active")
    if "_aeros_mcp_error" in active:
        return _format_error(active)
    registry = await _get("/api/evolution/registry")
    if "_aeros_mcp_error" in registry:
        return _format_error(registry)
    audit = await _get("/api/evolution/audit")
    if "_aeros_mcp_error" in audit:
        return _format_error(audit)
    identity = await _get("/api/agent/identity")

    lines = ["## ECM evolution state"]
    if isinstance(identity, dict) and "identity_hash" in identity:
        lines.append(
            f"- identity_hash: `{identity['identity_hash']}` "
            f"(drift={identity.get('identity_drift', '?')})"
        )
    lines.append("")
    lines.append("### Active versions")
    for cap, ver in (active or {}).items():
        known = (registry or {}).get(cap, [])
        more = f" (known: {', '.join(known)})" if len(known) > 1 else ""
        lines.append(f"- `{cap}` → **{ver}**{more}")

    if audit:
        lines.append("")
        lines.append("### Recent audit (last 10)")
        for row in (audit if isinstance(audit, list) else [])[-10:]:
            lines.append(
                f"- `[{row.get('timestamp', '?')}] {row.get('action', '?')}` "
                f"{row.get('capability', '?')}: "
                f"{row.get('from_version') or '∅'} → {row.get('to_version', '?')}"
            )
    return "\n".join(lines)


@mcp.tool()
async def aeros_upgrade_capability(
    capability: str,
    version: str,
    reason: str = "",
) -> str:
    """Switch a capability to a different known ECM version.

    The version must already be registered (use /api/evolution/register
    first if it's not). The bridge guarantees that this call does not
    flip identity_hash — Belief 2 is the load-bearing claim. The
    response includes the post-upgrade hash so the LLM can verify.

    Args:
        capability: e.g. 'manipulation.grasp'.
        version:    a known version string registered for that capability.
        reason:     optional human-readable note recorded into the audit.
    """
    response = await _post(
        "/api/evolution/upgrade",
        {"capability": capability, "version": version, "reason": reason},
    )
    if "_aeros_mcp_error" in response:
        return _format_error(response)

    accepted = response.get("accepted")
    icon = "✓" if accepted else "•"
    lines = [f"## Evolution upgrade {icon}"]
    lines.append(f"- capability: `{response.get('capability')}`")
    lines.append(
        f"- {response.get('previous_version') or '∅'} → "
        f"**{response.get('active_version')}**"
    )
    lines.append(f"- identity_hash: `{response.get('identity_hash')}`")
    lines.append(f"- identity_drift: `{response.get('identity_drift')}`")
    lines.append(f"- message: {response.get('message')}")
    return "\n".join(lines)


@mcp.tool()
async def aeros_list_capabilities() -> str:
    """List the capabilities the bridge currently has registered.

    A capability is the planner-facing name the bridge accepts in
    `aeros_request.skills[].skill_id`. The set of registered capabilities
    is one of the inputs to the identity hash; adding / removing one
    flips identity (intentional — see Belief 2).
    """
    response = await _get("/api/capabilities")
    if "_aeros_mcp_error" in response:
        return _format_error(response)

    caps = response.get("capabilities") or []
    if not caps:
        return "## AEROS capabilities\n\n(none registered)"
    lines = ["## AEROS capabilities", ""]
    for c in caps:
        lines.append(f"- `{c}`")
    return "\n".join(lines)


def main() -> None:
    """Entrypoint when launched via `python -m bridge.mcp.aeros_mcp_server`."""
    logger.info("starting AEROS MCP server (stdio transport, bridge=%s)", DEFAULT_BRIDGE_URL)
    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()

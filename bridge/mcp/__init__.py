"""MCP (Model Context Protocol) integration for the AEROS bridge.

Exposes AEROS governance tools to MCP-aware LLM clients (OpenClaw, Claude Code,
Codex, etc.) so the user's planner can submit StructuredIntents to AEROS and
receive AEROSDecisions without going through OpenClaw's plugin tool registry
(which has unresolved activation issues for path-installed plugins as of
2026-04-27).
"""

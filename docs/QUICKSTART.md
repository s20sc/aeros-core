# AEROS Quickstart

Get up and running with AEROS and the Model Context Protocol (MCP) in under 5 minutes.

**Baseline:** main HEAD corresponds to the v0.15.0 release entry in `CHANGELOG.md`
("v0.15.0 — Initial public release"). The pip-installable wheel may lag the
baseline — verify with `pip show aeros` after install and prefer the source
checkout below for development.

> **Terminology.** For the seven core beliefs, the Persona Core /
> Persona Adaptive / Active Dreaming layers, and the overall
> architecture, see `docs/ARCHITECTURE.md`.

## 1. Installation

### 1.1 System dependencies

**Linux (Ubuntu / Debian):**

```bash
sudo apt-get update
sudo apt-get install -y libseccomp-dev python3.11 python3.11-venv
```

`libseccomp-dev` is required by the ECM sandbox seccomp integration
(8-syscall allowlist, with macOS skip). Without it, the seccomp integration
tests are skipped on Linux.

**macOS:**

```bash
brew install python@3.11
```

The seccomp filter is intentionally skipped on macOS; the sandbox falls
back to subprocess isolation only.

### 1.2 From a source checkout (recommended for development)

```bash
git clone https://github.com/s20sc/aeros-core.git
cd aeros-core
pip install -e .[mcp]
```

Editable install registers `aeros` (the `src/` package) and pulls `mcp`
1.28+. The `bridge/` package, which is part of the repo but not on the
editable-install path, is reached via `PYTHONPATH` below.

### 1.3 From PyPI

```bash
pip install aeros[mcp]
```

## 2. Initialise Workspace

Scaffold the local workspace and check bridge readiness:

```bash
aeros init
```

*Note: If the bridge is not running, follow the hints in the output to start it.*

## 3. Start the Bridge

The **bridge** is the FastAPI app that hosts `/api/health/*`, the
governance gates, and the audit endpoint. The MCP server (step 4) is a
separate process that talks to the bridge. **Both** the bridge and the
MCP server are required for the full workflow.

```bash
# Source checkout (run from the repo root):
export PYTHONPATH="$(pwd):${PYTHONPATH}"
uvicorn bridge.app.main:app --host 127.0.0.1 --port 8000 &

# Or, if your checkout has the Makefile wired up:
make bridge-up
```

The bridge listens on `http://127.0.0.1:8000` by default. The startup log
will print a one-line health-probe summary (see step 6) once
lifespan finishes.

## 4. Start the MCP Server

Boot the AEROS MCP server (defaults to stdio transport):

```bash
aeros mcp serve
```

For the **streamable-http preview** transport (required for some remote clients):

```bash
aeros mcp serve --transport http --port 8421 --token ***
```

Note: `aeros mcp serve` is **not** the bridge. It exposes the MCP tool
surface (stdio or :8421), not `/api/health/*`. To probe health endpoints,
use the bridge URL from step 3.

## 5. Connect Your Client

### Claude Desktop
Add this to your `claude_desktop_config.json`:

```json
{
  "mcpServers": {
    "aeros": {
      "command": "aeros",
      "args": ["mcp", "serve"]
    }
  }
}
```

### Cursor / Codex / IDEs
Point your MCP-enabled IDE at the `aeros mcp serve` command or the HTTP endpoint `http://localhost:8421` (if using http transport).

## 6. Verify

The bridge (step 3) exposes three health endpoints:

| Endpoint | Purpose | Use from |
|----------|---------|----------|
| `GET /api/health` | Liveness probe (load-balancer friendly) | curl, k8s |
| `GET /api/health/detailed` | Per-ECM status + audit summary + memory trend | humans, dashboards |
| `GET /api/health/digest` | Audit-kind histogram + memory time series | humans, dashboards |

Quick check with `curl` (bridge must be running per step 3):

```bash
curl http://localhost:8000/api/health/detailed | jq .
```

A healthy response includes `"version": "0.15.0"` and per-ECM
`"status": "ok"`.

> **Note.** If `version` reads `0.12.0rc1` instead of `0.15.0`, your
> editable install is pointing at a stale `src/aeros/__init__.py`. Pull
> the latest main and re-run `pip install -e .[mcp]`.

Or run the CLI smoke test:

```bash
aeros mcp ping
```

## 7. Try Active Dreaming

Active Dreaming runs a periodic offline LLM reflection over the bridge's recent failures and proposes signed `persona_adaptation` events. It's disabled by default; enable it on a development bridge with:

```bash
export AEROS_ACTIVE_DREAM=1
export AEROS_DREAM_PROVIDER=noop                # noop | openai-compat | anthropic
export AEROS_DREAM_INTERVAL_SECONDS=86400       # 24h default; use 60 for live testing
make bridge-up
```

For a real LLM, pick one provider and export its credentials:

```bash
# OpenAI-compatible (default model: gpt-4o-mini; override with AEROS_DREAM_MODEL)
export AEROS_DREAM_PROVIDER=openai-compat
export AEROS_LLM_API_KEY="***"
# Optional: point at a local Ollama / openrouter / Azure endpoint
# export AEROS_LLM_BASE_URL="http://localhost:11434/v1"

# Anthropic (default model: claude-haiku-4-5-20251001)
export AEROS_DREAM_PROVIDER=anthropic
export AEROS_LLM_API_KEY="***"
```

Each dream cycle writes a `reflection_summary` audit row and emits `persona_adaptation` events with a full provenance cause chain (`episodic_row_ids + dream_cycle:<id> + prompt_hash:<hex> + reflection_summary:<row>`). The `identity_hash` is byte-equal before and after — Belief 2 holds across reflection by design.

Safety model: every candidate event passes a pre-emit gate (cited cause-id must exist in the cycle's window; capability must match the cited rows' skill_id namespace), the response is jsonschema-validated against a frozen prompt file (single sha256 over the concatenated sections), and operator-controlled text is run through a regex+length pre-filter. Active Dreaming may only propose tighten-direction events; relax direction always requires an operator signature.

---

## Next steps

- **Architecture**: `docs/ARCHITECTURE.md` — seven core beliefs
- **ECM development**: `docs/ECM_GUIDE.md` — build and ship your own capability module
- **Hardware bring-up**: `docs/HARDWARE.md` — real-robot backends and safety envelope

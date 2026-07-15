# AEROS OpenClaw plugin

Bridges OpenClaw's LLM agent loop to the AEROS governance runtime.

The plugin lives alongside the AEROS Python codebase so the wire protocol
(StructuredIntent / AEROSDecision) can evolve in lockstep with the FastAPI
bridge in `bridge/app/`.

## Tools registered

| Tool | Endpoint | When to use |
| --- | --- | --- |
| `aeros_request` | `POST /api/intent` | Primary path. LLM emits a structured intent (goal + ordered skills, optional per-skill risk + contract). Plugin builds a canonical `StructuredIntent` and submits it. |
| `aeros_quick_command` | `POST /api/command` | Debug only. Sends a raw natural-language string and lets the bridge's in-tree mock planner parse it server-side. |

Both tools render the bridge's `AEROSDecision` (admission, policy, contract,
audit trace, optional execution result) as Markdown.

## Configuration

`openclaw.plugin.json` exposes:

| Key | Default | Notes |
| --- | --- | --- |
| `bridgeUrl` | `http://localhost:8000` | Override via the OpenClaw plugin config or `AEROS_BRIDGE_URL` env var. |
| `timeoutMs` | `30000` | Per-request HTTP timeout. |

## Install (local)

```bash
# from the aeros checkout
cd aeros-core

# 1. start the AEROS bridge
.venv/bin/uvicorn bridge.app.main:app --port 8000

# 2. install the plugin into the user's openclaw runtime
openclaw plugins install ./openclaw-plugin
```

After install, restart `openclaw gateway` and the two tools become available
in the agent's tool registry. Adding the plugin to `tools.allow` (or naming
the tools individually) opts them in for use.

## Files

- `index.ts` — plugin entry; registers the two tools.
- `runtime-api.ts` — local barrel for `openclaw/plugin-sdk/*` imports.
- `src/types.ts` — TS shapes mirroring the bridge's StructuredIntent / AEROSDecision.
- `src/intent-builder.ts` — slim LLM-facing args → canonical StructuredIntent.
- `src/client.ts` — Node `fetch` client to the bridge.
- `src/render.ts` — AEROSDecision → Markdown.

## Verifying the wire

The plugin includes a Node smoke test that calls the bridge directly without
involving the OpenClaw runtime (so it works whether or not the gateway is
paired):

```bash
# terminal 1
.venv/bin/uvicorn bridge.app.main:app --port 8000

# terminal 2
node --experimental-strip-types openclaw-plugin/test/smoke-test.ts
```

The script builds a `StructuredIntent`, POSTs to `/api/intent`, asserts the
verdict / admission / execution success fields, and prints the rendered
Markdown the LLM would see.

## ⚠️ Known activation issue (2026-04-27)

OpenClaw's plugin loader keeps this plugin in `registrationMode: "discovery"`
even after configuring all of:

  * `plugins.entries.aeros.enabled: true`
  * `plugins.allow: ["aeros"]`
  * `tools.allow: ["aeros_request", "aeros_quick_command"]`
  * `enabledByDefault: true` and `contracts.tools` in the manifest
  * Both `--link` and `--pin` install paths

In discovery mode, `api.registerTool` is a noop (see
`src/plugins/api-builder.ts`'s `noopRegisterTool`), so calls inside `register()`
are silently dropped. `openclaw plugins inspect aeros` lists the tool names
(metadata-level), but the agent runtime reports
`No callable tools remain after resolving explicit tool allowlist`.

The plugin code itself is correct — `node --experimental-strip-types
test/smoke-test.ts` proves the wire shape end-to-end against a running bridge.
Unblocking the integration likely requires either an OpenClaw fix that lets
config-installed plugins reach `"full"` activation mode, or switching to the
MCP integration path.

## What's intentionally not here yet

The current plugin only populates the **Perm** dimension of `ContractAssertion`
(risk_level, human_proximity_m, max_force_n) because that's what the bridge's
existing policy.yaml rules consult. Sig / Beh / Res / Rec / Ver dimensions are
accepted as opaque objects and forwarded to the bridge — they'll be wired into
LLM-facing schema arguments as the corresponding governance checks land.

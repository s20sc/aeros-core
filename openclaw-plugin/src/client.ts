// Thin HTTP client to the AEROS bridge. Uses Node's built-in fetch (Node >= 22).
//
// We deliberately do NOT read environment variables here — OpenClaw's plugin
// install scanner flags env-read + network-send as a credential-harvesting
// pattern. The bridge URL is configured via openclaw.plugin.json's
// `bridgeUrl` config key (passed to AerosClient through plugin runtime).

import type { CommandResponse, StructuredIntent } from "./types.js";

const DEFAULT_BRIDGE_URL = "http://localhost:8000";
const DEFAULT_TIMEOUT_MS = 30_000;

export class AerosClientError extends Error {
  status: number;
  body: string;
  constructor(status: number, body: string) {
    super(`AEROS bridge returned ${status}: ${body}`);
    this.name = "AerosClientError";
    this.status = status;
    this.body = body;
  }
}

export interface AerosClientOptions {
  bridgeUrl?: string;
  timeoutMs?: number;
}

async function postJson<T>(url: string, body: unknown, timeoutMs: number): Promise<T> {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), timeoutMs);
  try {
    const res = await fetch(url, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
      signal: controller.signal,
    });
    const text = await res.text();
    if (!res.ok) {
      throw new AerosClientError(res.status, text);
    }
    return JSON.parse(text) as T;
  } finally {
    clearTimeout(timer);
  }
}

export class AerosClient {
  private readonly bridgeUrl: string;
  private readonly timeoutMs: number;

  constructor(opts: AerosClientOptions = {}) {
    this.bridgeUrl = (opts.bridgeUrl ?? DEFAULT_BRIDGE_URL).replace(/\/$/, "");
    this.timeoutMs = opts.timeoutMs ?? DEFAULT_TIMEOUT_MS;
  }

  /**
   * POST /api/intent — canonical, planner-agnostic.
   * The intent's planner_id field identifies the source for audit purposes.
   */
  submitIntent(intent: StructuredIntent): Promise<CommandResponse> {
    return postJson<CommandResponse>(
      `${this.bridgeUrl}/api/intent`,
      intent,
      this.timeoutMs,
    );
  }

  /**
   * POST /api/command — natural-language path that runs the bridge's mock
   * server-side parser. Kept for quick debugging.
   */
  submitCommand(command: string): Promise<CommandResponse> {
    return postJson<CommandResponse>(
      `${this.bridgeUrl}/api/command`,
      { command },
      this.timeoutMs,
    );
  }
}

// Local barrel for OpenClaw plugin SDK imports — keeps every other file in the
// plugin pointed at the same SDK subpath, per docs/plugins/building-plugins.md.

export { definePluginEntry } from "openclaw/plugin-sdk/plugin-entry";
export type { OpenClawPluginApi } from "openclaw/plugin-sdk/core";

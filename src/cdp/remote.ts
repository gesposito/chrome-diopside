/**
 * CDP over WebSocket — connects to a remote Chrome debug endpoint.
 *
 * Start Chrome with `--remote-debugging-port=9222`, then query:
 *   curl http://localhost:9222/json/version  # browser-level WS URL
 *   curl http://localhost:9222/json          # per-tab WS URLs (pick one)
 *
 * Pass the resulting ws:// URL to `remoteAdapter(url)`. Tab-level endpoints
 * are usually what you want — browser-level endpoints require
 * Target.attachToBrowserTarget to acquire a session before most methods work.
 */

import type { CdpAdapter } from "./adapter.ts";

interface Pending {
  resolve: (v: unknown) => void;
  reject: (e: Error) => void;
}

interface CdpResponse {
  id?: number;
  result?: unknown;
  error?: { message?: string };
}

export async function remoteAdapter(wsUrl: string): Promise<CdpAdapter> {
  const pending = new Map<number, Pending>();
  let nextId = 1;

  const ws = new WebSocket(wsUrl);
  await new Promise<void>((resolve, reject) => {
    ws.addEventListener("open", () => resolve(), { once: true });
    ws.addEventListener("error", () => reject(new Error(`WebSocket connection failed: ${wsUrl}`)), {
      once: true,
    });
  });

  ws.addEventListener("message", (ev) => {
    let msg: CdpResponse;
    try {
      msg = JSON.parse(String(ev.data)) as CdpResponse;
    } catch {
      return;
    }
    // CDP events have no `id` — we don't consume events for grounding, skip.
    if (typeof msg.id !== "number") return;
    const p = pending.get(msg.id);
    if (!p) return;
    pending.delete(msg.id);
    if (msg.error) p.reject(new Error(msg.error.message ?? "CDP error"));
    else p.resolve(msg.result);
  });

  ws.addEventListener("close", () => {
    for (const p of pending.values()) p.reject(new Error("WebSocket closed"));
    pending.clear();
  });

  return {
    cdp(method, params = {}) {
      return new Promise((resolve, reject) => {
        const id = nextId++;
        pending.set(id, { resolve, reject });
        ws.send(JSON.stringify({ id, method, params }));
      });
    },
    async close() {
      ws.close();
    },
  };
}

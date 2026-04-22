/**
 * CDP over WebSocket — connects to a remote Chrome debug endpoint.
 *
 * Start Chrome with `--remote-debugging-port=9222`, then query:
 *   curl http://localhost:9222/json/version  # browser-level WS URL
 *   curl http://localhost:9222/json          # per-tab WS URLs (pick one)
 *
 * Pass the resulting ws:// URL to `remoteAdapter(url)`. Tab-level endpoints
 * work out of the box. Browser-level endpoints (kernel.sh, Playwright-style
 * `/devtools/browser/...` URLs) need `attachToPage: true` so the adapter
 * discovers a Page target and stamps a sessionId on every call — otherwise
 * domain methods like `Page.navigate` or `DOM.*` fail with "method not found".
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

export interface RemoteAdapterOptions {
  /**
   * When true, after the WS opens, discover (or create) a Page target and
   * `Target.attachToTarget({flatten: true})` to it, then stamp the returned
   * `sessionId` on every subsequent `cdp()` call. Required for browser-level
   * CDP endpoints such as kernel.sh's `cdp_ws_url` where page-scoped methods
   * are only reachable through an attached session.
   */
  attachToPage?: boolean;
}

export async function remoteAdapter(
  wsUrl: string,
  options: RemoteAdapterOptions = {},
): Promise<CdpAdapter> {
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

  const send = (method: string, params: Record<string, unknown>, sessionId?: string) =>
    new Promise<unknown>((resolve, reject) => {
      const id = nextId++;
      pending.set(id, { resolve, reject });
      const payload: Record<string, unknown> = { id, method, params };
      if (sessionId) payload.sessionId = sessionId;
      ws.send(JSON.stringify(payload));
    });

  let sessionId: string | undefined;
  if (options.attachToPage) {
    // Browser-level endpoint: grab a page session so domain methods work.
    // `flatten: true` makes every subsequent request route to the page
    // session just by including `sessionId` at the top level (no legacy
    // `Target.sendMessageToTarget` envelope needed).
    const { targetInfos } = (await send("Target.getTargets", {})) as {
      targetInfos: { targetId: string; type: string }[];
    };
    let target = targetInfos.find((t) => t.type === "page");
    if (!target) {
      const created = (await send("Target.createTarget", { url: "about:blank" })) as {
        targetId: string;
      };
      target = { targetId: created.targetId, type: "page" };
    }
    const attached = (await send("Target.attachToTarget", {
      targetId: target.targetId,
      flatten: true,
    })) as { sessionId: string };
    sessionId = attached.sessionId;
  }

  return {
    cdp(method, params = {}) {
      return send(method, params, sessionId);
    },
    async close() {
      ws.close();
    },
  };
}

/**
 * CdpAdapter that proxies CDP calls over a pre-existing WebSocket connection
 * to a client. Used when the CDP backend lives on the client side — e.g. a
 * Chrome extension using `chrome.debugger` to automate the user's own tab.
 *
 * Wire protocol (symmetric JSON-RPC-ish):
 *   Server → Client: {type: "cdp-call", id, method, params}
 *   Client → Server: {type: "cdp-response", id, result?}  OR  {type: "cdp-response", id, error?}
 *
 * The server's receiver (in server.ts) pulls `cdp-response` messages off the
 * WS and hands them to `adapter.handleResponse()` so the matching
 * `adapter.cdp()` promise resolves. This is the only CdpAdapter that the
 * server side cannot fully own — its lifecycle is bounded by the WS
 * connection.
 */

import type { CdpAdapter } from "./adapter.ts";

interface Pending {
  resolve: (v: unknown) => void;
  reject: (e: Error) => void;
}

export interface ProxyAdapter extends CdpAdapter {
  /**
   * Route a cdp-response message (pulled off the WS by the server's
   * message loop) to the pending promise keyed by its `id`. No-op for
   * unknown ids (stale / already resolved).
   */
  handleResponse(msg: { id: number; result?: unknown; error?: string }): void;
}

interface Sender {
  send(data: string): unknown;
}

export function proxyAdapter(ws: Sender): ProxyAdapter {
  const pending = new Map<number, Pending>();
  let nextId = 1;
  let closed = false;

  return {
    cdp(method, params = {}) {
      if (closed) {
        return Promise.reject(new Error("proxy adapter closed"));
      }
      return new Promise((resolve, reject) => {
        const id = nextId++;
        pending.set(id, { resolve, reject });
        try {
          ws.send(JSON.stringify({ type: "cdp-call", id, method, params }));
        } catch (err) {
          pending.delete(id);
          reject(err instanceof Error ? err : new Error(String(err)));
        }
      });
    },

    handleResponse(msg) {
      const p = pending.get(msg.id);
      if (!p) return;
      pending.delete(msg.id);
      if (msg.error) p.reject(new Error(msg.error));
      else p.resolve(msg.result);
    },

    async close() {
      closed = true;
      for (const p of pending.values()) {
        p.reject(new Error("proxy adapter closed"));
      }
      pending.clear();
    },
  };
}

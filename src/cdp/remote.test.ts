import { describe, test, expect, beforeEach, afterEach } from "bun:test";
import { remoteAdapter } from "./remote.ts";

// ── Mock WebSocket ─────────────────────────────────────────────────────────

/**
 * Minimal WebSocket mock: records sends, lets the test drive "open" /
 * "message" / "close" / "error" events explicitly. Enough to exercise the
 * adapter without actually touching the network. Captures the *last* mock
 * created on `MockWebSocket.last` so tests can drive it after
 * `remoteAdapter()` returns.
 */
class MockWebSocket {
  static last: MockWebSocket | null = null;
  readonly url: string;
  readyState = 0; // CONNECTING
  sent: string[] = [];
  private listeners: Record<string, Array<(ev: any) => void>> = {};

  constructor(url: string) {
    this.url = url;
    MockWebSocket.last = this;
  }

  addEventListener(type: string, fn: (ev: any) => void, _opts?: unknown) {
    (this.listeners[type] ??= []).push(fn);
  }

  send(data: string) {
    this.sent.push(data);
  }

  close() {
    this.readyState = 3;
    this.fire("close");
  }

  // ── Test drivers ──────────────────────────────────────────────────────
  fire(type: string, ev: unknown = {}) {
    for (const fn of this.listeners[type] ?? []) fn(ev);
  }

  /** Simulate the socket finishing its handshake. */
  open() {
    this.readyState = 1;
    this.fire("open", {});
  }

  /** Respond to the Nth send with the given CDP result. Matches by id. */
  respondTo(sendIndex: number, result: unknown) {
    const payload = JSON.parse(this.sent[sendIndex]!) as { id: number };
    this.fire("message", { data: JSON.stringify({ id: payload.id, result }) });
  }

  respondWithError(sendIndex: number, error: string) {
    const payload = JSON.parse(this.sent[sendIndex]!) as { id: number };
    this.fire("message", { data: JSON.stringify({ id: payload.id, error: { message: error } }) });
  }

  /** Send an event-shaped message (no `id`) to test the event-skip path. */
  emitEvent(method: string, params: unknown) {
    this.fire("message", { data: JSON.stringify({ method, params }) });
  }

  /** Inject malformed data to test parse error handling. */
  emitRaw(rawData: string) {
    this.fire("message", { data: rawData });
  }
}

// Replace globalThis.WebSocket for the duration of each test. Restore
// afterwards so other tests (or later suites) see the real one.
const realWebSocket = globalThis.WebSocket;
beforeEach(() => {
  MockWebSocket.last = null;
  (globalThis as any).WebSocket = MockWebSocket;
});
afterEach(() => {
  (globalThis as any).WebSocket = realWebSocket;
});

// ── Connection lifecycle ───────────────────────────────────────────────────

describe("remoteAdapter / connection", () => {
  test("resolves once the WS opens", async () => {
    const promise = remoteAdapter("ws://localhost:9222/devtools/page/1");
    // Drive the handshake on the next microtask so the adapter has
    // registered its 'open' listener.
    await Promise.resolve();
    MockWebSocket.last!.open();
    const adapter = await promise;
    expect(adapter).toBeDefined();
    expect(typeof adapter.cdp).toBe("function");
  });

  test("rejects if the WS errors before opening", async () => {
    const promise = remoteAdapter("ws://does-not-exist/");
    await Promise.resolve();
    MockWebSocket.last!.fire("error", {});
    await expect(promise).rejects.toThrow(/WebSocket connection failed/);
  });
});

// ── Outbound cdp() envelope ────────────────────────────────────────────────

describe("remoteAdapter / cdp()", () => {
  test("sends JSON-RPC with monotonic id + method + params", async () => {
    const promise = remoteAdapter("ws://x/");
    await Promise.resolve();
    MockWebSocket.last!.open();
    const adapter = await promise;
    const ws = MockWebSocket.last!;

    adapter.cdp("Page.navigate", { url: "https://github.com" });
    adapter.cdp("Page.reload");

    expect(ws.sent).toHaveLength(2);
    const first = JSON.parse(ws.sent[0]!);
    expect(first).toEqual({
      id: 1,
      method: "Page.navigate",
      params: { url: "https://github.com" },
    });
    const second = JSON.parse(ws.sent[1]!);
    expect(second.id).toBe(2);
    expect(second.method).toBe("Page.reload");
    // Default params → empty object.
    expect(second.params).toEqual({});
  });

  test("resolves promise when matching response arrives", async () => {
    const promise = remoteAdapter("ws://x/");
    await Promise.resolve();
    MockWebSocket.last!.open();
    const adapter = await promise;
    const ws = MockWebSocket.last!;

    const p = adapter.cdp("DOM.getDocument");
    ws.respondTo(0, { root: { nodeId: 1 } });
    await expect(p).resolves.toEqual({ root: { nodeId: 1 } });
  });

  test("rejects with error.message when the CDP response carries an error", async () => {
    const promise = remoteAdapter("ws://x/");
    await Promise.resolve();
    MockWebSocket.last!.open();
    const adapter = await promise;
    const ws = MockWebSocket.last!;

    const p = adapter.cdp("Nonsense.method");
    ws.respondWithError(0, "method not found");
    await expect(p).rejects.toThrow("method not found");
  });

  test("rejects with fallback 'CDP error' when error has no message", async () => {
    const promise = remoteAdapter("ws://x/");
    await Promise.resolve();
    MockWebSocket.last!.open();
    const adapter = await promise;
    const ws = MockWebSocket.last!;

    const p = adapter.cdp("X");
    const payload = JSON.parse(ws.sent[0]!) as { id: number };
    ws.fire("message", { data: JSON.stringify({ id: payload.id, error: {} }) });
    await expect(p).rejects.toThrow("CDP error");
  });

  test("CDP events (no `id`) are silently dropped, not dispatched as responses", async () => {
    const promise = remoteAdapter("ws://x/");
    await Promise.resolve();
    MockWebSocket.last!.open();
    const adapter = await promise;
    const ws = MockWebSocket.last!;

    // Drive a matching response AFTER an event — if the event-skip path
    // is buggy, it could consume pending[1] and leave the real response
    // hanging.
    const p = adapter.cdp("Page.reload");
    ws.emitEvent("Network.requestWillBeSent", { requestId: "1" });
    ws.respondTo(0, "ok");
    await expect(p).resolves.toBe("ok");
  });

  test("malformed JSON on the wire is swallowed without disturbing pending", async () => {
    const promise = remoteAdapter("ws://x/");
    await Promise.resolve();
    MockWebSocket.last!.open();
    const adapter = await promise;
    const ws = MockWebSocket.last!;

    const p = adapter.cdp("Page.reload");
    ws.emitRaw("<<not json>>");
    ws.respondTo(0, "recovered");
    await expect(p).resolves.toBe("recovered");
  });

  test("parallel calls resolve independently out of order", async () => {
    const promise = remoteAdapter("ws://x/");
    await Promise.resolve();
    MockWebSocket.last!.open();
    const adapter = await promise;
    const ws = MockWebSocket.last!;

    const pA = adapter.cdp("A.x");
    const pB = adapter.cdp("B.x");
    const pC = adapter.cdp("C.x");
    ws.respondTo(2, "C");
    ws.respondTo(0, "A");
    ws.respondTo(1, "B");
    await expect(pA).resolves.toBe("A");
    await expect(pB).resolves.toBe("B");
    await expect(pC).resolves.toBe("C");
  });
});

// ── close() and WS close ───────────────────────────────────────────────────

describe("remoteAdapter / close", () => {
  test("adapter.close() closes the socket", async () => {
    const promise = remoteAdapter("ws://x/");
    await Promise.resolve();
    MockWebSocket.last!.open();
    const adapter = await promise;
    const ws = MockWebSocket.last!;

    await adapter.close!();
    expect(ws.readyState).toBe(3); // CLOSED
  });

  test("WS closing rejects all pending cdp() promises", async () => {
    const promise = remoteAdapter("ws://x/");
    await Promise.resolve();
    MockWebSocket.last!.open();
    const adapter = await promise;
    const ws = MockWebSocket.last!;

    const pA = adapter.cdp("A.x");
    const pB = adapter.cdp("B.x");
    ws.close();
    await expect(pA).rejects.toThrow("WebSocket closed");
    await expect(pB).rejects.toThrow("WebSocket closed");
  });
});

// ── attachToPage: target discovery + sessionId stamping ────────────────────

describe("remoteAdapter / attachToPage", () => {
  test("finds an existing page target and stamps sessionId on subsequent calls", async () => {
    const promise = remoteAdapter("ws://kernel.local/browser", { attachToPage: true });
    // Drive the handshake.
    await Promise.resolve();
    const ws = MockWebSocket.last!;
    ws.open();

    // Let remoteAdapter kick off Target.getTargets.
    while (ws.sent.length < 1) await Promise.resolve();
    const getTargets = JSON.parse(ws.sent[0]!);
    expect(getTargets.method).toBe("Target.getTargets");
    ws.respondTo(0, {
      targetInfos: [
        { targetId: "bg-worker", type: "service_worker" },
        { targetId: "pg-1", type: "page" },
      ],
    });

    // Then Target.attachToTarget.
    while (ws.sent.length < 2) await Promise.resolve();
    const attach = JSON.parse(ws.sent[1]!);
    expect(attach.method).toBe("Target.attachToTarget");
    expect(attach.params).toEqual({ targetId: "pg-1", flatten: true });
    ws.respondTo(1, { sessionId: "sess-1" });

    const adapter = await promise;
    // Subsequent calls carry the sessionId envelope.
    adapter.cdp("Page.navigate", { url: "https://x.com" });
    while (ws.sent.length < 3) await Promise.resolve();
    const navigate = JSON.parse(ws.sent[2]!);
    expect(navigate.sessionId).toBe("sess-1");
    expect(navigate.method).toBe("Page.navigate");
  });

  test("creates a page target when none exists", async () => {
    const promise = remoteAdapter("ws://kernel.local/browser", { attachToPage: true });
    await Promise.resolve();
    const ws = MockWebSocket.last!;
    ws.open();

    while (ws.sent.length < 1) await Promise.resolve();
    ws.respondTo(0, {
      targetInfos: [{ targetId: "bg", type: "service_worker" }], // no page
    });

    while (ws.sent.length < 2) await Promise.resolve();
    const create = JSON.parse(ws.sent[1]!);
    expect(create.method).toBe("Target.createTarget");
    expect(create.params).toEqual({ url: "about:blank" });
    ws.respondTo(1, { targetId: "pg-new" });

    while (ws.sent.length < 3) await Promise.resolve();
    const attach = JSON.parse(ws.sent[2]!);
    expect(attach.method).toBe("Target.attachToTarget");
    expect(attach.params).toEqual({ targetId: "pg-new", flatten: true });
    ws.respondTo(2, { sessionId: "sess-new" });

    const adapter = await promise;
    adapter.cdp("DOM.getDocument");
    while (ws.sent.length < 4) await Promise.resolve();
    expect(JSON.parse(ws.sent[3]!).sessionId).toBe("sess-new");
  });

  test("without attachToPage, no sessionId is stamped", async () => {
    const promise = remoteAdapter("ws://x/devtools/page/1");
    await Promise.resolve();
    MockWebSocket.last!.open();
    const adapter = await promise;
    const ws = MockWebSocket.last!;

    adapter.cdp("Page.reload");
    const payload = JSON.parse(ws.sent[0]!);
    expect(payload.sessionId).toBeUndefined();
  });
});

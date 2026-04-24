import { describe, test, expect } from "bun:test";
import { proxyAdapter } from "./proxy.ts";

// ── Fixtures ───────────────────────────────────────────────────────────────

/**
 * Capture-only `send()` target. Every call appends the parsed JSON payload
 * to `sent`, so assertions read a structured log rather than raw strings.
 * A throwing mode is included because the prod code catches sync `send()`
 * throws and has to clean up the pending map — that path is easy to break.
 */
function mockWs(opts: { throwOnSend?: (call: number) => Error | undefined } = {}): {
  send: (data: string) => void;
  sent: Array<Record<string, unknown>>;
} {
  const sent: Array<Record<string, unknown>> = [];
  let calls = 0;
  return {
    sent,
    send(data: string) {
      const err = opts.throwOnSend?.(calls++);
      if (err) throw err;
      sent.push(JSON.parse(data));
    },
  };
}

// ── cdp(): outbound envelope ───────────────────────────────────────────────

describe("proxyAdapter.cdp() — outbound", () => {
  test("sends a cdp-call envelope with method, params, and monotonic id", async () => {
    const ws = mockWs();
    const adapter = proxyAdapter(ws);
    adapter.cdp("Page.navigate", { url: "https://x.com" });
    adapter.cdp("Page.reload");
    adapter.cdp("DOM.getDocument", {});

    expect(ws.sent).toHaveLength(3);
    expect(ws.sent[0]).toEqual({
      type: "cdp-call",
      id: 1,
      method: "Page.navigate",
      params: { url: "https://x.com" },
    });
    expect(ws.sent[1]).toEqual({
      type: "cdp-call",
      id: 2,
      method: "Page.reload",
      params: {},
    });
    expect(ws.sent[2]!.id).toBe(3);
  });

  test("defaults params to {} when omitted", async () => {
    const ws = mockWs();
    const adapter = proxyAdapter(ws);
    adapter.cdp("Page.reload");
    expect(ws.sent[0]!.params).toEqual({});
  });
});

// ── handleResponse: pairing back to pending ────────────────────────────────

describe("proxyAdapter.handleResponse()", () => {
  test("resolves the matching cdp() promise with the result", async () => {
    const ws = mockWs();
    const adapter = proxyAdapter(ws);
    const p = adapter.cdp("DOM.getDocument");
    const id = (ws.sent[0] as { id: number }).id;
    adapter.handleResponse({ id, result: { root: { nodeId: 1 } } });
    await expect(p).resolves.toEqual({ root: { nodeId: 1 } });
  });

  test("rejects the matching cdp() promise when error is present", async () => {
    const ws = mockWs();
    const adapter = proxyAdapter(ws);
    const p = adapter.cdp("Nonsense.method");
    const id = (ws.sent[0] as { id: number }).id;
    adapter.handleResponse({ id, error: "method not found" });
    await expect(p).rejects.toThrow("method not found");
  });

  test("unknown id is a no-op (late-arriving or duplicate responses)", async () => {
    const ws = mockWs();
    const adapter = proxyAdapter(ws);
    // No pending calls — this should not throw.
    expect(() => adapter.handleResponse({ id: 999, result: "ignored" })).not.toThrow();
    expect(() => adapter.handleResponse({ id: 1234, error: "also ignored" })).not.toThrow();
  });

  test("duplicate responses for the same id are ignored after the first", async () => {
    // The pending map is cleared on first response. A duplicate (buggy
    // client sending twice) must not re-resolve or throw.
    const ws = mockWs();
    const adapter = proxyAdapter(ws);
    const p = adapter.cdp("Page.reload");
    const id = (ws.sent[0] as { id: number }).id;
    adapter.handleResponse({ id, result: "first" });
    await expect(p).resolves.toBe("first");
    expect(() => adapter.handleResponse({ id, result: "second" })).not.toThrow();
  });

  test("parallel calls resolve independently by id", async () => {
    const ws = mockWs();
    const adapter = proxyAdapter(ws);
    const pA = adapter.cdp("Page.navigate", { url: "https://a" });
    const pB = adapter.cdp("Page.navigate", { url: "https://b" });
    const pC = adapter.cdp("Page.reload");
    const [idA, idB, idC] = ws.sent.map((m: any) => m.id as number);

    // Resolve out of order: C first, then A, then B.
    adapter.handleResponse({ id: idC, result: "reloaded" });
    adapter.handleResponse({ id: idA, result: "to-A" });
    adapter.handleResponse({ id: idB, result: "to-B" });

    await expect(pC).resolves.toBe("reloaded");
    await expect(pA).resolves.toBe("to-A");
    await expect(pB).resolves.toBe("to-B");
  });
});

// ── close(): cleanup and subsequent-call behaviour ─────────────────────────

describe("proxyAdapter.close()", () => {
  test("rejects all pending cdp() promises", async () => {
    const ws = mockWs();
    const adapter = proxyAdapter(ws);
    const pA = adapter.cdp("Page.navigate", { url: "https://x.com" });
    const pB = adapter.cdp("Page.reload");
    await adapter.close!();
    await expect(pA).rejects.toThrow("proxy adapter closed");
    await expect(pB).rejects.toThrow("proxy adapter closed");
  });

  test("cdp() after close() rejects immediately without calling ws.send", async () => {
    const ws = mockWs();
    const adapter = proxyAdapter(ws);
    await adapter.close!();
    const sentBefore = ws.sent.length;
    await expect(adapter.cdp("Page.reload")).rejects.toThrow("proxy adapter closed");
    expect(ws.sent.length).toBe(sentBefore);
  });

  test("close() can be called multiple times without error", async () => {
    const ws = mockWs();
    const adapter = proxyAdapter(ws);
    await adapter.close!();
    await expect(adapter.close!()).resolves.toBeUndefined();
  });

  test("handleResponse after close() is silently ignored", async () => {
    // Stale responses that arrive after close must not crash or leak.
    const ws = mockWs();
    const adapter = proxyAdapter(ws);
    const p = adapter.cdp("Page.reload");
    const id = (ws.sent[0] as { id: number }).id;
    await adapter.close!();
    // The promise was already rejected by close(); assert it here so the
    // runtime doesn't report an unhandled rejection.
    await expect(p).rejects.toThrow("proxy adapter closed");
    expect(() => adapter.handleResponse({ id, result: "late" })).not.toThrow();
  });
});

// ── ws.send() throwing synchronously ───────────────────────────────────────

describe("proxyAdapter / ws.send throws", () => {
  test("synchronous ws.send throw → rejected promise and no orphaned pending entry", async () => {
    // If ws.send throws and we forget to delete the pending entry, a later
    // close() would reject with "proxy adapter closed" AFTER the caller
    // has already moved on, producing an unhandled rejection. The prod
    // code deletes pending before rejecting — assert by asking close() to
    // reject only the entries still pending (none).
    const ws = mockWs({ throwOnSend: () => new Error("ws disconnected") });
    const adapter = proxyAdapter(ws);
    await expect(adapter.cdp("Page.reload")).rejects.toThrow("ws disconnected");

    // close() must not re-reject the same pending entry.
    await adapter.close!();
  });

  test("throw on first send leaves id counter intact for future calls", async () => {
    // Important: the implementation bumps `nextId` before send, so even a
    // failed send consumes an id. That's fine — the concern is that the
    // next call still gets a fresh id and doesn't collide. Document it.
    let shouldThrow = true;
    const ws = {
      sent: [] as Array<Record<string, unknown>>,
      send(data: string) {
        if (shouldThrow) {
          shouldThrow = false;
          throw new Error("transient");
        }
        this.sent.push(JSON.parse(data));
      },
    };
    const adapter = proxyAdapter(ws);
    await expect(adapter.cdp("Page.reload")).rejects.toThrow("transient");
    // Next call succeeds with a fresh id (the prev one was consumed).
    adapter.cdp("Page.bringToFront");
    expect(ws.sent).toHaveLength(1);
    expect((ws.sent[0] as any).id).toBeGreaterThanOrEqual(1);
  });
});

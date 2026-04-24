import { describe, test, expect } from "bun:test";
import { executeCdp } from "./browser.ts";

// ── Mock view ──────────────────────────────────────────────────────────────

/**
 * Minimal `Bun.WebView` mock surface: just the `cdp()` call that
 * `executeCdp` invokes. Cast through `unknown` into the real
 * `InstanceType<typeof Bun.WebView>` since that type carries a lot of
 * fields we don't exercise.
 */
function mockView(
  impl: (method: string, params: Record<string, unknown>) => unknown,
): InstanceType<typeof Bun.WebView> {
  return { cdp: impl as any } as unknown as InstanceType<typeof Bun.WebView>;
}

// ── executeCdp — happy path ────────────────────────────────────────────────

describe("executeCdp / success", () => {
  test("resolves with ok=true and data when the CDP call succeeds", async () => {
    const view = mockView((_method, _params) =>
      Promise.resolve({ frameId: "abc", loaderId: "xyz" }),
    );
    const result = await executeCdp(view, "Page.navigate", { url: "https://x.com" });
    expect(result.ok).toBe(true);
    expect(result.data).toEqual({ frameId: "abc", loaderId: "xyz" });
    expect(result.error).toBeUndefined();
    expect(result.latencyMs).toBeGreaterThanOrEqual(0);
  });

  test("empty CDP response resolves to ok with empty data", async () => {
    const view = mockView(() => Promise.resolve({}));
    const result = await executeCdp(view, "Page.reload");
    expect(result.ok).toBe(true);
    expect(result.data).toEqual({});
  });

  test("defaults params to {} when omitted", async () => {
    let receivedParams: unknown = "sentinel";
    const view = mockView((_method, params) => {
      receivedParams = params;
      return Promise.resolve({});
    });
    await executeCdp(view, "Page.reload");
    expect(receivedParams).toEqual({});
  });
});

// ── executeCdp — Page.navigate errorText detection ─────────────────────────

describe("executeCdp / Page.navigate semantic failure", () => {
  test("errorText on Page.navigate response → ok=false with wrapped message", async () => {
    // Chrome resolves Page.navigate even for unreachable URLs; the
    // failure only shows up as `errorText` in the response. The branch
    // is easy to regress if anyone factors this out without tests.
    const view = mockView(() =>
      Promise.resolve({
        frameId: "1",
        errorText: "net::ERR_CONNECTION_REFUSED",
      }),
    );
    const result = await executeCdp(view, "Page.navigate", { url: "https://nowhere.example" });
    expect(result.ok).toBe(false);
    expect(result.error).toBe("Navigation error: net::ERR_CONNECTION_REFUSED");
    // Data is preserved so callers can introspect the underlying response.
    expect(result.data).toEqual({
      frameId: "1",
      errorText: "net::ERR_CONNECTION_REFUSED",
    });
  });

  test("errorText on a non-Page.navigate method is ignored (only the method name matters)", async () => {
    // Some other CDP method returning a field literally named errorText
    // must NOT be falsely flagged as a navigation failure.
    const view = mockView(() => Promise.resolve({ errorText: "some legit field" }));
    const result = await executeCdp(view, "DOM.getDocument", {});
    expect(result.ok).toBe(true);
    expect(result.data).toEqual({ errorText: "some legit field" });
  });

  test("Page.navigate success with no errorText resolves normally", async () => {
    const view = mockView(() => Promise.resolve({ frameId: "1", loaderId: "L" }));
    const result = await executeCdp(view, "Page.navigate", { url: "https://x.com" });
    expect(result.ok).toBe(true);
  });
});

// ── executeCdp — errors ────────────────────────────────────────────────────

describe("executeCdp / CDP errors", () => {
  test("CDP promise rejection wraps Error.message into result.error", async () => {
    const view = mockView(() => Promise.reject(new Error("method not found")));
    const result = await executeCdp(view, "Nonsense.method");
    expect(result.ok).toBe(false);
    expect(result.error).toBe("method not found");
    expect(result.data).toBeUndefined();
  });

  test("non-Error thrown values are stringified", async () => {
    const view = mockView(() => Promise.reject("raw string"));
    const result = await executeCdp(view, "X");
    expect(result.ok).toBe(false);
    expect(result.error).toBe("raw string");
  });
});

// ── executeCdp — timeout ───────────────────────────────────────────────────

describe("executeCdp / timeout", () => {
  test("never-resolving cdp call rejects with timeout message after timeoutMs", async () => {
    // Use a tiny timeout so the test is fast. Latency should be ≥
    // timeoutMs; allow generous slack for scheduler jitter.
    const view = mockView(() => new Promise(() => {})); // never resolves
    const start = performance.now();
    const result = await executeCdp(view, "Stuck.call", {}, 50);
    const elapsed = performance.now() - start;

    expect(result.ok).toBe(false);
    expect(result.error).toBe("CDP timeout after 50ms");
    expect(elapsed).toBeGreaterThanOrEqual(40); // slight slack for timer resolution
  });

  test("fast resolution beats the timeout", async () => {
    const view = mockView(() => Promise.resolve({ x: 1 }));
    const result = await executeCdp(view, "Fast.call", {}, 10_000);
    expect(result.ok).toBe(true);
  });
});

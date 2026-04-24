import { describe, test, expect, beforeEach, afterEach } from "bun:test";
import { createKernelBrowser, deleteKernelBrowser } from "./kernel.ts";

// ── Mock fetch ─────────────────────────────────────────────────────────────

interface Call {
  url: string;
  method: string;
  headers: Headers;
  body: unknown;
}

const realFetch = globalThis.fetch;
const realApiKey = process.env.KERNEL_API_KEY;

let calls: Call[] = [];
let nextResponse: Response = new Response("unused", { status: 500 });

function stubFetch() {
  (globalThis as any).fetch = async (url: string, init: RequestInit = {}) => {
    const body = init.body ? JSON.parse(typeof init.body === "string" ? init.body : "") : undefined;
    calls.push({
      url,
      method: init.method ?? "GET",
      headers: new Headers(init.headers as HeadersInit),
      body,
    });
    return nextResponse;
  };
}

beforeEach(() => {
  calls = [];
  nextResponse = new Response("unused", { status: 500 });
  process.env.KERNEL_API_KEY = "test-key-xyz";
  stubFetch();
});

afterEach(() => {
  (globalThis as any).fetch = realFetch;
  if (realApiKey !== undefined) process.env.KERNEL_API_KEY = realApiKey;
  else delete process.env.KERNEL_API_KEY;
});

// ── createKernelBrowser ────────────────────────────────────────────────────

describe("createKernelBrowser", () => {
  test("POSTs to /browsers with the documented default body", async () => {
    nextResponse = Response.json({ session_id: "sess-1", cdp_ws_url: "ws://kernel/abc" });
    const result = await createKernelBrowser();

    expect(calls).toHaveLength(1);
    expect(calls[0]!.url).toBe("https://api.onkernel.com/browsers");
    expect(calls[0]!.method).toBe("POST");
    expect(calls[0]!.headers.get("authorization")).toBe("Bearer test-key-xyz");
    expect(calls[0]!.headers.get("content-type")).toBe("application/json");
    // Default timeout_seconds = 300 (5 min — kernel's own default is 60s,
    // which is too aggressive for interactive use).
    expect(calls[0]!.body).toEqual({ timeout_seconds: 300 });

    expect(result).toEqual({ session_id: "sess-1", cdp_ws_url: "ws://kernel/abc" });
  });

  test("passes through stealth / headless / profile / proxyId options", async () => {
    nextResponse = Response.json({ session_id: "s", cdp_ws_url: "ws://x" });
    await createKernelBrowser({
      timeoutSeconds: 60,
      stealth: true,
      headless: true,
      profile: { name: "gianluca-logged-in", save_changes: true },
      proxyId: "proxy-eu",
    });
    expect(calls[0]!.body).toEqual({
      timeout_seconds: 60,
      stealth: true,
      headless: true,
      profile: { name: "gianluca-logged-in", save_changes: true },
      proxy_id: "proxy-eu",
    });
  });

  test("omits optional fields when not provided (no keys with undefined values)", async () => {
    // Regression guard: the wire shape must not include keys whose values
    // are undefined — some REST backends reject those with 400.
    nextResponse = Response.json({ session_id: "s", cdp_ws_url: "ws://x" });
    await createKernelBrowser({ timeoutSeconds: 120 });
    expect(calls[0]!.body).toEqual({ timeout_seconds: 120 });
    // Explicit: no stealth, headless, profile, or proxy_id fields.
    expect(Object.keys(calls[0]!.body as object).sort()).toEqual(["timeout_seconds"]);
  });

  test("non-2xx response throws with status + body text", async () => {
    nextResponse = new Response("quota exceeded", { status: 429 });
    await expect(createKernelBrowser()).rejects.toThrow(
      /kernel\.sh create failed \(429\).*quota exceeded/,
    );
  });

  test("missing KERNEL_API_KEY throws before fetch is called", async () => {
    delete process.env.KERNEL_API_KEY;
    await expect(createKernelBrowser()).rejects.toThrow(/KERNEL_API_KEY is not set/);
    expect(calls).toHaveLength(0);
  });
});

// ── deleteKernelBrowser ────────────────────────────────────────────────────

describe("deleteKernelBrowser", () => {
  test("DELETE /browsers/<id> with the bearer token; URL-encodes the id", async () => {
    nextResponse = new Response(null, { status: 204 });
    await deleteKernelBrowser("sess/with slashes");

    expect(calls).toHaveLength(1);
    expect(calls[0]!.method).toBe("DELETE");
    expect(calls[0]!.url).toBe("https://api.onkernel.com/browsers/sess%2Fwith%20slashes");
    expect(calls[0]!.headers.get("authorization")).toBe("Bearer test-key-xyz");
  });

  test("204 success resolves without throwing", async () => {
    nextResponse = new Response(null, { status: 204 });
    await expect(deleteKernelBrowser("s1")).resolves.toBeUndefined();
  });

  test("404 is treated as already-gone (no throw)", async () => {
    // Kernel sessions auto-delete after idle timeout; a racing DELETE may
    // hit 404. Cleanup code calls this fire-and-forget and a throw here
    // would surface as a confusing error in the server logs.
    nextResponse = new Response("not found", { status: 404 });
    await expect(deleteKernelBrowser("already-gone")).resolves.toBeUndefined();
  });

  test("other non-2xx responses throw with status + body", async () => {
    nextResponse = new Response("internal", { status: 500 });
    await expect(deleteKernelBrowser("s1")).rejects.toThrow(
      /kernel\.sh delete failed \(500\).*internal/,
    );
  });
});

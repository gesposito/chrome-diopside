import { describe, test, expect, beforeEach, afterEach } from "bun:test";
import { cleanupSession, handleWsMessage, parseArgs, send, type WsSession } from "./server.ts";

// ── Fixtures ───────────────────────────────────────────────────────────────

/**
 * Minimal captured-send WS. Every call appends the parsed payload to `sent`.
 * `data` mirrors Bun's `ServerWebSocket<WsSession>.data` (per-connection state).
 */
function mockWs(data: WsSession) {
  const sent: Array<Record<string, unknown>> = [];
  return {
    sent,
    data,
    send(raw: string) {
      sent.push(JSON.parse(raw));
    },
  };
}

function emptySession(): WsSession {
  return {
    adapter: null,
    ownedView: null,
    proxyResponder: null,
    kernelSessionId: null,
  };
}

// ── send() ─────────────────────────────────────────────────────────────────

describe("send()", () => {
  test("serializes payload as JSON and forwards once", () => {
    const calls: string[] = [];
    const ws = { send: (raw: string) => calls.push(raw) };
    send(ws, { type: "prediction", tool: "Page.reload", latencyMs: 42 });
    expect(calls).toHaveLength(1);
    expect(JSON.parse(calls[0]!)).toEqual({
      type: "prediction",
      tool: "Page.reload",
      latencyMs: 42,
    });
  });

  test("null / undefined / nested values survive round-trip", () => {
    const calls: string[] = [];
    const ws = { send: (raw: string) => calls.push(raw) };
    send(ws, { a: null, b: { c: 1 }, d: [true, false] });
    expect(JSON.parse(calls[0]!)).toEqual({ a: null, b: { c: 1 }, d: [true, false] });
  });
});

// ── parseArgs() ────────────────────────────────────────────────────────────

describe("parseArgs()", () => {
  const realArgv = process.argv;
  const realCdpModel = process.env.CDP_MODEL;
  const realPort = process.env.PORT;

  beforeEach(() => {
    // Scrub env so defaults are observable. Individual tests set what
    // they need.
    delete process.env.CDP_MODEL;
    delete process.env.PORT;
  });
  afterEach(() => {
    process.argv = realArgv;
    if (realCdpModel !== undefined) process.env.CDP_MODEL = realCdpModel;
    else delete process.env.CDP_MODEL;
    if (realPort !== undefined) process.env.PORT = realPort;
    else delete process.env.PORT;
  });

  function withArgv<T>(argv: string[], fn: () => T): T {
    // parseArgs slices from index 2 (Node convention): [bun, script, ...flags].
    process.argv = ["bun", "server.ts", ...argv];
    return fn();
  }

  test("bare call returns the documented defaults", () => {
    const config = withArgv([], () => parseArgs());
    expect(config).toEqual({
      model: "gesposito/chrome-diopside-onnx",
      port: 3765,
      toolsPath: expect.stringContaining("dataset/formatted/tools.json"),
    });
  });

  test("CDP_MODEL env override applies when no --model flag", () => {
    process.env.CDP_MODEL = "user/custom-onnx";
    const config = withArgv([], () => parseArgs());
    expect(config.model).toBe("user/custom-onnx");
  });

  test("PORT env override applies when no --port flag", () => {
    process.env.PORT = "4000";
    const config = withArgv([], () => parseArgs());
    expect(config.port).toBe(4000);
  });

  test("--model overrides both default and env", () => {
    process.env.CDP_MODEL = "env/model";
    const config = withArgv(["--model", "cli/model"], () => parseArgs());
    expect(config.model).toBe("cli/model");
  });

  test("--port coerces to number", () => {
    const config = withArgv(["--port", "4567"], () => parseArgs());
    expect(config.port).toBe(4567);
    expect(typeof config.port).toBe("number");
  });

  test("--release is captured unmodified", () => {
    const config = withArgv(["--release", "v22"], () => parseArgs());
    expect(config.release).toBe("v22");
  });

  test("--tools uses the provided absolute path verbatim", () => {
    const config = withArgv(["--tools", "/tmp/tools.json"], () => parseArgs());
    expect(config.toolsPath).toBe("/tmp/tools.json");
  });

  test("mixed flags combine correctly and order-independently", () => {
    const a = withArgv(
      ["--model", "m", "--port", "5000", "--release", "v1", "--tools", "/t.json"],
      () => parseArgs(),
    );
    const b = withArgv(
      ["--tools", "/t.json", "--release", "v1", "--port", "5000", "--model", "m"],
      () => parseArgs(),
    );
    expect(a).toEqual(b);
  });

  test("unknown flags are ignored silently", () => {
    // The CLI is small; arg-parsing complaints belong in --help output, not
    // in errors for typos. Test the current forgiving behavior.
    const config = withArgv(["--what", "--never"], () => parseArgs());
    expect(config.model).toBe("gesposito/chrome-diopside-onnx");
    expect(config.port).toBe(3765);
  });
});

// ── cleanupSession() ───────────────────────────────────────────────────────

describe("cleanupSession()", () => {
  test("no-op on an empty session (all nulls)", async () => {
    const session = emptySession();
    await cleanupSession(session);
    expect(session.adapter).toBeNull();
    expect(session.ownedView).toBeNull();
    expect(session.proxyResponder).toBeNull();
    expect(session.kernelSessionId).toBeNull();
  });

  test("closes the adapter and nulls all handles", async () => {
    let closed = false;
    const session: WsSession = {
      ...emptySession(),
      adapter: {
        async cdp() {
          return undefined;
        },
        async close() {
          closed = true;
        },
      },
      proxyResponder: () => {
        // used to exist, gets nulled
      },
    };
    await cleanupSession(session);
    expect(closed).toBe(true);
    expect(session.adapter).toBeNull();
    expect(session.proxyResponder).toBeNull();
  });

  test("swallows errors thrown by adapter.close() and still nulls state", async () => {
    // Cleanup runs on WS disconnect — a throwing adapter close must not
    // leave the session half-torn-down or escape the promise chain.
    const session: WsSession = {
      ...emptySession(),
      adapter: {
        async cdp() {
          return undefined;
        },
        async close() {
          throw new Error("transport already gone");
        },
      },
    };
    await expect(cleanupSession(session)).resolves.toBeUndefined();
    expect(session.adapter).toBeNull();
  });

  test("skips adapter.close when adapter has no close method (optional)", async () => {
    // CdpAdapter.close is optional per the interface (webviewAdapter
    // doesn't define one). Cleanup must handle that without crashing.
    const session: WsSession = {
      ...emptySession(),
      adapter: {
        async cdp() {
          return undefined;
        },
      },
    };
    await expect(cleanupSession(session)).resolves.toBeUndefined();
    expect(session.adapter).toBeNull();
  });
});

// ── handleWsMessage() ──────────────────────────────────────────────────────

describe("handleWsMessage() / dispatch", () => {
  // A ServerState stub — `handleWsMessage` only passes it into downstream
  // handlers we're deliberately NOT covering here. None of the message types
  // in these tests reach code that dereferences it.
  const serverState: any = {};

  test("malformed JSON → parse error chunk", async () => {
    const ws = mockWs(emptySession());
    await handleWsMessage(ws, "<not json>", serverState);
    expect(ws.sent).toHaveLength(1);
    expect(ws.sent[0]).toEqual({
      type: "error",
      where: "parse",
      message: "invalid JSON",
    });
  });

  test("unknown message type → dispatch error with the offending type name", async () => {
    const ws = mockWs(emptySession());
    await handleWsMessage(ws, JSON.stringify({ type: "bogus" }), serverState);
    expect(ws.sent[0]).toEqual({
      type: "error",
      where: "dispatch",
      message: "unknown message type: bogus",
    });
  });

  test("cdp-response routes to session.proxyResponder when set", async () => {
    const routed: Array<Record<string, unknown>> = [];
    const session: WsSession = {
      ...emptySession(),
      proxyResponder: (msg) => routed.push(msg),
    };
    const ws = mockWs(session);
    await handleWsMessage(
      ws,
      JSON.stringify({ type: "cdp-response", id: 7, result: { ok: true } }),
      serverState,
    );
    expect(routed).toEqual([{ type: "cdp-response", id: 7, result: { ok: true } }]);
    // And no errors or other output.
    expect(ws.sent).toEqual([]);
  });

  test("cdp-response with no proxyResponder is a silent no-op", async () => {
    // Sessions using webview/remote adapters have no proxyResponder. A late
    // cdp-response from a confused client must not crash.
    const ws = mockWs(emptySession());
    await expect(
      handleWsMessage(
        ws,
        JSON.stringify({ type: "cdp-response", id: 1, result: "ok" }),
        serverState,
      ),
    ).resolves.toBeUndefined();
    expect(ws.sent).toEqual([]);
  });

  test("cdp-response carrying an error still routes to the proxy responder", async () => {
    const routed: Array<Record<string, unknown>> = [];
    const session: WsSession = {
      ...emptySession(),
      proxyResponder: (msg) => routed.push(msg),
    };
    const ws = mockWs(session);
    await handleWsMessage(
      ws,
      JSON.stringify({ type: "cdp-response", id: 9, error: "extension disconnected" }),
      serverState,
    );
    expect(routed[0]).toEqual({
      type: "cdp-response",
      id: 9,
      error: "extension disconnected",
    });
  });
});

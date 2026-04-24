#!/usr/bin/env bun
/**
 * Inference service for the CDP fine-tune.
 *
 * Loads the model + tools catalog once at startup; serves:
 *   GET  /health      — liveness check
 *   POST /infer       — stateless inference: { userText } → { prediction }
 *
 * Future iterations add a WebSocket endpoint that pairs inference with
 * grounding + execution via a pluggable CdpAdapter (local webview, remote
 * Chrome over WS, or proxy to a Chrome extension's chrome.debugger). See
 * src/cdp/adapter.ts for the adapter abstraction.
 *
 * Usage:
 *   bun run serve
 *   PORT=4000 bun run serve
 *   CDP_MODEL=gesposito/chrome-diopside-onnx bun run serve
 *   bun run serve --release v20
 */

import { join } from "node:path";
import {
  SYSTEM_MSG,
  loadModels,
  makeProgressLogger,
  selectTools,
  generate,
  type InferenceHandle,
  type ParsedToolCall,
} from "./inference.ts";
import { loadRelease } from "./releases.ts";
import { groundToolCall } from "./grounding.ts";
import { splitIntoSteps } from "./split-prompt.ts";
import { transcribe as whisperTranscribe } from "./whisper.ts";
import type { CdpAdapter } from "./cdp/adapter.ts";
import { webviewAdapter } from "./cdp/webview.ts";
import { remoteAdapter } from "./cdp/remote.ts";
import { proxyAdapter, type ProxyAdapter } from "./cdp/proxy.ts";
import { createBrowser, closeBrowser } from "./browser.ts";
import {
  createKernelBrowser,
  deleteKernelBrowser,
  type CreateBrowserOptions as KernelOptions,
} from "./kernel.ts";

const ROOT = join(import.meta.dirname, "..");
const DEFAULT_MODEL = "gesposito/chrome-diopside-onnx";
const DEFAULT_TOOLS_PATH = join(ROOT, "dataset", "formatted", "tools.json");

interface Config {
  model: string;
  release?: string;
  port: number;
  toolsPath: string;
}

export function parseArgs(): Config {
  const config: Config = {
    model: process.env.CDP_MODEL ?? DEFAULT_MODEL,
    port: Number(process.env.PORT ?? 3765),
    toolsPath: DEFAULT_TOOLS_PATH,
  };
  const argv = process.argv.slice(2);
  for (let i = 0; i < argv.length; i++) {
    switch (argv[i]) {
      case "--model":
        config.model = argv[++i] ?? config.model;
        break;
      case "--release":
        config.release = argv[++i];
        break;
      case "--port":
        config.port = Number(argv[++i] ?? config.port);
        break;
      case "--tools":
        config.toolsPath = argv[++i] ?? config.toolsPath;
        break;
      case "-h":
      case "--help":
        console.log(
          "Usage: bun run serve [options]\n\n" +
            "Options:\n" +
            "  --model <id>       HF model (default: gesposito/chrome-diopside-onnx)\n" +
            "  --release <name>   Pin ONNX + tokenizer SHAs from releases/<name>.json\n" +
            "  --port <n>         HTTP port (default: 3765, or PORT env)\n" +
            "  --tools <path>     Tools catalog JSON (default: dataset/formatted/tools.json)\n",
        );
        process.exit(0);
    }
  }
  return config;
}

// ── Inference state (loaded once at startup) ───────────────────────────────

export interface ServerState {
  handle: InferenceHandle;
  tools: unknown[];
  toolsPath: string;
  model: string;
  revision?: string;
  startedAt: string;
}

let state: ServerState | null = null;

async function init(config: Config): Promise<ServerState> {
  let modelId = config.model;
  let revision: string | undefined;
  let baseTokenizerRevision: string | undefined;
  if (config.release) {
    const release = await loadRelease(config.release);
    modelId = release.onnx.repo;
    revision = release.onnx.sha ?? undefined;
    baseTokenizerRevision = release.base_model.sha ?? undefined;
    console.error(`Release ${release.name} → ${modelId}@${revision?.slice(0, 8) ?? "HEAD"}`);
  }

  console.error("Loading inference model...");
  const handle = await loadModels(
    modelId,
    join(ROOT, "outputs", "hf-cache"),
    makeProgressLogger(),
    { revision, baseTokenizerRevision },
  );
  const tools = JSON.parse(await Bun.file(config.toolsPath).text()) as unknown[];
  console.error(`Loaded ${tools.length} tools from ${config.toolsPath}`);
  return {
    handle,
    tools,
    toolsPath: config.toolsPath,
    model: modelId,
    revision,
    startedAt: new Date().toISOString(),
  };
}

// ── Handlers ───────────────────────────────────────────────────────────────

interface InferBody {
  userText: string;
  numTools?: number;
  maxTokens?: number;
}

export async function handleInfer(req: Request, s: ServerState): Promise<Response> {
  let body: InferBody;
  try {
    body = (await req.json()) as InferBody;
  } catch {
    return new Response("invalid JSON body", { status: 400 });
  }
  if (!body.userText || typeof body.userText !== "string") {
    return new Response("userText required (string)", { status: 400 });
  }

  const tools = await selectTools(
    body.userText,
    s.tools,
    body.numTools ?? 8,
    s.handle,
    s.toolsPath,
  );
  const messages = [
    { role: "developer", content: SYSTEM_MSG },
    { role: "user", content: body.userText },
  ];
  const result = await generate(messages, tools, s.handle, body.maxTokens ?? 256);

  return Response.json({
    prediction: result.toolCalls[0] ?? null,
    raw: result.raw,
    latencyMs: Math.round(result.latencyMs),
  });
}

export function handleHealth(s: ServerState): Response {
  return Response.json({
    ok: true,
    model: s.model,
    revision: s.revision ?? null,
    startedAt: s.startedAt,
    toolsLoaded: s.tools.length,
  });
}

// ── WebSocket: full inference → ground → execute pipeline ──────────────────

/**
 * Per-connection state. The adapter is pluggable: local Bun.WebView (owned
 * by the server), remote Chrome over WS, or — eventually — a proxy back to
 * a Chrome extension running chrome.debugger.
 */
export interface WsSession {
  adapter: CdpAdapter | null;
  ownedView: InstanceType<typeof Bun.WebView> | null;
  /**
   * When the adapter is a ProxyAdapter (the client is a Chrome extension
   * forwarding CDP over the same WS), incoming `cdp-response` messages
   * have to be routed here so pending `adapter.cdp(...)` promises resolve.
   * Non-null iff the adapter is a proxy.
   */
  proxyResponder: null | ((msg: { id: number; result?: unknown; error?: string }) => void);
  /**
   * Kernel.sh session_id when this WS's adapter was minted by calling the
   * Kernel REST API (target: "kernel"). Used to DELETE the remote session
   * on WS close so we don't leak sessions past the idle timeout.
   */
  kernelSessionId: string | null;
}

type ClientMessage =
  | {
      type: "init";
      target?: string;
      initialUrl?: string;
      kernelOptions?: KernelOptions;
    }
  | {
      type: "user-text";
      text: string;
      msgId?: string;
      numTools?: number;
      maxTokens?: number;
    }
  | {
      type: "cdp-response";
      id: number;
      result?: unknown;
      error?: string;
    }
  | {
      // Mono 16 kHz Float32 PCM, base64-encoded as raw little-endian f32
      // bytes (4 bytes/sample). The extension decodes the VAD audio to
      // Float32Array, base64's the backing buffer, and ships it here —
      // server responds with `transcription` / `transcription-error`.
      // `task` toggles Whisper's translate mode (source → English).
      type: "transcribe";
      id: string;
      audioBase64: string;
      task?: "transcribe" | "translate";
    };

export function send(ws: { send(data: string): unknown }, payload: Record<string, unknown>): void {
  ws.send(JSON.stringify(payload));
}

export async function cleanupSession(session: WsSession): Promise<void> {
  if (session.adapter?.close) {
    await session.adapter.close().catch(() => {});
  }
  if (session.ownedView) {
    try {
      closeBrowser(session.ownedView);
    } catch {}
  }
  if (session.kernelSessionId) {
    // Fire-and-forget DELETE: by the time we're cleaning up, the user is
    // gone and we don't want to block close. Failures (404, network) are
    // logged for visibility but can't be surfaced to a disconnected client.
    const id = session.kernelSessionId;
    deleteKernelBrowser(id).catch((err: unknown) => {
      console.error(`[kernel] delete ${id} failed:`, err);
    });
  }
  session.adapter = null;
  session.ownedView = null;
  session.proxyResponder = null;
  session.kernelSessionId = null;
}

export async function handleInit(
  ws: { send(data: string): unknown },
  msg: { target?: string; initialUrl?: string; kernelOptions?: KernelOptions },
  session: WsSession,
): Promise<void> {
  // A re-init on the same connection replaces the previous adapter.
  await cleanupSession(session);

  try {
    if (msg.target === "proxy") {
      // Client (e.g. Chrome extension) will handle CDP calls itself via
      // chrome.debugger. Server sends `cdp-call` messages; client replies
      // with `cdp-response`. We don't own a browser here.
      const proxy: ProxyAdapter = proxyAdapter(ws);
      session.adapter = proxy;
      session.proxyResponder = proxy.handleResponse;
      send(ws, { type: "ready", target: "proxy" });
    } else if (msg.target === "kernel") {
      // Server mints a fresh kernel.sh browser (using KERNEL_API_KEY that
      // stays on the server) and pipes its `cdp_ws_url` into remoteAdapter.
      // The session_id is tracked so cleanupSession can DELETE it — otherwise
      // sessions hang until the idle timeout fires.
      const browser = await createKernelBrowser(msg.kernelOptions);
      session.kernelSessionId = browser.session_id;
      session.adapter = await remoteAdapter(browser.cdp_ws_url, { attachToPage: true });
      send(ws, {
        type: "ready",
        target: "kernel",
        sessionId: browser.session_id,
        liveViewUrl: browser.browser_live_view_url ?? null,
      });
    } else if (msg.target && typeof msg.target === "string") {
      // Bring-your-own remote CDP URL (headless Chrome in Docker, CI farm, …).
      session.adapter = await remoteAdapter(msg.target);
      send(ws, { type: "ready", target: msg.target });
    } else {
      // Server owns a local Bun.WebView. Default URL keeps AX tree meaningful.
      const view = await createBrowser({
        initialUrl: msg.initialUrl ?? "about:blank",
      });
      session.ownedView = view;
      session.adapter = webviewAdapter(view);
      send(ws, { type: "ready", target: "webview" });
    }
  } catch (err) {
    send(ws, {
      type: "error",
      where: "init",
      message: err instanceof Error ? err.message : String(err),
    });
  }
}

export async function handleUserText(
  ws: { send(data: string): unknown },
  msg: { text: string; msgId?: string; numTools?: number; maxTokens?: number },
  session: WsSession,
  s: ServerState,
): Promise<void> {
  // Each user-text turn is a stream of chunks (prediction → grounding →
  // execution) terminated by a `done` envelope. `msgId` lets clients with
  // multiple in-flight turns (or concurrent transports like @ai-sdk/react's
  // useChat) correlate chunks to the originating message. Client-supplied
  // ids are trusted; if absent we mint one so the terminator still round-
  // trips something identifiable.
  //
  // Compound prompts ("open a new tab then go to github") are split into
  // sub-prompts on explicit connectives (see `splitIntoSteps`) and each
  // sub-prompt runs its own prediction → grounding → execution pipeline
  // sequentially, sharing the session + msgId. Per-step chunks carry a
  // `step` index so the client can namespace their data-part ids. The
  // turn ends with one `done` after all steps complete. This is a shallow,
  // model-free decomposition intended to tide us over until the fine-tune
  // supports true multi-step output (at which point this can be removed —
  // see `splitIntoSteps`'s doc).
  const msgId = msg.msgId ?? crypto.randomUUID();
  try {
    if (!session.adapter) {
      send(ws, {
        type: "error",
        where: "user-text",
        msgId,
        message: "session not initialized — send {type: 'init'} first",
      });
      return;
    }
    if (!msg.text || typeof msg.text !== "string") {
      send(ws, {
        type: "error",
        where: "user-text",
        msgId,
        message: "text required (string)",
      });
      return;
    }

    const steps = splitIntoSteps(msg.text);
    for (let step = 0; step < steps.length; step++) {
      const subText = steps[step]!;
      const ok = await runSubStep(ws, session, s, msg, msgId, step, subText);
      if (!ok) break; // stop on error / empty prediction so later steps don't
      // run against a broken intermediate state
    }
  } catch (err) {
    // Pipeline-level throw (e.g. inference / grounding failure). The per-
    // step try/catches above cover expected failure points; this is a
    // safety net so clients receive an `error` chunk before `done`
    // instead of a bare empty turn.
    send(ws, {
      type: "error",
      where: "user-text",
      msgId,
      message: err instanceof Error ? err.message : String(err),
    });
  } finally {
    send(ws, { type: "done", msgId });
  }
}

/**
 * Run one sub-step of a (possibly compound) user turn: inference → grounding
 * → execution. Emits `prediction` / `grounding` / `execution` chunks tagged
 * with `step` so the client can namespace data-part ids per step.
 *
 * Returns `true` when the step finished normally (including a failed
 * execution — the model's tool pick was legitimate, the CDP call just
 * couldn't run) and `false` when the turn should abort before later steps
 * (no tool parsed — continuing would run with stale intent).
 */
async function runSubStep(
  ws: { send(data: string): unknown },
  session: WsSession,
  s: ServerState,
  msg: { numTools?: number; maxTokens?: number },
  msgId: string,
  step: number,
  text: string,
): Promise<boolean> {
  const adapter = session.adapter;
  if (!adapter) return false;

  // ── Inference ──
  const tools = await selectTools(text, s.tools, msg.numTools ?? 8, s.handle, s.toolsPath);
  const messages = [
    { role: "developer", content: SYSTEM_MSG },
    { role: "user", content: text },
  ];
  const result = await generate(messages, tools, s.handle, msg.maxTokens ?? 256);
  const prediction: ParsedToolCall | undefined = result.toolCalls[0];

  send(ws, {
    type: "prediction",
    msgId,
    step,
    tool: prediction?.name ?? null,
    arguments: prediction?.arguments ?? null,
    raw: result.raw,
    latencyMs: Math.round(result.latencyMs),
  });

  if (!prediction) {
    send(ws, {
      type: "error",
      where: "user-text",
      msgId,
      step,
      message: "no tool call parsed from model output",
    });
    return false;
  }

  // ── Grounding ──
  const grounded = await groundToolCall(text, prediction, adapter);
  send(ws, {
    type: "grounding",
    msgId,
    step,
    grounded: grounded.grounded,
    reason: grounded.reason ?? null,
    tool: grounded.call.name,
    arguments: grounded.call.arguments,
  });

  // ── Execution ──
  const start = performance.now();
  try {
    const execResult = await executeCall(
      adapter,
      grounded.call.name,
      grounded.call.arguments as Record<string, unknown>,
    );
    send(ws, {
      type: "execution",
      msgId,
      step,
      ok: true,
      result: execResult,
      latencyMs: Math.round(performance.now() - start),
    });
  } catch (err) {
    send(ws, {
      type: "execution",
      msgId,
      step,
      ok: false,
      error: err instanceof Error ? err.message : String(err),
      latencyMs: Math.round(performance.now() - start),
    });
  }
  return true;
}

/**
 * Invoke a CDP tool, applying runtime-only protocol fixups the fine-tune
 * doesn't produce on its own.
 *
 * Click completion: the model emits a single `Input.dispatchMouseEvent` with
 * `type: "mousePressed"`, but page click handlers fire on the `click` DOM
 * event, which requires a matching `mouseReleased` on the same coordinates.
 * We dispatch the release right after the press so the extension / try flow
 * produces real clicks. Release errors are ignored — if the tab closed mid-
 * click the press is what mattered anyway, and surfacing the release failure
 * would mask the user-visible success of the press.
 *
 * Key release: same shape for `Input.dispatchKeyEvent` — the model emits a
 * bare `keyDown` (or `rawKeyDown`), but SPA key handlers that pair keydown
 * with keyup (and the browser's own stuck-key tracking) expect a release.
 * Form submits on Enter fire on keydown so this rarely changes user-visible
 * behavior, but leaving the key logically held causes flakiness on reuse.
 *
 * Not applied in `scripts/eval-exec.ts` by default: it'd shift the baseline
 * (both expected and predicted press calls would now have side effects) and
 * require re-running `bun run eval:baseline`. See the note there.
 */
export async function executeCall(
  adapter: CdpAdapter,
  name: string,
  args: Record<string, unknown>,
): Promise<unknown> {
  const result = await adapter.cdp(name, args);
  if (name === "Input.dispatchMouseEvent" && args.type === "mousePressed") {
    await adapter.cdp(name, { ...args, type: "mouseReleased" }).catch(() => {});
  }
  if (
    name === "Input.dispatchKeyEvent" &&
    (args.type === "keyDown" || args.type === "rawKeyDown")
  ) {
    await adapter.cdp(name, { ...args, type: "keyUp" }).catch(() => {});
  }
  return result;
}

export async function handleTranscribe(
  ws: { send(data: string): unknown },
  msg: {
    type: "transcribe";
    id: string;
    audioBase64: string;
    task?: "transcribe" | "translate";
  },
): Promise<void> {
  try {
    // base64 → Uint8Array → Float32Array (reinterpret the bytes as f32 LE).
    // The extension sends the raw `Float32Array.buffer` as base64 so the
    // bytes line up directly; no resampling or format coercion here.
    const bytes = Buffer.from(msg.audioBase64, "base64");
    const audio = new Float32Array(bytes.buffer, bytes.byteOffset, bytes.byteLength / 4);
    const text = await whisperTranscribe(audio, { task: msg.task });
    send(ws, { type: "transcription", id: msg.id, text });
  } catch (err) {
    const message = err instanceof Error ? err.message : String(err);
    console.error(`[whisper] transcribe error (id=${msg.id}):`, err);
    send(ws, { type: "transcription-error", id: msg.id, message });
  }
}

export async function handleWsMessage(
  ws: { send(data: string): unknown; data: WsSession },
  raw: string,
  s: ServerState,
): Promise<void> {
  let msg: ClientMessage;
  try {
    msg = JSON.parse(raw) as ClientMessage;
  } catch {
    send(ws, {
      type: "error",
      where: "parse",
      message: "invalid JSON",
    });
    return;
  }
  switch (msg.type) {
    case "init":
      await handleInit(ws, msg, ws.data);
      return;
    case "user-text":
      await handleUserText(ws, msg, ws.data, s);
      return;
    case "cdp-response":
      // Proxy adapter is waiting on this id. Route to it; no-op if there's
      // no proxy responder (e.g. the session uses webview/remote adapters).
      ws.data.proxyResponder?.(msg);
      return;
    case "transcribe":
      await handleTranscribe(ws, msg);
      return;
    default:
      send(ws, {
        type: "error",
        where: "dispatch",
        message: `unknown message type: ${(msg as { type: string }).type}`,
      });
  }
}

// ── Main ───────────────────────────────────────────────────────────────────

async function main() {
  const config = parseArgs();
  state = await init(config);

  Bun.serve<WsSession>({
    port: config.port,
    async fetch(req, server) {
      const s = state;
      if (!s) return new Response("not ready", { status: 503 });
      const url = new URL(req.url);
      if (url.pathname === "/health") return handleHealth(s);
      if (url.pathname === "/infer" && req.method === "POST") {
        return handleInfer(req, s);
      }
      if (url.pathname === "/ws") {
        const session: WsSession = {
          adapter: null,
          ownedView: null,
          proxyResponder: null,
          kernelSessionId: null,
        };
        if (server.upgrade(req, { data: session })) return undefined;
        return new Response("WebSocket upgrade failed", { status: 400 });
      }
      return new Response("not found", { status: 404 });
    },
    websocket: {
      async message(ws, raw) {
        const s = state;
        if (!s) {
          send(ws, { type: "error", message: "server not ready" });
          return;
        }
        await handleWsMessage(ws, String(raw), s);
      },
      async close(ws) {
        await cleanupSession(ws.data);
      },
    },
  });

  console.error(`\nServing on http://localhost:${config.port}`);
  console.error(`  GET  /health   liveness + loaded model metadata`);
  console.error(`  POST /infer    { userText } → { prediction, raw, latencyMs }`);
  console.error(
    `  WS   /ws       stateful session: init → user-text → (prediction/grounding/execution)`,
  );
}

if (import.meta.main) {
  main().catch((err) => {
    console.error("Fatal:", err);
    process.exit(1);
  });
}

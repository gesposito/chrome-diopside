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
} from "./inference.ts";
import { loadRelease } from "./releases.ts";

const ROOT = join(import.meta.dirname, "..");
const DEFAULT_MODEL = "gesposito/chrome-diopside-onnx";
const DEFAULT_TOOLS_PATH = join(ROOT, "dataset", "formatted", "tools.json");

interface Config {
  model: string;
  release?: string;
  port: number;
  toolsPath: string;
}

function parseArgs(): Config {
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

interface ServerState {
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

async function handleInfer(req: Request, s: ServerState): Promise<Response> {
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

function handleHealth(s: ServerState): Response {
  return Response.json({
    ok: true,
    model: s.model,
    revision: s.revision ?? null,
    startedAt: s.startedAt,
    toolsLoaded: s.tools.length,
  });
}

// ── Main ───────────────────────────────────────────────────────────────────

async function main() {
  const config = parseArgs();
  state = await init(config);

  Bun.serve({
    port: config.port,
    async fetch(req) {
      const s = state;
      if (!s) return new Response("not ready", { status: 503 });
      const url = new URL(req.url);
      if (url.pathname === "/health") return handleHealth(s);
      if (url.pathname === "/infer" && req.method === "POST") {
        return handleInfer(req, s);
      }
      return new Response("not found", { status: 404 });
    },
  });

  console.error(`\nServing on http://localhost:${config.port}`);
  console.error(`  GET  /health   liveness + loaded model metadata`);
  console.error(`  POST /infer    { userText } → { prediction, raw, latencyMs }`);
}

main().catch((err) => {
  console.error("Fatal:", err);
  process.exit(1);
});

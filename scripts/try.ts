#!/usr/bin/env bun
/**
 * Single-shot end-to-end: navigate to URL → infer → ground → execute.
 *
 * Useful for "does the model + grounding actually do the right thing on a
 * real page?" without the overhead of the full eval harness.
 *
 * Usage:
 *   bun run try --url https://example.com "click the more info button"
 *   bun run try --url https://example.com "click submit" --no-execute
 *   bun run try --url https://example.com "click login" --no-ground
 *   bun run try --url https://example.com "click ok" --release v19
 */

import { readFileSync } from "node:fs";
import { join } from "node:path";
import {
  SYSTEM_MSG,
  loadModels,
  makeProgressLogger,
  selectTools,
  generate,
} from "../src/inference.ts";
import { loadRelease } from "../src/releases.ts";
import { groundToolCall } from "../src/grounding.ts";
import { createBrowser, executeCdp, closeBrowser } from "../src/browser.ts";

const ROOT = join(import.meta.dirname, "..");
const DEFAULT_MODEL = "gesposito/chrome-diopside-onnx";
const DEFAULT_TOOLS_PATH = join(ROOT, "dataset", "formatted", "tools.json");

interface CliArgs {
  message?: string;
  url: string;
  model: string;
  release?: string;
  toolsPath: string;
  noGround: boolean;
  noExecute: boolean;
}

function parseArgs(): CliArgs {
  const args: CliArgs = {
    model: process.env.CDP_MODEL ?? DEFAULT_MODEL,
    url: "about:blank",
    toolsPath: DEFAULT_TOOLS_PATH,
    noGround: false,
    noExecute: false,
  };

  const argv = process.argv.slice(2);
  for (let i = 0; i < argv.length; i++) {
    const flag = argv[i];
    switch (flag) {
      case "--url":
        args.url = argv[++i] ?? args.url;
        break;
      case "--model":
        args.model = argv[++i] ?? args.model;
        break;
      case "--release":
        args.release = argv[++i];
        break;
      case "--tools":
        args.toolsPath = argv[++i] ?? args.toolsPath;
        break;
      case "--no-ground":
        args.noGround = true;
        break;
      case "--no-execute":
        args.noExecute = true;
        break;
      case "-h":
      case "--help":
        console.log(
          "Usage: bun run try --url <url> <message> [options]\n\n" +
            "Options:\n" +
            "  --url <url>         Page to navigate before inference (default: about:blank)\n" +
            "  --model <id>        HF model (default: gesposito/chrome-diopside-onnx)\n" +
            "  --release <name>    Pin ONNX + tokenizer SHAs from releases/<name>.json\n" +
            "  --tools <path>      Tools JSON (default: dataset/formatted/tools.json)\n" +
            "  --no-ground         Skip AX-tree grounding, keep model's raw coords\n" +
            "  --no-execute        Print everything, skip CDP execution\n",
        );
        process.exit(0);
      default:
        if (flag && !flag.startsWith("-")) {
          args.message = flag;
        }
    }
  }
  return args;
}

async function main() {
  const args = parseArgs();
  if (!args.message) {
    console.error("Error: provide a message (e.g. 'click the submit button')");
    process.exit(1);
  }

  // Resolve release → modelId + pinned revisions
  let modelId = args.model;
  let revision: string | undefined;
  let baseTokenizerRevision: string | undefined;
  if (args.release) {
    const release = await loadRelease(args.release);
    modelId = release.onnx.repo;
    revision = release.onnx.sha ?? undefined;
    baseTokenizerRevision = release.base_model.sha ?? undefined;
    console.error(
      `Release ${release.name} → ${modelId}@${revision?.slice(0, 8) ?? "HEAD"}`,
    );
  }

  const allTools = JSON.parse(readFileSync(args.toolsPath, "utf-8"));
  console.error(`Message: ${args.message}`);
  console.error(`URL:     ${args.url}\n`);

  // Start model load + browser/navigate in parallel. Model load dominates
  // (~15-30s); browser nav is ~500ms.
  console.error("Loading model + navigating in parallel...");
  const [handle, view] = await Promise.all([
    loadModels(
      modelId,
      join(ROOT, "outputs", "hf-cache"),
      makeProgressLogger(),
      {
        revision,
        baseTokenizerRevision,
      },
    ),
    createBrowser({ initialUrl: args.url }),
  ]);

  try {
    // Infer
    const tools = await selectTools(
      args.message,
      allTools,
      8,
      handle,
      args.toolsPath,
    );
    const messages = [
      { role: "developer", content: SYSTEM_MSG },
      { role: "user", content: args.message },
    ];
    const result = await generate(messages, tools, handle, 256);
    if (result.toolCalls.length === 0) {
      console.error("\nNo tool call parsed from output:");
      console.error(result.raw.slice(0, 500));
      process.exit(1);
    }
    const prediction = result.toolCalls[0]!;

    console.log("\n── Prediction ──────────────────────────────");
    console.log(`tool:       ${prediction.name}`);
    console.log(`arguments:  ${JSON.stringify(prediction.arguments)}`);
    console.log(`latency:    ${Math.round(result.latencyMs)}ms`);

    // Ground
    let finalCall = prediction;
    if (!args.noGround) {
      const g = await groundToolCall(args.message, prediction, view);
      console.log("\n── Grounding ───────────────────────────────");
      console.log(
        `grounded:   ${g.grounded}${g.reason ? `  (${g.reason})` : ""}`,
      );
      if (g.grounded) {
        console.log(`rewritten:  ${JSON.stringify(g.call.arguments)}`);
      }
      finalCall = g.call;
    }

    // Execute
    if (!args.noExecute) {
      console.log("\n── Execution ───────────────────────────────");
      const exec = await executeCdp(view, finalCall.name, finalCall.arguments);
      console.log(`ok:         ${exec.ok}`);
      console.log(`latency:    ${Math.round(exec.latencyMs)}ms`);
      if (exec.error) console.log(`error:      ${exec.error}`);
      if (exec.data && Object.keys(exec.data).length > 0) {
        const preview = JSON.stringify(exec.data).slice(0, 200);
        console.log(`result:     ${preview}`);
      }
      // FUTURE: screenshot verification. `exec.ok` only means CDP accepted
      // the call — it doesn't prove the right element was clicked/focused.
      // To add visual verification:
      //   1. Sleep ~300ms so the UI update lands on-paint.
      //   2. `view.cdp("Page.captureScreenshot", { format: "png" })` →
      //      base64 PNG in `data`.
      //   3. `Bun.write(outputs/try/<ISO-timestamp>.png, Buffer.from(data, "base64"))`.
      //   4. Add `--screenshot <path>` override + `--no-screenshot` opt-out
      //      flags in parseArgs; print the saved path here.
      // Not enabled by default because payloads are ~200 KB each. Keep it
      // to `try.ts` — batch eval would generate 281 PNGs per run.
    }
  } finally {
    closeBrowser(view);
  }
}

main().catch((err) => {
  console.error("Fatal:", err);
  process.exit(1);
});

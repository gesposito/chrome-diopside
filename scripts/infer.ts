#!/usr/bin/env bun
/**
 * Run CDP tool-call inference locally.
 *
 * Uses @huggingface/transformers to load the ONNX model directly in Bun.
 * Core inference logic lives in src/inference.ts — this is the CLI wrapper.
 *
 * Usage:
 *   bun run infer "navigate to github.com"
 *   bun run infer "click the submit button" --num-tools 3
 *   echo "navigate to github.com" | bun run infer
 */

import { readFileSync, existsSync } from "node:fs";
import { join } from "node:path";
import {
  SYSTEM_MSG,
  loadModels,
  makeProgressLogger,
  selectTools,
  generate,
} from "../src/inference.ts";
import { loadRelease } from "../src/releases.ts";

const ROOT = join(import.meta.dirname, "..");
const DEFAULT_MODEL = "gesposito/chrome-diopside-onnx";
const DEFAULT_TOOLS_PATH = join(ROOT, "dataset", "formatted", "tools.json");

interface CliArgs {
  message?: string;
  model: string;
  toolsPath: string;
  numTools: number;
  maxTokens: number;
  release?: string;
}

function parseArgs(): CliArgs {
  const args: CliArgs = {
    model: process.env.CDP_MODEL ?? DEFAULT_MODEL,
    toolsPath: DEFAULT_TOOLS_PATH,
    numTools: 8,
    maxTokens: 256,
  };

  const argv = process.argv.slice(2);
  for (let i = 0; i < argv.length; i++) {
    switch (argv[i]) {
      case "--model":
        args.model = argv[++i] ?? args.model;
        break;
      case "--release":
        args.release = argv[++i];
        break;
      case "--tools":
        args.toolsPath = argv[++i] ?? args.toolsPath;
        break;
      case "--num-tools":
        args.numTools = Number(argv[++i]);
        break;
      case "--max-tokens":
        args.maxTokens = Number(argv[++i]);
        break;
      case "-h":
      case "--help":
        console.log(
          "Usage: bun run infer <message> [options]\n\n" +
            "Options:\n" +
            "  --model <id>        HF model (default: gesposito/chrome-diopside-onnx)\n" +
            "  --release <name>    Load pinned ONNX + tokenizer SHAs from releases/<name>.json\n" +
            "  --tools <path>      Tools JSON file (default: dataset/formatted/tools.json)\n" +
            "  --num-tools <n>     Max tools in prompt (default: 8)\n" +
            "  --max-tokens <n>    Max tokens to generate (default: 256)\n",
        );
        process.exit(0);
      default:
        if (argv[i] && !argv[i]!.startsWith("-")) {
          args.message = argv[i];
        }
    }
  }

  return args;
}

async function main() {
  const args = parseArgs();

  // Read message from arg or stdin
  let message = args.message;
  if (!message) {
    const chunks: Buffer[] = [];
    for await (const chunk of Bun.stdin.stream()) {
      chunks.push(Buffer.from(chunk));
    }
    message = Buffer.concat(chunks).toString().trim();
  }
  if (!message) {
    console.error("Error: provide a message as argument or via stdin");
    process.exit(1);
  }

  if (!existsSync(args.toolsPath)) {
    console.error(`Tools file not found: ${args.toolsPath}`);
    process.exit(1);
  }
  const allTools = JSON.parse(readFileSync(args.toolsPath, "utf-8"));

  console.error(`Message: ${message}\n`);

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

  const handle = await loadModels(
    modelId,
    join(ROOT, "outputs", "hf-cache"),
    makeProgressLogger(),
    { revision, baseTokenizerRevision },
  );

  const tools = await selectTools(
    message,
    allTools,
    args.numTools,
    handle,
    args.toolsPath,
  );

  console.error(`Tools: ${tools.map((t: any) => t.function.name).join(", ")}`);

  const messages = [
    { role: "developer", content: SYSTEM_MSG },
    { role: "user", content: message },
  ];

  const result = await generate(messages, tools, handle, args.maxTokens);

  if (result.toolCalls.length > 0) {
    const tc = result.toolCalls[0];
    console.log(
      JSON.stringify(
        {
          tool: tc.name,
          arguments: tc.arguments,
          latency_ms: Math.round(result.latencyMs),
        },
        null,
        2,
      ),
    );
  } else {
    console.error("No tool call parsed from output:");
    console.error(result.raw.slice(0, 500));
    process.exit(1);
  }
}

main().catch((err) => {
  console.error("Fatal:", err);
  process.exit(1);
});

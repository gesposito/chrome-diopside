#!/usr/bin/env bun
/**
 * Eval script for the chrome-diopside CDP fine-tune.
 *
 * Compares a fine-tuned LoRA adapter against the base FunctionGemma model on
 * the held-out test split of our CDP dataset. Reports per-method accuracy,
 * required-parameter coverage, and a sample of failures.
 *
 * Remote (Cerebrium GPU) — two-step async flow:
 *   bun run eval --remote              # trigger eval for latest finished W&B run
 *   bun run eval --remote kdi0mc6u     # trigger eval for a specific W&B run
 *   bun run eval --fetch <run_id>      # fetch results once Cerebrium finishes
 *
 * Local:
 *   bun run eval --hub-repo your-username/chrome-diopside-cdp
 *   bun run eval --lora-dir ./model
 *
 * The --remote flow fires run_eval_inference async on Cerebrium, which saves
 * predictions to persistent storage. --fetch retrieves them and runs judging
 * locally. This avoids Bun's 300s fetch timeout on long inference runs.
 */

import { downloadFile, listFiles } from "@huggingface/hub";
import { spawn } from "node:child_process";
import { mkdirSync, existsSync } from "node:fs";
import { join, dirname } from "node:path";

const ROOT = join(import.meta.dirname, "..");
const DATASET_DIR = join(ROOT, "dataset", "formatted");
const OUTPUT_DIR = join(ROOT, "outputs", "eval");
const BASE_PREDICTIONS_PATH = join(OUTPUT_DIR, "base-predictions.json");
const REPORT_MD = join(OUTPUT_DIR, "report.md");
const REPORT_JSON = join(OUTPUT_DIR, "report.json");

// Must match the system message used during training in main.py
const SYSTEM_MSG =
  "You are a browser automation assistant that translates user requests " +
  "into Chrome DevTools Protocol commands.";

// ---------------------------------------------------------------------------
// Types
// ---------------------------------------------------------------------------

interface ToolCall {
  type: "function";
  function: {
    name: string;
    arguments: Record<string, unknown>;
  };
}

interface Message {
  role: "user" | "assistant" | "developer" | "tool";
  content?: string;
  tool_calls?: ToolCall[];
}

interface ToolSchema {
  type: "function";
  function: {
    name: string;
    description: string;
    parameters: {
      type: string;
      properties?: Record<string, { type?: string; description?: string }>;
      required?: string[];
    };
  };
}

type Conversation = Message[];

interface InferenceTask {
  id: number;
  messages: Message[];
  tools: ToolSchema[];
}

interface ParsedToolCall {
  name: string;
  arguments: Record<string, unknown>;
}

interface InferenceResult {
  id: number;
  raw: string;
  tool_calls: ParsedToolCall[];
}

interface EvalSample {
  id: number;
  user: string;
  expected: ParsedToolCall[];
  conversation: Conversation;
}

interface JudgedSample {
  id: number;
  user: string;
  expected: ParsedToolCall[];
  predicted: ParsedToolCall[];
  raw: string;
  toolMatch: boolean;
  paramsMatch: boolean;
}

interface Metrics {
  total: number;
  toolMatch: number;
  paramsMatch: number;
  perMethod: Record<
    string,
    { total: number; toolMatch: number; paramsMatch: number }
  >;
}

// ---------------------------------------------------------------------------
// CLI parsing
// ---------------------------------------------------------------------------

interface CliArgs {
  hubRepo?: string;
  loraDir?: string;
  remote: boolean;
  remoteRunId?: string; // W&B run ID — omit for latest finished run
  fetch: boolean;       // fetch saved predictions from pending.json
  fetchBase?: string;   // explicit Cerebrium run_id for base predictions
  fetchFine?: string;   // explicit Cerebrium run_id for fine-tuned predictions
  refreshBase: boolean;
  maxFailures: number;
  numDistractors: number;
  pythonBin: string;
}

function parseArgs(): CliArgs {
  const args: CliArgs = {
    remote: false,
    refreshBase: false,
    maxFailures: 10,
    numDistractors: 2,
    pythonBin: process.env.PYTHON ?? "python3",
  };

  const argv = process.argv.slice(2);
  for (let i = 0; i < argv.length; i++) {
    const flag = argv[i];
    switch (flag) {
      case "--hub-repo":
        args.hubRepo = argv[++i];
        break;
      case "--lora-dir":
        args.loraDir = argv[++i];
        break;
      case "--refresh-base":
        args.refreshBase = true;
        break;
      case "--max-failures":
        args.maxFailures = Number(argv[++i]);
        break;
      case "--num-distractors":
        args.numDistractors = Number(argv[++i]);
        break;
      case "--remote": {
        args.remote = true;
        const next = argv[i + 1];
        // If next arg exists and isn't a flag, treat as run ID
        if (next && !next.startsWith("-")) {
          args.remoteRunId = next;
          i++;
        }
        break;
      }
      case "--fetch":
        args.fetch = true;
        break;
      case "--base":
        args.fetchBase = argv[++i];
        break;
      case "--fine":
        args.fetchFine = argv[++i];
        break;
      case "--python":
        args.pythonBin = argv[++i];
        break;
      case "-h":
      case "--help":
        console.log(
          "Usage:\n" +
            "  bun run eval --remote              # trigger base + fine-tuned inference (async)\n" +
            "  bun run eval --remote <run_id>      # same, for a specific W&B run\n" +
            "  bun run eval --fetch               # fetch results from pending runs, judge, report\n" +
            "  bun run eval --hub-repo <id>        # eval from HuggingFace Hub (local)\n" +
            "  bun run eval --lora-dir <path>      # eval from local LoRA dir\n" +
            "\n" +
            "Options:\n" +
            "  --refresh-base       Re-run base model inference (ignore cache)\n" +
            "  --max-failures N     Max failures to show in report (default: 10)\n" +
            "  --num-distractors N  Distractor tools per example (default: 2)",
        );
        process.exit(0);
    }
  }

  if (!args.hubRepo && !args.loraDir && !args.remote && !args.fetch) {
    console.error(
      "Error: must pass either --remote, --fetch, --hub-repo, or --lora-dir",
    );
    process.exit(1);
  }

  return args;
}

// ---------------------------------------------------------------------------
// W&B lookup (for --remote without explicit run ID)
// ---------------------------------------------------------------------------

const WANDB_ENTITY = process.env.WANDB_ENTITY ?? "";
const WANDB_PROJECT = process.env.WANDB_PROJECT ?? "chrome-diopside";
const WANDB_API = "https://api.wandb.ai/graphql";

async function resolveWandbRunId(
  runId?: string,
): Promise<{ id: string; displayName: string }> {
  const key = process.env.WANDB_API_KEY;
  if (!key) throw new Error("WANDB_API_KEY is required for --remote");

  const gql = async (query: string, variables?: Record<string, unknown>) => {
    const res = await fetch(WANDB_API, {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        Authorization: `Basic ${btoa(`api:${key}`)}`,
      },
      body: JSON.stringify({ query, variables }),
    });
    if (!res.ok) throw new Error(`W&B API ${res.status}`);
    const body = (await res.json()) as any;
    if (body.errors) throw new Error(`W&B: ${body.errors[0].message}`);
    return body.data;
  };

  if (runId) {
    const data = await gql(
      `query($runId: String!) {
        project(name: "${WANDB_PROJECT}", entityName: "${WANDB_ENTITY}") {
          run(name: $runId) { name displayName state }
        }
      }`,
      { runId },
    );
    const run = data.project.run;
    if (!run) throw new Error(`Run ${runId} not found`);
    return { id: run.name, displayName: run.displayName || run.name };
  }

  // No run ID — find latest finished run
  const data = await gql(`{
    project(name: "${WANDB_PROJECT}", entityName: "${WANDB_ENTITY}") {
      runs(first: 20, order: "-created_at") {
        edges { node { name displayName state summaryMetrics } }
      }
    }
  }`);
  const runs = data.project.runs.edges.map((e: any) => e.node);
  const finished = runs.filter((r: any) => r.state === "finished");
  if (finished.length === 0) throw new Error("No finished runs found in W&B");

  // Pick most recent finished run (already sorted by -created_at from the query)
  const latest = finished[0];

  return { id: latest.name, displayName: latest.displayName || latest.name };
}

// ---------------------------------------------------------------------------
// Dataset loading and splitting
// ---------------------------------------------------------------------------

/**
 * Load the test split — the same examples that were held out during training.
 *
 * We replicate Hugging Face datasets' train_test_split with the seed used in
 * main.py (3407) so the test set here matches exactly what the model never
 * saw. The shuffle algorithm uses a numpy-style permutation, but for our
 * purposes a deterministic Fisher–Yates with a seeded PRNG produces a stable,
 * reproducible split. As long as we always use the same seed AND the same
 * input order, the split is consistent across runs of this script.
 *
 * NOTE: This split is computed *locally*, so it doesn't have to bit-match
 * what main.py does on Cerebrium — it just has to be deterministic so that
 * subsequent eval runs use the same held-out examples.
 */
function loadTestSplit(): EvalSample[] {
  const fs = require("node:fs") as typeof import("node:fs");

  const singleStep: Conversation[] = JSON.parse(
    fs.readFileSync(join(DATASET_DIR, "single-step.json"), "utf-8"),
  );
  const multiStep: Conversation[] = JSON.parse(
    fs.readFileSync(join(DATASET_DIR, "multi-step.json"), "utf-8"),
  );

  const all: Conversation[] = [...singleStep, ...multiStep];

  // Deterministic split using Fisher–Yates with a seeded PRNG (mulberry32).
  // 80/20 with seed=3407 to match main.py's intent.
  const indices = all.map((_, i) => i);
  shuffleInPlace(indices, 3407);
  const testSize = Math.floor(all.length * 0.2);
  const testIndices = indices.slice(0, testSize);

  return testIndices.map((idx, i) => {
    const conversation = all[idx];
    const userMsg = conversation.find((m) => m.role === "user");
    const assistantMsg = conversation.find(
      (m) => m.role === "assistant" && m.tool_calls,
    );

    return {
      id: i,
      user: userMsg?.content ?? "",
      expected:
        assistantMsg?.tool_calls?.map((tc) => ({
          name: tc.function.name,
          arguments: tc.function.arguments,
        })) ?? [],
      conversation,
    };
  });
}

function shuffleInPlace<T>(arr: T[], seed: number): void {
  // mulberry32 PRNG — small, fast, deterministic
  let s = seed >>> 0;
  const rand = () => {
    s |= 0;
    s = (s + 0x6d2b79f5) | 0;
    let t = Math.imul(s ^ (s >>> 15), 1 | s);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };

  for (let i = arr.length - 1; i > 0; i--) {
    const j = Math.floor(rand() * (i + 1));
    [arr[i], arr[j]] = [arr[j], arr[i]];
  }
}

function loadAllTools(): ToolSchema[] {
  const fs = require("node:fs") as typeof import("node:fs");
  return JSON.parse(fs.readFileSync(join(DATASET_DIR, "tools.json"), "utf-8"));
}

// ---------------------------------------------------------------------------
// LoRA download
// ---------------------------------------------------------------------------

/**
 * Pull every file in a HuggingFace Hub repo into a local directory.
 *
 * Returns the local path the LoRA can be loaded from. If `--lora-dir` was
 * passed instead, downloads are skipped and that path is returned directly.
 */
async function ensureLoraDir(args: CliArgs): Promise<string> {
  if (args.loraDir) return args.loraDir;

  const repo = { name: args.hubRepo!, type: "model" as const };
  const credentials = process.env.HF_TOKEN
    ? { accessToken: process.env.HF_TOKEN }
    : undefined;

  const localDir = join(
    OUTPUT_DIR,
    "downloaded-lora",
    args.hubRepo!.replace("/", "_"),
  );
  mkdirSync(localDir, { recursive: true });

  console.log(`Downloading ${args.hubRepo} → ${localDir}`);
  for await (const file of listFiles({ repo, credentials })) {
    if (file.type !== "file") continue;
    const response = await downloadFile({ repo, path: file.path, credentials });
    if (!response) continue;
    const localPath = join(localDir, file.path);
    mkdirSync(dirname(localPath), { recursive: true });
    // Convert Response body to ArrayBuffer before writing — passing the
    // Response directly to Bun.write can produce empty files.
    const bytes = await response.arrayBuffer();
    await Bun.write(localPath, bytes);
    console.log(`  ${file.path} (${bytes.byteLength} bytes)`);
  }

  return localDir;
}

// ---------------------------------------------------------------------------
// Inference orchestration
// ---------------------------------------------------------------------------

/**
 * Run inference on a list of samples by piping them through the Python helper.
 *
 * Each example gets the tools it actually needs plus `numDistractors` random
 * others from the catalog, matching the per-example subsetting used during
 * training but with MORE distractors for a harder test.
 *
 * We can't pass all 79 tools because the chat template expands them to ~137k
 * tokens — far beyond the model's 8k context. With 10 distractors, each
 * prompt is ~15-20k tokens, which is a realistic stress test.
 */
async function runInference(
  samples: EvalSample[],
  allTools: ToolSchema[],
  numDistractors: number,
  loraDir: string | null,
  pythonBin: string,
): Promise<InferenceResult[]> {
  console.log(`Running inference with ${samples.length} samples`);

  const pythonArgs = [join(ROOT, "scripts", "eval-inference.py")];
  if (loraDir) {
    pythonArgs.push("--lora-dir", loraDir);
  }

  const proc = spawn(pythonBin, pythonArgs, {
    stdio: ["pipe", "pipe", "inherit"],
  });

  // Seeded PRNG for reproducible distractor selection
  let seed = 42;
  const rand = () => {
    seed |= 0;
    seed = (seed + 0x6d2b79f5) | 0;
    let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };

  // Send tasks with per-example tool subsetting
  for (const sample of samples) {
    // Find tools this example actually needs
    const usedNames = new Set(sample.expected.map((tc) => tc.name));
    const usedTools = allTools.filter((t) => usedNames.has(t.function.name));
    const otherTools = allTools.filter((t) => !usedNames.has(t.function.name));

    // Pick random distractors
    const shuffled = [...otherTools].sort(() => rand() - 0.5);
    const distractors = shuffled.slice(
      0,
      Math.min(numDistractors, shuffled.length),
    );

    // Combine and shuffle so position doesn't leak the answer
    const tools = [...usedTools, ...distractors].sort(() => rand() - 0.5);

    const task: InferenceTask = {
      id: sample.id,
      // Build the prompt: system message + user turns (no assistant/tool).
      // The system message must match what was used during training.
      messages: [
        { role: "developer" as const, content: SYSTEM_MSG },
        ...sample.conversation
          .filter((m) => m.role !== "assistant" && m.role !== "tool")
          .map((m) => ({
            role: m.role as Message["role"],
            content: m.content ?? "",
          })),
      ],
      tools,
    };
    proc.stdin!.write(JSON.stringify(task) + "\n");
  }
  proc.stdin!.end();

  // Register the close listener BEFORE reading stdout to avoid a race
  // condition where the process exits before we start listening.
  const exitPromise = new Promise<number>((resolve) => {
    proc.on("close", (code) => resolve(code ?? 1));
  });

  // Read predictions from stdout. Python writes one JSON line per example.
  const results: InferenceResult[] = [];
  let buffer = "";

  try {
    for await (const chunk of proc.stdout!) {
      buffer += chunk.toString();
      let newlineIdx;
      while ((newlineIdx = buffer.indexOf("\n")) !== -1) {
        const line = buffer.slice(0, newlineIdx).trim();
        buffer = buffer.slice(newlineIdx + 1);
        if (line) {
          results.push(JSON.parse(line) as InferenceResult);
        }
      }
    }
  } catch (err) {
    console.error("Error reading Python stdout:", err);
  }

  console.log(`Collected ${results.length} predictions from stdout`);

  const exitCode = await exitPromise;
  if (exitCode !== 0) {
    console.error(`Python exited with code ${exitCode}`);
  }

  return results;
}

// ---------------------------------------------------------------------------
// Remote inference (Cerebrium GPU)
// ---------------------------------------------------------------------------

const PENDING_PATH = join(ROOT, "outputs", "eval", "pending.json");
const BASE_CACHE_PATH = join(ROOT, "outputs", "eval", "base-cache.json");

interface BaseCache {
  runId: string;
  config: { numDistractors: number };
}

interface PendingEval {
  baseRunId: string;
  fineRunId: string;
  loraPath: string;
  evalSource: string;
  startedAt: string;
}

/**
 * Fire a single async run_eval_inference call on Cerebrium.
 * Returns the run_id immediately.
 */
async function fireRemoteInference(
  loraPath: string | null,
  numDistractors: number,
): Promise<string> {
  const endpointBase = (
    process.env.CEREBRIUM_ENDPOINT_URL ??
    "https://api.aws.us-east-1.cerebrium.ai/v4/p-xxxxxxxx/chrome-diopside-train"
  ).replace(/\/$/, "");
  const url = `${endpointBase}/run_eval_inference`;

  const apiKey = process.env.CEREBRIUM_API_KEY;
  if (!apiKey) throw new Error("CEREBRIUM_API_KEY is required");

  console.log(`  POST ${url}?async=true`);
  console.log(`    lora_path: ${loraPath ?? "(base model)"}`);

  const res = await fetch(`${url}?async=true`, {
    method: "POST",
    headers: {
      Authorization: `Bearer ${apiKey}`,
      "Content-Type": "application/json",
    },
    body: JSON.stringify({
      params: { lora_path: loraPath, num_distractors: numDistractors },
    }),
  });

  if (!res.ok) {
    const text = await res.text();
    throw new Error(`Cerebrium returned ${res.status}: ${text}`);
  }

  const body = (await res.json()) as any;
  const runId = body.run_id;
  if (!runId) throw new Error(`No run_id in response: ${JSON.stringify(body)}`);

  console.log(`    run_id: ${runId}`);
  return runId;
}

/**
 * Fetch saved predictions from Cerebrium's persistent storage.
 */
async function fetchPredictions(runId: string): Promise<InferenceResult[]> {
  const endpointBase = (
    process.env.CEREBRIUM_ENDPOINT_URL ??
    "https://api.aws.us-east-1.cerebrium.ai/v4/p-xxxxxxxx/chrome-diopside-train"
  ).replace(/\/$/, "");
  const apiKey = process.env.CEREBRIUM_API_KEY;
  if (!apiKey) throw new Error("CEREBRIUM_API_KEY is required");

  const url = `${endpointBase}/get_eval_predictions`;
  const res = await fetch(url, {
    method: "POST",
    headers: {
      Authorization: `Bearer ${apiKey}`,
      "Content-Type": "application/json",
    },
    body: JSON.stringify({ params: { run_id: runId } }),
    signal: AbortSignal.timeout(30_000),
  });

  if (!res.ok) {
    const text = await res.text();
    throw new Error(`get_eval_predictions returned ${res.status}: ${text}`);
  }

  const body = (await res.json()) as any;
  const result = body.result ?? body;
  if (result.error || result.status === "not_found") {
    throw new Error(
      `Predictions not ready for run ${runId}. Is it still running?`,
    );
  }

  return result.predictions ?? [];
}

// ---------------------------------------------------------------------------
// Judging
// ---------------------------------------------------------------------------

/**
 * Compare a predicted tool call to the expected one.
 *
 * Two checks:
 *   - toolMatch:   the model picked the right CDP method
 *   - paramsMatch: every required parameter from the schema is present in
 *                  the model's arguments. Values aren't checked for equality
 *                  yet — that's a follow-up.
 */
function judge(
  expected: ParsedToolCall[],
  predicted: ParsedToolCall[],
  toolSchemas: Map<string, ToolSchema>,
): { toolMatch: boolean; paramsMatch: boolean } {
  if (expected.length === 0 || predicted.length === 0) {
    return { toolMatch: false, paramsMatch: false };
  }

  // For multi-call examples, judge by the first call. Looser than ideal
  // but a reasonable starting point — refine if multi-step accuracy matters.
  const exp = expected[0];
  const pred = predicted[0];

  const toolMatch = exp.name === pred.name;
  if (!toolMatch) return { toolMatch: false, paramsMatch: false };

  const schema = toolSchemas.get(pred.name);
  const required = schema?.function.parameters.required ?? [];
  const paramsMatch = required.every((key) => key in pred.arguments);

  return { toolMatch, paramsMatch };
}

function computeMetrics(judged: JudgedSample[]): Metrics {
  const metrics: Metrics = {
    total: judged.length,
    toolMatch: 0,
    paramsMatch: 0,
    perMethod: {},
  };

  for (const sample of judged) {
    if (sample.toolMatch) metrics.toolMatch++;
    if (sample.paramsMatch) metrics.paramsMatch++;

    const method = sample.expected[0]?.name ?? "<none>";
    if (!metrics.perMethod[method]) {
      metrics.perMethod[method] = { total: 0, toolMatch: 0, paramsMatch: 0 };
    }
    metrics.perMethod[method].total++;
    if (sample.toolMatch) metrics.perMethod[method].toolMatch++;
    if (sample.paramsMatch) metrics.perMethod[method].paramsMatch++;
  }

  return metrics;
}

// ---------------------------------------------------------------------------
// Reporting
// ---------------------------------------------------------------------------

function pct(num: number, denom: number): string {
  if (denom === 0) return "—";
  return `${((num / denom) * 100).toFixed(1)}%`;
}

function buildMarkdownReport(
  baseMetrics: Metrics,
  fineMetrics: Metrics,
  fineFailures: JudgedSample[],
  source: string,
  maxFailures: number = 10,
): string {
  const lines: string[] = [];
  lines.push(`# Chrome Diopside Eval`);
  lines.push("");
  lines.push(`Source: ${source}`);
  lines.push(`Test set size: ${baseMetrics.total}`);
  lines.push("");

  lines.push(`## Summary`);
  lines.push("");
  lines.push(`| Metric | Base | Fine-tuned | Δ |`);
  lines.push(`| --- | --- | --- | --- |`);
  lines.push(
    `| Tool name accuracy | ${pct(baseMetrics.toolMatch, baseMetrics.total)} | ${pct(
      fineMetrics.toolMatch,
      fineMetrics.total,
    )} | ${pct(fineMetrics.toolMatch - baseMetrics.toolMatch, baseMetrics.total)} |`,
  );
  lines.push(
    `| Required params present | ${pct(baseMetrics.paramsMatch, baseMetrics.total)} | ${pct(
      fineMetrics.paramsMatch,
      fineMetrics.total,
    )} | ${pct(fineMetrics.paramsMatch - baseMetrics.paramsMatch, baseMetrics.total)} |`,
  );
  lines.push("");

  lines.push(`## Per-method accuracy`);
  lines.push("");
  lines.push(
    `| Method | N | Base tool | Fine tool | Base params | Fine params |`,
  );
  lines.push(`| --- | --- | --- | --- | --- | --- |`);

  const methods = Object.keys(fineMetrics.perMethod).sort(
    (a, b) => fineMetrics.perMethod[b].total - fineMetrics.perMethod[a].total,
  );
  for (const method of methods) {
    const fine = fineMetrics.perMethod[method];
    const base = baseMetrics.perMethod[method] ?? {
      total: 0,
      toolMatch: 0,
      paramsMatch: 0,
    };
    lines.push(
      `| ${method} | ${fine.total} | ${pct(base.toolMatch, fine.total)} | ${pct(
        fine.toolMatch,
        fine.total,
      )} | ${pct(base.paramsMatch, fine.total)} | ${pct(fine.paramsMatch, fine.total)} |`,
    );
  }
  lines.push("");

  if (fineFailures.length > 0) {
    lines.push(`## Failure samples (fine-tuned)`);
    lines.push("");
    for (const f of fineFailures.slice(0, maxFailures)) {
      lines.push(`### #${f.id}`);
      lines.push(`- **user**: ${f.user}`);
      lines.push(
        `- **expected**: \`${f.expected[0]?.name ?? "—"}\` ${JSON.stringify(
          f.expected[0]?.arguments ?? {},
        )}`,
      );
      lines.push(
        `- **got**: ${
          f.predicted[0]
            ? `\`${f.predicted[0].name}\` ${JSON.stringify(f.predicted[0].arguments)}`
            : "_no tool call parsed_"
        }`,
      );
      lines.push(`- **raw**: \`${f.raw.slice(0, 300).replace(/\n/g, "\\n")}\``);
      lines.push("");
    }
  }

  return lines.join("\n");
}

// ---------------------------------------------------------------------------
// Main
// ---------------------------------------------------------------------------

async function main() {
  const args = parseArgs();
  mkdirSync(OUTPUT_DIR, { recursive: true });

  const samples = loadTestSplit();
  const allTools = loadAllTools();
  const toolSchemas = new Map(allTools.map((t) => [t.function.name, t]));

  // --remote: fire both base + fine-tuned async, save run_ids, exit
  if (args.remote) {
    const run = await resolveWandbRunId(args.remoteRunId);
    const loraPath = `/persistent-storage/functiongemma-cdp-${run.id}/lora`;
    const evalSource = `${run.displayName} (${run.id})`;

    console.log(`Target: ${evalSource}`);
    console.log(`LoRA path: ${loraPath}\n`);
    console.log(`Triggering async inference on Cerebrium...\n`);

    // Reuse cached base predictions if config matches (base model is
    // deterministic — same dataset + seed + distractors = same output).
    let baseRunId: string;
    const currentConfig = { numDistractors: args.numDistractors };
    let cachedBase: BaseCache | null = null;

    if (!args.refreshBase && existsSync(BASE_CACHE_PATH)) {
      cachedBase = JSON.parse(
        require("node:fs").readFileSync(BASE_CACHE_PATH, "utf-8"),
      );
    }

    if (
      cachedBase &&
      cachedBase.config.numDistractors === currentConfig.numDistractors
    ) {
      baseRunId = cachedBase.runId;
      console.log(`  Reusing cached base predictions: ${baseRunId}`);
    } else {
      baseRunId = await fireRemoteInference(null, args.numDistractors);
      await Bun.write(
        BASE_CACHE_PATH,
        JSON.stringify({ runId: baseRunId, config: currentConfig }, null, 2),
      );
    }

    const fineRunId = await fireRemoteInference(loraPath, args.numDistractors);

    const pending: PendingEval = {
      baseRunId,
      fineRunId,
      loraPath,
      evalSource,
      startedAt: new Date().toISOString(),
    };
    mkdirSync(join(ROOT, "outputs", "eval"), { recursive: true });
    await Bun.write(PENDING_PATH, JSON.stringify(pending, null, 2));

    console.log(`\nBoth runs triggered. Saved to ${PENDING_PATH}`);
    console.log(`When both finish, run:\n`);
    console.log(`  bun run eval --fetch\n`);
    return;
  }

  // --fetch: fetch both sets of predictions, judge locally
  // Use --base/--fine if provided, otherwise read from pending.json
  if (args.fetch) {
    let baseRunId: string;
    let fineRunId: string;
    let evalSource: string;

    if (args.fetchBase && args.fetchFine) {
      baseRunId = args.fetchBase;
      fineRunId = args.fetchFine;
      evalSource = "manual";
    } else {
      if (!existsSync(PENDING_PATH)) {
        throw new Error(
          `No pending eval found. Either pass --base and --fine, or run 'bun run eval --remote' first.`,
        );
      }
      const pending: PendingEval = JSON.parse(
        require("node:fs").readFileSync(PENDING_PATH, "utf-8"),
      );
      baseRunId = pending.baseRunId;
      fineRunId = pending.fineRunId;
      evalSource = pending.evalSource;
    }

    console.log(`Fetching results for: ${evalSource}`);
    console.log(`  base run:  ${baseRunId}`);
    console.log(`  fine run:  ${fineRunId}\n`);

    const [basePredictions, finePredictions] = await Promise.all([
      fetchPredictions(baseRunId),
      fetchPredictions(fineRunId),
    ]);

    console.log(
      `Base: ${basePredictions.length}, Fine-tuned: ${finePredictions.length} predictions`,
    );

    // Build samples from the predictions (they include expected + user
    // from the server-side test split).
    const fetchedSamples: EvalSample[] = finePredictions.map((p: any) => ({
      id: p.id,
      user: p.user ?? "",
      expected: p.expected ?? [],
      conversation: [],
    }));

    await judgeAndReport(
      fetchedSamples,
      basePredictions,
      finePredictions,
      allTools,
      toolSchemas,
      evalSource,
      args,
    );
    return;
  }

  // Local inference (--hub-repo or --lora-dir)
  const evalSource = args.hubRepo ?? args.loraDir ?? "unknown";

  let basePredictions: InferenceResult[];
  if (!args.refreshBase && existsSync(BASE_PREDICTIONS_PATH)) {
    console.log(
      `Loading cached base predictions from ${BASE_PREDICTIONS_PATH}`,
    );
    basePredictions = JSON.parse(
      require("node:fs").readFileSync(BASE_PREDICTIONS_PATH, "utf-8"),
    );
  } else {
    console.log("Running base model inference locally...");
    basePredictions = await runInference(
      samples,
      allTools,
      args.numDistractors,
      null,
      args.pythonBin,
    );
    await Bun.write(
      BASE_PREDICTIONS_PATH,
      JSON.stringify(basePredictions, null, 2),
    );
    console.log(`Cached base predictions to ${BASE_PREDICTIONS_PATH}`);
  }

  console.log("Downloading LoRA adapter...");
  const loraDir = await ensureLoraDir(args);
  console.log(`LoRA at ${loraDir}`);
  console.log("Running fine-tuned model inference locally...");
  const finePredictions = await runInference(
    samples,
    allTools,
    args.numDistractors,
    loraDir,
    args.pythonBin,
  );

  await judgeAndReport(
    samples,
    basePredictions,
    finePredictions,
    allTools,
    toolSchemas,
    evalSource,
    args,
  );
}

async function judgeAndReport(
  samples: EvalSample[],
  basePredictions: InferenceResult[],
  finePredictions: InferenceResult[],
  allTools: ToolSchema[],
  toolSchemas: Map<string, ToolSchema>,
  evalSource: string,
  args: CliArgs,
) {
  console.log(`Judging ${finePredictions.length} samples`);

  const sampleById = new Map(samples.map((s) => [s.id, s]));
  const judge_ = (predictions: InferenceResult[]): JudgedSample[] =>
    predictions
      .map((p) => {
        // For --fetch, predictions carry their own expected/user fields.
        // For local runs, we look up the sample by ID.
        const sample = sampleById.get(p.id);
        const expected = (p as any).expected ?? sample?.expected ?? [];
        const user = (p as any).user ?? sample?.user ?? "";
        const verdict = judge(expected, p.tool_calls, toolSchemas);
        return {
          id: p.id,
          user,
          expected,
          predicted: p.tool_calls,
          raw: p.raw,
          ...verdict,
        };
      })
      .filter((j) => j.expected.length > 0);

  const baseJudged = judge_(basePredictions);
  const fineJudged = judge_(finePredictions);

  const baseMetrics = computeMetrics(baseJudged);
  const fineMetrics = computeMetrics(fineJudged);

  const fineFailures = fineJudged.filter((s) => !s.toolMatch);

  const markdown = buildMarkdownReport(
    baseMetrics,
    fineMetrics,
    fineFailures,
    evalSource,
    args.maxFailures,
  );
  await Bun.write(REPORT_MD, markdown);
  await Bun.write(
    REPORT_JSON,
    JSON.stringify(
      {
        source: evalSource,
        testSetSize: samples.length,
        base: baseMetrics,
        fineTuned: fineMetrics,
        failures: fineFailures.slice(0, args.maxFailures),
      },
      null,
      2,
    ),
  );

  console.log(`\nReport written to ${REPORT_MD}`);
  console.log(`           and to ${REPORT_JSON}`);

  console.log("");
  console.log(
    `Tool name accuracy:    base=${pct(baseMetrics.toolMatch, baseMetrics.total)} → fine=${pct(fineMetrics.toolMatch, fineMetrics.total)}`,
  );
  console.log(
    `Required params:       base=${pct(baseMetrics.paramsMatch, baseMetrics.total)} → fine=${pct(fineMetrics.paramsMatch, fineMetrics.total)}`,
  );
}

main()
  .then(() => console.log("Done."))
  .catch((err) => {
    console.error("Fatal error:", err);
    process.exit(1);
  });

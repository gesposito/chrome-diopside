#!/usr/bin/env bun
/**
 * Execution-based evaluation for the CDP fine-tune.
 *
 * Instead of just string-matching predicted tool names and params, this script
 * actually executes CDP commands against a real Chrome browser via Bun.WebView
 * and reports which commands succeed vs fail.
 *
 * Usage:
 *   bun run eval:exec                        # inference + execution (full)
 *   bun run eval:exec --max-examples 10      # quick subset
 *   bun run eval:exec --predictions <path>   # skip inference, use saved predictions
 */

import { readFileSync, writeFileSync, mkdirSync, existsSync } from "node:fs";
import { join, dirname } from "node:path";
import {
  SYSTEM_MSG,
  loadModels,
  makeProgressLogger,
  selectTools,
  generate,
  parseToolCalls,
  type ParsedToolCall,
  type InferenceHandle,
} from "../src/inference.ts";
import {
  createBrowser,
  executeCdp,
  resetBrowser,
  closeBrowser,
  type CdpResult,
} from "../src/browser.ts";
import { createQueue, NO_RETRY, type CommandQueue } from "../src/queue.ts";
import {
  startFixtureServer,
  rewriteLocalhostUrl,
  type FixtureServer,
} from "../src/fixtures.ts";

// ── Constants ──────────────────────────────────────────────────────────────

const ROOT = join(import.meta.dirname, "..");
const DATASET_DIR = join(ROOT, "dataset", "formatted");
const OUTPUT_DIR = join(ROOT, "outputs", "eval");
const DEFAULT_MODEL = "gesposito/chrome-diopside-onnx";
const EXEC_REPORT_MD = join(OUTPUT_DIR, "exec-report.md");
const EXEC_REPORT_JSON = join(OUTPUT_DIR, "exec-report.json");

// ── Types ────────────────────────────────────────���─────────────────────────

interface ToolCall {
  type: "function";
  function: { name: string; arguments: Record<string, unknown> };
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
      properties?: Record<string, unknown>;
      required?: string[];
    };
  };
}

type Conversation = Message[];

interface EvalSample {
  id: number;
  user: string;
  expected: ParsedToolCall[];
  conversation: Conversation;
}

interface ExecJudgedSample {
  id: number;
  user: string;
  expected: ParsedToolCall[];
  predicted: ParsedToolCall[];
  raw: string;
  // String-match results (same as existing eval)
  toolMatch: boolean;
  paramsMatch: boolean;
  // Execution results
  expectedExec: CdpResult;
  predictedExec: CdpResult;
}

interface ExecMetrics {
  total: number;
  stringMatch: { toolMatch: number; paramsMatch: number };
  execution: {
    expectedSucceeded: number;
    predictedSucceeded: number;
    matchedAndExecuted: number;
    matchedButFailed: number;
    mismatchedButExecuted: number;
    mismatchedAndFailed: number;
  };
  perMethod: Record<
    string,
    {
      total: number;
      toolMatch: number;
      paramsMatch: number;
      expectedExec: number;
      predictedExec: number;
    }
  >;
}

// ── CLI ───────────────────────────────────��──────────────────────────────���─

interface CliArgs {
  model: string;
  maxExamples?: number;
  predictionsPath?: string;
  numTools: number;
  maxTokens: number;
  maxFailures: number;
}

function parseArgs(): CliArgs {
  const args: CliArgs = {
    model: process.env.CDP_MODEL ?? DEFAULT_MODEL,
    numTools: 8,
    maxTokens: 256,
    maxFailures: 10,
  };

  const argv = process.argv.slice(2);
  for (let i = 0; i < argv.length; i++) {
    switch (argv[i]) {
      case "--model":
        args.model = argv[++i];
        break;
      case "--max-examples":
        args.maxExamples = Number(argv[++i]);
        break;
      case "--predictions":
        args.predictionsPath = argv[++i];
        break;
      case "--num-tools":
        args.numTools = Number(argv[++i]);
        break;
      case "--max-tokens":
        args.maxTokens = Number(argv[++i]);
        break;
      case "--max-failures":
        args.maxFailures = Number(argv[++i]);
        break;
      case "-h":
      case "--help":
        console.log(
          "Usage: bun run eval:exec [options]\n\n" +
            "Options:\n" +
            "  --model <id>           HF model (default: gesposito/chrome-diopside-onnx)\n" +
            "  --max-examples <n>     Limit number of test examples\n" +
            "  --predictions <path>   Skip inference, use saved predictions JSON\n" +
            "  --num-tools <n>        Max tools per inference (default: 8)\n" +
            "  --max-tokens <n>       Max tokens to generate (default: 256)\n" +
            "  --max-failures <n>     Failure samples in report (default: 10)\n",
        );
        process.exit(0);
    }
  }

  return args;
}

// ── Dataset loading (mirrors eval.ts) ──────────────────────────────────────

function shuffleInPlace<T>(arr: T[], seed: number): void {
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

function loadTestSplit(maxExamples?: number): EvalSample[] {
  const singleStep: Conversation[] = JSON.parse(
    readFileSync(join(DATASET_DIR, "single-step.json"), "utf-8"),
  );
  const multiStep: Conversation[] = JSON.parse(
    readFileSync(join(DATASET_DIR, "multi-step.json"), "utf-8"),
  );

  const all: Conversation[] = [...singleStep, ...multiStep];
  const indices = all.map((_, i) => i);
  shuffleInPlace(indices, 3407);
  const testSize = Math.floor(all.length * 0.2);
  const testIndices = indices.slice(0, testSize);

  const samples = testIndices.map((idx, i) => {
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

  return maxExamples ? samples.slice(0, maxExamples) : samples;
}

function loadAllTools(): ToolSchema[] {
  return JSON.parse(
    readFileSync(join(DATASET_DIR, "tools.json"), "utf-8"),
  );
}

// ── String-match judging (same as eval.ts) ────────────────────────��────────

function judge(
  expected: ParsedToolCall[],
  predicted: ParsedToolCall[],
  toolSchemas: Map<string, ToolSchema>,
): { toolMatch: boolean; paramsMatch: boolean } {
  if (expected.length === 0 || predicted.length === 0) {
    return { toolMatch: false, paramsMatch: false };
  }
  const exp = expected[0];
  const pred = predicted[0];
  const toolMatch = exp.name === pred.name;
  if (!toolMatch) return { toolMatch: false, paramsMatch: false };
  const schema = toolSchemas.get(pred.name);
  const required = schema?.function.parameters.required ?? [];
  const paramsMatch = required.every((key) => key in pred.arguments);
  return { toolMatch, paramsMatch };
}

// ── Command setup helpers ──────────────────────────────────────────────────

/**
 * Some CDP commands need prior browser state to execute meaningfully.
 * Returns setup commands to run before the actual command, or null if none needed.
 */
function getSetupCommands(
  method: string,
  fixtureUrl: string,
): Array<{ method: string; params: Record<string, unknown> }> | null {
  switch (method) {
    case "Input.insertText":
      // Need a focused input element
      return [
        { method: "Page.navigate", params: { url: `${fixtureUrl}/input/textarea.html` } },
        {
          method: "Runtime.evaluate",
          params: { expression: "document.querySelector('textarea')?.focus()" },
        },
      ];
    default:
      return null;
  }
}

// ── Rewrite URLs in tool call arguments ────────────────────────────────────

function rewriteToolCallUrls(
  tc: ParsedToolCall,
  fixturePort: number,
): ParsedToolCall {
  const args = { ...tc.arguments };
  if (typeof args.url === "string") {
    args.url = rewriteLocalhostUrl(args.url, fixturePort);
  }
  return { name: tc.name, arguments: args };
}

// ── Metrics ─────────────────────────────────��──────────────────────────────

function computeMetrics(judged: ExecJudgedSample[]): ExecMetrics {
  const metrics: ExecMetrics = {
    total: judged.length,
    stringMatch: { toolMatch: 0, paramsMatch: 0 },
    execution: {
      expectedSucceeded: 0,
      predictedSucceeded: 0,
      matchedAndExecuted: 0,
      matchedButFailed: 0,
      mismatchedButExecuted: 0,
      mismatchedAndFailed: 0,
    },
    perMethod: {},
  };

  for (const s of judged) {
    if (s.toolMatch) metrics.stringMatch.toolMatch++;
    if (s.paramsMatch) metrics.stringMatch.paramsMatch++;
    if (s.expectedExec.ok) metrics.execution.expectedSucceeded++;
    if (s.predictedExec.ok) metrics.execution.predictedSucceeded++;

    if (s.toolMatch && s.predictedExec.ok) metrics.execution.matchedAndExecuted++;
    if (s.toolMatch && !s.predictedExec.ok) metrics.execution.matchedButFailed++;
    if (!s.toolMatch && s.predictedExec.ok) metrics.execution.mismatchedButExecuted++;
    if (!s.toolMatch && !s.predictedExec.ok) metrics.execution.mismatchedAndFailed++;

    const method = s.expected[0]?.name ?? "<none>";
    if (!metrics.perMethod[method]) {
      metrics.perMethod[method] = {
        total: 0,
        toolMatch: 0,
        paramsMatch: 0,
        expectedExec: 0,
        predictedExec: 0,
      };
    }
    const pm = metrics.perMethod[method];
    pm.total++;
    if (s.toolMatch) pm.toolMatch++;
    if (s.paramsMatch) pm.paramsMatch++;
    if (s.expectedExec.ok) pm.expectedExec++;
    if (s.predictedExec.ok) pm.predictedExec++;
  }

  return metrics;
}

// ── Reporting ──────────────────────────────────────────────────────────────

function pct(num: number, denom: number): string {
  if (denom === 0) return "---";
  return `${((num / denom) * 100).toFixed(1)}%`;
}

function buildReport(
  metrics: ExecMetrics,
  failures: ExecJudgedSample[],
  maxFailures: number,
): string {
  const lines: string[] = [];
  const t = metrics.total;
  const sm = metrics.stringMatch;
  const ex = metrics.execution;

  lines.push("# Execution-Based Eval");
  lines.push("");
  lines.push(`Test set: ${t} examples`);
  lines.push("");

  // Summary
  lines.push("## Summary");
  lines.push("");
  lines.push("| Metric | Value |");
  lines.push("| --- | --- |");
  lines.push(`| Tool name accuracy (string) | ${pct(sm.toolMatch, t)} |`);
  lines.push(`| Required params (string) | ${pct(sm.paramsMatch, t)} |`);
  lines.push(`| Expected commands executed | ${pct(ex.expectedSucceeded, t)} |`);
  lines.push(`| Predicted commands executed | ${pct(ex.predictedSucceeded, t)} |`);
  lines.push("");

  // Cross-tabulation
  lines.push("## String Match vs Execution");
  lines.push("");
  lines.push("| | Executed | Failed |");
  lines.push("| --- | --- | --- |");
  lines.push(
    `| String match correct | ${ex.matchedAndExecuted} (${pct(ex.matchedAndExecuted, t)}) | ${ex.matchedButFailed} (${pct(ex.matchedButFailed, t)}) |`,
  );
  lines.push(
    `| String match wrong | ${ex.mismatchedButExecuted} (${pct(ex.mismatchedButExecuted, t)}) | ${ex.mismatchedAndFailed} (${pct(ex.mismatchedAndFailed, t)}) |`,
  );
  lines.push("");

  // Per-method
  lines.push("## Per-method accuracy");
  lines.push("");
  lines.push("| Method | N | Tool match | Params | Expected exec | Predicted exec |");
  lines.push("| --- | --- | --- | --- | --- | --- |");
  const sorted = Object.entries(metrics.perMethod).sort(
    (a, b) => b[1].total - a[1].total,
  );
  for (const [method, m] of sorted) {
    lines.push(
      `| ${method} | ${m.total} | ${pct(m.toolMatch, m.total)} | ${pct(m.paramsMatch, m.total)} | ${pct(m.expectedExec, m.total)} | ${pct(m.predictedExec, m.total)} |`,
    );
  }
  lines.push("");

  // Execution failures
  const execFailures = failures.filter((f) => !f.predictedExec.ok);
  if (execFailures.length > 0) {
    lines.push("## Execution failures (predicted)");
    lines.push("");
    for (const f of execFailures.slice(0, maxFailures)) {
      lines.push(`### #${f.id}`);
      const pred = f.predicted[0];
      const exp = f.expected[0];
      lines.push(`- **user**: ${f.user}`);
      lines.push(
        `- **expected**: \`${exp?.name}\` ${JSON.stringify(exp?.arguments)}`,
      );
      lines.push(
        `- **predicted**: \`${pred?.name}\` ${JSON.stringify(pred?.arguments)}`,
      );
      lines.push(`- **exec error**: ${f.predictedExec.error}`);
      lines.push(`- **string match**: tool=${f.toolMatch}, params=${f.paramsMatch}`);
      lines.push("");
    }
  }

  // String match correct but execution failed
  const falsePositives = failures.filter(
    (f) => f.toolMatch && !f.predictedExec.ok,
  );
  if (falsePositives.length > 0) {
    lines.push("## False positives (string match correct, execution failed)");
    lines.push("");
    for (const f of falsePositives.slice(0, maxFailures)) {
      lines.push(`### #${f.id}`);
      const pred = f.predicted[0];
      lines.push(`- **user**: ${f.user}`);
      lines.push(
        `- **predicted**: \`${pred?.name}\` ${JSON.stringify(pred?.arguments)}`,
      );
      lines.push(`- **exec error**: ${f.predictedExec.error}`);
      lines.push("");
    }
  }

  return lines.join("\n");
}

// ── Main ───────────────────────────────────────────────────────────────────

async function main() {
  const args = parseArgs();
  mkdirSync(OUTPUT_DIR, { recursive: true });

  console.error("Loading dataset...");
  const samples = loadTestSplit(args.maxExamples);
  const allTools = loadAllTools();
  const toolSchemas = new Map(allTools.map((t) => [t.function.name, t]));
  console.error(`Test set: ${samples.length} examples`);

  // Start fixture server for localhost URL rewriting
  console.error("Starting fixture server...");
  const fixtures = startFixtureServer();
  console.error(`Fixture server on port ${fixtures.port}`);

  // Create browser
  console.error("Starting browser...");
  const emptyUrl = `${fixtures.url}/empty.html`;
  let view = await createBrowser({ initialUrl: emptyUrl });
  let queue = createQueue(view, NO_RETRY);

  // Some CDP commands (Page.close, Browser.close) destroy the view.
  // This helper recreates it when that happens.
  async function ensureBrowserAlive() {
    try {
      await resetBrowser(view, emptyUrl);
    } catch {
      view = await createBrowser({ initialUrl: emptyUrl });
      queue = createQueue(view, NO_RETRY);
    }
  }

  // Load inference models (unless using saved predictions)
  let handle: InferenceHandle | null = null;
  if (!args.predictionsPath) {
    console.error("Loading inference models...");
    handle = await loadModels(args.model, join(ROOT, "outputs", "hf-cache"), makeProgressLogger());
  }

  // Load saved predictions if provided
  let savedPredictions: Map<number, { raw: string; toolCalls: ParsedToolCall[] }> | null =
    null;
  if (args.predictionsPath) {
    const preds = JSON.parse(readFileSync(args.predictionsPath, "utf-8"));
    savedPredictions = new Map(
      preds.map((p: any) => [
        p.id,
        { raw: p.raw, toolCalls: p.tool_calls ?? p.toolCalls ?? [] },
      ]),
    );
  }

  // Run evaluation
  const judged: ExecJudgedSample[] = [];

  for (let i = 0; i < samples.length; i++) {
    const sample = samples[i];
    const progress = `[${i + 1}/${samples.length}]`;

    // Get prediction (from inference or saved)
    let raw: string;
    let predicted: ParsedToolCall[];

    if (savedPredictions) {
      const saved = savedPredictions.get(sample.id);
      raw = saved?.raw ?? "";
      predicted = saved?.toolCalls ?? [];
    } else {
      const tools = await selectTools(
        sample.user,
        allTools,
        args.numTools,
        handle!,
        join(DATASET_DIR, "tools.json"),
      );
      const chatMessages = [
        { role: "developer", content: SYSTEM_MSG },
        { role: "user", content: sample.user },
      ];
      const result = await generate(chatMessages, tools, handle!, args.maxTokens);
      raw = result.raw;
      predicted = result.toolCalls;
    }

    // String-match judge
    const { toolMatch, paramsMatch } = judge(
      sample.expected,
      predicted,
      toolSchemas,
    );

    // Reset browser state (recreates if a prior command destroyed the view)
    await ensureBrowserAlive();

    // Rewrite localhost URLs
    const expectedRw = sample.expected.map((tc) =>
      rewriteToolCallUrls(tc, fixtures.port),
    );
    const predictedRw = predicted.map((tc) =>
      rewriteToolCallUrls(tc, fixtures.port),
    );

    // Run setup commands if needed for the expected method
    const expectedMethod = expectedRw[0]?.name;
    if (expectedMethod) {
      const setup = getSetupCommands(expectedMethod, fixtures.url);
      if (setup) {
        for (const cmd of setup) {
          await queue.execute(cmd.method, cmd.params);
        }
      }
    }

    // Execute expected command
    let expectedExec: CdpResult = { ok: false, error: "no expected command", latencyMs: 0 };
    if (expectedRw.length > 0) {
      expectedExec = await queue.execute(expectedRw[0].name, expectedRw[0].arguments as Record<string, unknown>);
    }

    // Reset again before executing predicted (clean slate)
    await ensureBrowserAlive();
    if (expectedMethod) {
      const setup = getSetupCommands(predictedRw[0]?.name ?? "", fixtures.url);
      if (setup) {
        for (const cmd of setup) {
          await queue.execute(cmd.method, cmd.params);
        }
      }
    }

    // Execute predicted command
    let predictedExec: CdpResult = { ok: false, error: "no predicted command", latencyMs: 0 };
    if (predictedRw.length > 0) {
      predictedExec = await queue.execute(predictedRw[0].name, predictedRw[0].arguments as Record<string, unknown>);
    }

    const predName = predicted[0]?.name ?? "<none>";
    const execStatus = predictedExec.ok ? "ok" : "FAIL";
    console.error(
      `${progress} ${sample.user.slice(0, 50).padEnd(50)} → ${predName.padEnd(35)} [${toolMatch ? "match" : "miss"}] [exec: ${execStatus}]`,
    );

    judged.push({
      id: sample.id,
      user: sample.user,
      expected: sample.expected,
      predicted,
      raw,
      toolMatch,
      paramsMatch,
      expectedExec,
      predictedExec,
    });
  }

  // Compute metrics and report
  const metrics = computeMetrics(judged);
  const failures = judged.filter((s) => !s.toolMatch || !s.predictedExec.ok);
  const reportMd = buildReport(metrics, failures, args.maxFailures);

  mkdirSync(OUTPUT_DIR, { recursive: true });
  writeFileSync(EXEC_REPORT_MD, reportMd);
  writeFileSync(EXEC_REPORT_JSON, JSON.stringify({ metrics, judged }, null, 2));

  // Print summary
  const t = metrics.total;
  const sm = metrics.stringMatch;
  const ex = metrics.execution;
  console.error("\n" + "=".repeat(60));
  console.error(`Tool match:        ${pct(sm.toolMatch, t)}`);
  console.error(`Params match:      ${pct(sm.paramsMatch, t)}`);
  console.error(`Expected exec:     ${pct(ex.expectedSucceeded, t)}`);
  console.error(`Predicted exec:    ${pct(ex.predictedSucceeded, t)}`);
  console.error(`Correct + executes: ${pct(ex.matchedAndExecuted, t)}`);
  console.error(`Correct + fails:    ${pct(ex.matchedButFailed, t)} (false positives)`);
  console.error("=".repeat(60));
  console.error(`\nReport: ${EXEC_REPORT_MD}`);

  // Cleanup
  try { closeBrowser(view); } catch {}
  fixtures.stop();
}

main().catch((err) => {
  console.error("Fatal:", err);
  process.exit(1);
});

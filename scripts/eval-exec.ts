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

import { join } from "node:path";
import {
  SYSTEM_MSG,
  loadModels,
  makeProgressLogger,
  selectTools,
  generate,
  type ParsedToolCall,
  type InferenceHandle,
} from "../src/inference.ts";
import { loadRelease } from "../src/releases.ts";
import { groundToolCall } from "../src/grounding.ts";
import { createBrowser, resetBrowser, closeBrowser, type CdpResult } from "../src/browser.ts";
import { createQueue, NO_RETRY, type CommandQueue } from "../src/queue.ts";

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
  // True when the tool is in SKIP_EXECUTION and we didn't actually run the
  // CDP call. expectedExec/predictedExec report ok: true in that case, so
  // these flags are the only honest signal of "not actually executed."
  expectedSkipped: boolean;
  predictedSkipped: boolean;
  // True when a pre-execution setup step failed. Distinguishes harness-fault
  // failures (setup-commands broke before we could run the real CDP call)
  // from model-fault failures (predicted command itself errored).
  expectedSetupFailed: boolean;
  predictedSetupFailed: boolean;
}

interface ExecMetrics {
  total: number;
  stringMatch: { toolMatch: number; paramsMatch: number };
  execution: {
    expectedSucceeded: number;
    predictedSucceeded: number;
    expectedSkipped: number;
    predictedSkipped: number;
    expectedSetupFailed: number;
    predictedSetupFailed: number;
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
      predictedSkipped: number;
    }
  >;
}

// ── CLI ───────────────────────────────────��──────────────────────────────���─

interface CliArgs {
  model: string;
  release?: string;
  maxExamples?: number;
  predictionsPath?: string;
  numTools: number;
  maxTokens: number;
  maxFailures: number;
  grounding: boolean;
  expandInputs: boolean;
}

function parseArgs(): CliArgs {
  const args: CliArgs = {
    model: process.env.CDP_MODEL ?? DEFAULT_MODEL,
    numTools: 8,
    maxTokens: 256,
    maxFailures: 10,
    grounding: false,
    expandInputs: false,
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
      case "--grounding":
        args.grounding = true;
        break;
      case "--expand-inputs":
        args.expandInputs = true;
        break;
      case "-h":
      case "--help":
        console.log(
          "Usage: bun run eval:exec [options]\n\n" +
            "Options:\n" +
            "  --model <id>           HF model (default: gesposito/chrome-diopside-onnx)\n" +
            "  --release <name>       Pin ONNX + tokenizer SHAs from releases/<name>.json\n" +
            "  --max-examples <n>     Limit number of test examples\n" +
            "  --predictions <path>   Skip inference, use saved predictions JSON\n" +
            "  --num-tools <n>        Max tools per inference (default: 8)\n" +
            "  --max-tokens <n>       Max tokens to generate (default: 256)\n" +
            "  --max-failures <n>     Failure samples in report (default: 10)\n" +
            "  --grounding            Apply AX-tree grounding to predicted calls before exec\n" +
            "  --expand-inputs        Match runtime: auto-release mousePressed + keyDown\n" +
            "                         (applied to both expected and predicted dispatches;\n" +
            "                         re-run `bun run eval:baseline` to resnapshot)\n",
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

async function loadTestSplit(maxExamples?: number): Promise<EvalSample[]> {
  const singleStep: Conversation[] = JSON.parse(
    await Bun.file(join(DATASET_DIR, "single-step.json")).text(),
  );
  const multiStep: Conversation[] = JSON.parse(
    await Bun.file(join(DATASET_DIR, "multi-step.json")).text(),
  );

  const all: Conversation[] = [...singleStep, ...multiStep];
  const indices = all.map((_, i) => i);
  shuffleInPlace(indices, 3407);
  const testSize = Math.floor(all.length * 0.2);
  const testIndices = indices.slice(0, testSize);

  const samples = testIndices.map((idx, i) => {
    const conversation = all[idx];
    const userMsg = conversation.find((m) => m.role === "user");
    const assistantMsg = conversation.find((m) => m.role === "assistant" && m.tool_calls);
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

async function loadAllTools(): Promise<ToolSchema[]> {
  return JSON.parse(await Bun.file(join(DATASET_DIR, "tools.json")).text());
}

// ── String-match judging (same as eval.ts) ────────────────────────��────────

// Multi-step conversations are collapsed to their first tool call: we only
// compare expected[0] vs predicted[0]. Same behaviour as eval.ts — broader
// alignment (e.g., multi-call matching) would need a separate scorer.
function judge(
  expected: ParsedToolCall[],
  predicted: ParsedToolCall[],
  toolSchemas: Map<string, ToolSchema>,
): { toolMatch: boolean; paramsMatch: boolean } {
  if (expected.length === 0 || predicted.length === 0) {
    return { toolMatch: false, paramsMatch: false };
  }
  const exp = expected[0]!;
  const pred = predicted[0]!;
  const toolMatch = exp.name === pred.name;
  if (!toolMatch) return { toolMatch: false, paramsMatch: false };
  const schema = toolSchemas.get(pred.name);
  const required = schema?.function.parameters.required ?? [];
  const paramsMatch = required.every((key) => key in pred.arguments);
  return { toolMatch, paramsMatch };
}

// ── Command setup helpers ──────────────────────────────────────────────────

/**
 * Some CDP commands need prior browser state to execute. Returns setup
 * commands to run before the actual command, or null if none needed.
 *
 * Uses data: URIs for inline HTML to avoid depending on fixture files.
 */

const SETUP_PAGES = {
  input: `data:text/html,<textarea id="t" autofocus></textarea><input id="f" type="file"><button id="b">click</button>`,
  dialog: `data:text/html,<h1>dialog</h1>`,
  scroll: `data:text/html,<div id="target" style="margin-top:2000px">target</div>`,
};

function getSetupCommands(
  method: string,
): Array<{ method: string; params: Record<string, unknown> }> | null {
  switch (method) {
    case "Input.insertText":
    case "Input.dispatchKeyEvent":
      return [
        { method: "Page.navigate", params: { url: SETUP_PAGES.input } },
        {
          method: "Runtime.evaluate",
          params: { expression: "document.querySelector('textarea')?.focus()" },
        },
      ];

    case "Input.dispatchMouseEvent":
    case "Input.dispatchTouchEvent":
    case "Input.dispatchDragEvent":
      return [{ method: "Page.navigate", params: { url: SETUP_PAGES.input } }];

    case "DOM.scrollIntoViewIfNeeded":
      return [{ method: "Page.navigate", params: { url: SETUP_PAGES.scroll } }];

    case "DOM.setFileInputFiles":
      return [{ method: "Page.navigate", params: { url: SETUP_PAGES.input } }];

    case "Page.handleJavaScriptDialog":
      // Navigate to a clean page, then schedule a dialog via setTimeout
      // so Page.navigate doesn't hang on the synchronous confirm().
      return [
        { method: "Page.navigate", params: { url: SETUP_PAGES.dialog } },
        {
          method: "Runtime.evaluate",
          params: { expression: "setTimeout(() => confirm('test'), 50)" },
        },
      ];

    case "Page.navigateToHistoryEntry":
      return [
        {
          method: "Page.navigate",
          params: { url: "data:text/html,<h1>page1</h1>" },
        },
        {
          method: "Page.navigate",
          params: { url: "data:text/html,<h1>page2</h1>" },
        },
      ];

    case "Network.deleteCookies":
      // Cookies require an http/https origin — use the empty page URL
      return [
        {
          method: "Network.setCookie",
          params: { name: "test", value: "1", url: "http://localhost" },
        },
      ];

    default:
      return null;
  }
}

/** CDP call with a timeout — for setup/resolve where we bypass the queue. */
async function cdpWithTimeout(
  view: InstanceType<typeof Bun.WebView>,
  method: string,
  params: Record<string, unknown> = {},
  timeoutMs = 3000,
): Promise<any> {
  const result = await Promise.race([
    view.cdp(method, params),
    new Promise<never>((_, reject) =>
      setTimeout(() => {
        const paramStr = JSON.stringify(params);
        const summary = paramStr.length > 120 ? `${paramStr.slice(0, 117)}...` : paramStr;
        reject(new Error(`cdp timeout: ${method} ${summary} (${timeoutMs}ms)`));
      }, timeoutMs),
    ),
  ]);
  return result;
}

/**
 * Resolve runtime values the model can't predict.
 *
 * What remains after phase 4:
 *   - Session-state pulls (Page.navigateToHistoryEntry) — fetches the
 *     actual entry IDs from the live browser.
 *   - Harness band-aids (Network.deleteCookies default URL, Page.navigate
 *     URL rewrite for data: sandbox) — specific to the eval environment.
 *
 * Moved to `src/grounding.ts` in phase 4:
 *   - DOM.scrollIntoViewIfNeeded / DOM.setFileInputFiles — previously
 *     faked here with hardcoded selectors ("#target", "input[type=file]")
 *     that only worked on the eval fixture. Grounding now resolves real
 *     nodeIds via the accessibility tree on arbitrary pages.
 */
async function resolveRuntimeArgs(
  method: string,
  args: Record<string, unknown>,
  view: InstanceType<typeof Bun.WebView>,
): Promise<Record<string, unknown>> {
  switch (method) {
    case "Page.navigateToHistoryEntry": {
      // Get actual history entry IDs
      try {
        const history = (await cdpWithTimeout(view, "Page.getNavigationHistory", {})) as any;
        const entries = history?.entries ?? [];
        if (entries.length > 0) {
          // Pick the first entry (go back to start)
          return { ...args, entryId: entries[0].id };
        }
      } catch (e) {
        console.error(
          `  resolveRuntimeArgs(${method}) failed, using unpatched args: ${e instanceof Error ? e.message : String(e)}`,
        );
      }
      return args;
    }

    case "Network.deleteCookies": {
      // Cookies require http/https — data: URIs don't work
      if (!args.url && !args.domain) {
        return { ...args, url: "http://localhost" };
      }
      return args;
    }

    case "Page.navigate": {
      // Rewrite non-local URLs to data: URIs so the command succeeds.
      // The eval tests tool selection, not DNS resolution.
      const url = args.url as string | undefined;
      if (
        url &&
        !url.startsWith("data:") &&
        !url.startsWith("about:") &&
        !url.startsWith("http://localhost")
      ) {
        return {
          ...args,
          url: `data:text/html,<h1>${encodeURIComponent(url)}</h1>`,
        };
      }
      return args;
    }

    default:
      return args;
  }
}

// ── Metrics ─────────────────────────────────��──────────────────────────────

function computeMetrics(judged: ExecJudgedSample[]): ExecMetrics {
  const metrics: ExecMetrics = {
    total: judged.length,
    stringMatch: { toolMatch: 0, paramsMatch: 0 },
    execution: {
      expectedSucceeded: 0,
      predictedSucceeded: 0,
      expectedSkipped: 0,
      predictedSkipped: 0,
      expectedSetupFailed: 0,
      predictedSetupFailed: 0,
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
    if (s.expectedSkipped) metrics.execution.expectedSkipped++;
    if (s.predictedSkipped) metrics.execution.predictedSkipped++;
    if (s.expectedSetupFailed) metrics.execution.expectedSetupFailed++;
    if (s.predictedSetupFailed) metrics.execution.predictedSetupFailed++;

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
        predictedSkipped: 0,
      };
    }
    const pm = metrics.perMethod[method]!;
    pm.total++;
    if (s.toolMatch) pm.toolMatch++;
    if (s.paramsMatch) pm.paramsMatch++;
    if (s.expectedExec.ok) pm.expectedExec++;
    if (s.predictedExec.ok) pm.predictedExec++;
    if (s.predictedSkipped) pm.predictedSkipped++;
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

  const predExecuted = t - ex.predictedSkipped;
  const expExecuted = t - ex.expectedSkipped;

  lines.push("# Execution-Based Eval");
  lines.push("");
  lines.push(`Test set: ${t} examples`);
  lines.push("");
  lines.push("### Caveats");
  lines.push("");
  lines.push(
    '- **Skipped commands count as "ok" in the raw rates.** Tools in ' +
      "`SKIP_EXECUTION` (`Page.navigateToHistoryEntry`, `Browser.setWindowBounds`, " +
      "`DOM.scrollIntoViewIfNeeded`) are marked successful without running. The " +
      '"excluding skipped" rows below show the real execution rate.',
  );
  lines.push(
    "- **`Page.navigate` URLs are rewritten.** Any non-`data:` / non-`about:` / " +
      "non-`http://localhost` URL is replaced with a `data:text/html,…` URI before " +
      "execution, so `Page.navigate`'s Predicted-exec rate measures tool-selection, " +
      "not URL correctness or DNS resolution.",
  );
  lines.push("");

  // Summary
  lines.push("## Summary");
  lines.push("");
  lines.push("| Metric | What it measures | Value |");
  lines.push("| --- | --- | --- |");
  lines.push(
    `| String match — tool name | Predicted tool name equals expected | ${pct(sm.toolMatch, t)} |`,
  );
  lines.push(
    `| String match — required params | All required params from the schema present in prediction | ${pct(sm.paramsMatch, t)} |`,
  );
  lines.push(
    `| Execution — expected (raw) | Ground-truth CDP command runs (skipped tools count as success) | ${pct(ex.expectedSucceeded, t)} |`,
  );
  lines.push(
    `| Execution — expected (excluding skipped) | Ground-truth runs, over ${expExecuted} actually-executed samples | ${pct(ex.expectedSucceeded - ex.expectedSkipped, expExecuted)} |`,
  );
  lines.push(
    `| Execution — predicted (raw) | Predicted CDP command runs (skipped tools count as success) | ${pct(ex.predictedSucceeded, t)} |`,
  );
  lines.push(
    `| Execution — predicted (excluding skipped) | Predicted runs, over ${predExecuted} actually-executed samples | ${pct(ex.predictedSucceeded - ex.predictedSkipped, predExecuted)} |`,
  );
  lines.push(
    `| Skipped — expected | Expected tool was in SKIP_EXECUTION | ${ex.expectedSkipped} |`,
  );
  lines.push(
    `| Skipped — predicted | Predicted tool was in SKIP_EXECUTION | ${ex.predictedSkipped} |`,
  );
  lines.push(
    `| Setup failed — expected | Harness-fault (pre-run setup command errored, not the model) | ${ex.expectedSetupFailed} |`,
  );
  lines.push(
    `| Setup failed — predicted | Harness-fault (pre-run setup command errored, not the model) | ${ex.predictedSetupFailed} |`,
  );
  lines.push("");

  // Cross-tabulation
  lines.push("## String match × Execution (predicted command)");
  lines.push("");
  lines.push("How often the model's tool name matches AND the command executes against Chrome.");
  lines.push("");
  lines.push("| | Predicted command executes | Predicted command fails |");
  lines.push("| --- | --- | --- |");
  lines.push(
    `| Tool name correct | ${ex.matchedAndExecuted} (${pct(ex.matchedAndExecuted, t)}) — production-ready | ${ex.matchedButFailed} (${pct(ex.matchedButFailed, t)}) — false positive (right tool, bad params) |`,
  );
  lines.push(
    `| Tool name wrong | ${ex.mismatchedButExecuted} (${pct(ex.mismatchedButExecuted, t)}) — wrong tool but valid CDP | ${ex.mismatchedAndFailed} (${pct(ex.mismatchedAndFailed, t)}) — wrong tool and invalid CDP |`,
  );
  lines.push("");

  // Per-method
  lines.push("## Per-method accuracy");
  lines.push("");
  lines.push("Columns:");
  lines.push("- **N**: number of test examples for this expected tool");
  lines.push("- **Tool match**: % where the model picked this exact tool name");
  lines.push("- **Params**: % where the model included all required params for this tool");
  lines.push("- **Expected exec**: % where the ground-truth command ran successfully in Chrome");
  lines.push(
    '- **Predicted exec**: % where the model\'s predicted command ran successfully in Chrome (raw — counts skipped tools as "success")',
  );
  lines.push(
    "- **Skipped**: count of predicted tools in SKIP_EXECUTION (not actually run); inflates Predicted exec %",
  );
  lines.push("");
  lines.push("| Method | N | Tool match | Params | Expected exec | Predicted exec | Skipped |");
  lines.push("| --- | --- | --- | --- | --- | --- | --- |");
  const sorted = Object.entries(metrics.perMethod).sort((a, b) => b[1].total - a[1].total);
  for (const [method, m] of sorted) {
    lines.push(
      `| ${method} | ${m.total} | ${pct(m.toolMatch, m.total)} | ${pct(m.paramsMatch, m.total)} | ${pct(m.expectedExec, m.total)} | ${pct(m.predictedExec, m.total)} | ${m.predictedSkipped} |`,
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
      lines.push(`- **expected**: \`${exp?.name}\` ${JSON.stringify(exp?.arguments)}`);
      lines.push(`- **predicted**: \`${pred?.name}\` ${JSON.stringify(pred?.arguments)}`);
      lines.push(`- **exec error**: ${f.predictedExec.error}`);
      lines.push(`- **string match**: tool=${f.toolMatch}, params=${f.paramsMatch}`);
      lines.push("");
    }
  }

  // String match correct but execution failed
  const falsePositives = failures.filter((f) => f.toolMatch && !f.predictedExec.ok);
  if (falsePositives.length > 0) {
    lines.push("## False positives (string match correct, execution failed)");
    lines.push("");
    for (const f of falsePositives.slice(0, maxFailures)) {
      lines.push(`### #${f.id}`);
      const pred = f.predicted[0];
      lines.push(`- **user**: ${f.user}`);
      lines.push(`- **predicted**: \`${pred?.name}\` ${JSON.stringify(pred?.arguments)}`);
      lines.push(`- **exec error**: ${f.predictedExec.error}`);
      lines.push("");
    }
  }

  return lines.join("\n");
}

/**
 * Mirror `src/server.ts#executeCall` by auto-dispatching the release half of
 * a press/keyDown so DOM click / keyup handlers actually fire. Gated on
 * `--expand-inputs`: turning it on shifts metrics (release can land on
 * overlays, trigger nav away, etc.) and needs a fresh `bun run eval:baseline`.
 * Applied to both expected and predicted executions so the comparison stays
 * fair. Release-half errors are swallowed — the primary call is the
 * user-visible success and surfacing the release failure would mask it.
 *
 * FUTURE: when the fine-tune learns to emit {mousePressed, mouseReleased}
 * and {keyDown, keyUp} pairs natively (training-data coverage issue, same
 * mechanism as the "press the X button" fix), both this helper *and* the
 * corresponding branches in `src/server.ts#executeCall` become redundant —
 * delete both and the `--expand-inputs` flag.
 */
async function dispatchWithExpansion(
  queue: CommandQueue,
  method: string,
  params: Record<string, unknown>,
  expand: boolean,
): Promise<CdpResult> {
  const result = await queue.execute(method, params);
  if (!expand) return result;
  if (method === "Input.dispatchMouseEvent" && params.type === "mousePressed") {
    await queue.execute(method, { ...params, type: "mouseReleased" }).catch(() => {});
  } else if (
    method === "Input.dispatchKeyEvent" &&
    (params.type === "keyDown" || params.type === "rawKeyDown")
  ) {
    await queue.execute(method, { ...params, type: "keyUp" }).catch(() => {});
  }
  return result;
}

// ── Main ───────────────────────────────────────────────────────────────────

async function main() {
  const args = parseArgs();

  console.error("Loading dataset...");
  const samples = await loadTestSplit(args.maxExamples);
  const allTools = await loadAllTools();
  const toolSchemas = new Map(allTools.map((t) => [t.function.name, t]));
  console.error(`Test set: ${samples.length} examples`);

  // Create browser. `browser` holds the current view/queue so helpers can
  // swap them out in place when the view is destroyed, without threading
  // let-bindings through the closure.
  console.error("Starting browser...");
  const emptyUrl = "data:text/html,<h1>ready</h1>";
  const initialView = await createBrowser({ initialUrl: emptyUrl });
  const browser: {
    view: InstanceType<typeof Bun.WebView>;
    queue: CommandQueue;
  } = {
    view: initialView,
    queue: createQueue(initialView, NO_RETRY),
  };

  // Commands that destroy the browser/page — skip execution, just string-match.
  const DESTRUCTIVE_METHODS = new Set([
    "Page.close",
    "Browser.close",
    "Target.closeTarget",
    "Target.disposeBrowserContext",
  ]);

  // Commands that can't be meaningfully executed in our eval environment
  // without runtime state we can't reproduce. Skip execution and only
  // string-match, so these don't inflate the false-positive rate.
  //   - Page.navigateToHistoryEntry: needs a real browsing session
  //   - Browser.setWindowBounds: headless Chrome has no OS window with the
  //     training-data windowIds; fails with "Browser window not found"
  //   - DOM.scrollIntoViewIfNeeded: needs a nodeId resolved at runtime, which
  //     training data correctly omits
  //   - DOM.setFileInputFiles: same class as scrollIntoViewIfNeeded — needs a
  //     runtime nodeId/backendNodeId/objectId
  //   - Input.dispatchTouchEvent: touchEnd/touchMove require a prior touchStart
  //     in the same session, which our stateless eval can't replay
  const SKIP_EXECUTION = new Set([
    "Page.navigateToHistoryEntry",
    "Browser.setWindowBounds",
    "DOM.scrollIntoViewIfNeeded",
    "DOM.setFileInputFiles",
    "Input.dispatchTouchEvent",
  ]);

  // Some CDP commands (Page.close, Browser.close) destroy the view.
  // This helper recreates it when that happens. Bun.WebView may need
  // a fresh instance after a destructive command — retry once after a
  // short delay to let the Chrome process fully exit.
  async function ensureBrowserAlive() {
    // First try a cheap health check — if the page is responsive, reset it
    try {
      await cdpWithTimeout(browser.view, "Runtime.evaluate", {
        expression: "1",
      });
      await resetBrowser(browser.view, emptyUrl);
      return;
    } catch {}

    // Page is dead — create a completely new browser instance
    for (let attempt = 0; attempt < 3; attempt++) {
      try {
        if (attempt > 0) await Bun.sleep(200);
        try {
          browser.view.close();
        } catch {}
        browser.view = await createBrowser({ initialUrl: emptyUrl });
        browser.queue = createQueue(browser.view, NO_RETRY);
        // Verify the new instance works
        await cdpWithTimeout(browser.view, "Runtime.evaluate", {
          expression: "1",
        });
        return;
      } catch {}
    }
    throw new Error("Failed to recreate browser after 3 attempts");
  }

  // Load inference models (unless using saved predictions)
  let handle: InferenceHandle | null = null;
  if (!args.predictionsPath) {
    let modelId = args.model;
    let revision: string | undefined;
    let baseTokenizerRevision: string | undefined;
    if (args.release) {
      const release = await loadRelease(args.release);
      modelId = release.onnx.repo;
      revision = release.onnx.sha ?? undefined;
      baseTokenizerRevision = release.base_model.sha ?? undefined;
      console.error(`Release ${release.name} → ${modelId}@${revision?.slice(0, 8) ?? "HEAD"}`);
    }
    console.error("Loading inference models...");
    handle = await loadModels(modelId, join(ROOT, "outputs", "hf-cache"), makeProgressLogger(), {
      revision,
      baseTokenizerRevision,
    });
  }

  // Load saved predictions if provided
  let savedPredictions: Map<number, { raw: string; toolCalls: ParsedToolCall[] }> | null = null;
  if (args.predictionsPath) {
    const preds: unknown = JSON.parse(await Bun.file(args.predictionsPath).text());
    if (!Array.isArray(preds)) {
      throw new Error(`Predictions file must be a JSON array: ${args.predictionsPath}`);
    }
    savedPredictions = new Map();
    for (let idx = 0; idx < preds.length; idx++) {
      const p = preds[idx];
      if (!p || typeof p !== "object") {
        throw new Error(`Predictions[${idx}]: not an object`);
      }
      const { id, raw } = p as { id?: unknown; raw?: unknown };
      const toolCalls =
        (p as { tool_calls?: unknown; toolCalls?: unknown }).tool_calls ??
        (p as { tool_calls?: unknown; toolCalls?: unknown }).toolCalls;
      if (typeof id !== "number") {
        throw new Error(`Predictions[${idx}]: missing numeric "id"`);
      }
      if (typeof raw !== "string") {
        throw new Error(`Predictions[${idx}] id=${id}: "raw" must be a string`);
      }
      if (!Array.isArray(toolCalls)) {
        throw new Error(`Predictions[${idx}] id=${id}: "tool_calls"/"toolCalls" must be an array`);
      }
      savedPredictions.set(id, {
        raw,
        toolCalls: toolCalls as ParsedToolCall[],
      });
    }
  }

  // Run evaluation
  const judged: ExecJudgedSample[] = [];
  let groundedCount = 0;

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
    const { toolMatch, paramsMatch } = judge(sample.expected, predicted, toolSchemas);

    const expectedMethod = sample.expected[0]?.name ?? "";
    const predictedMethod = predicted[0]?.name ?? "";

    let expectedExec: CdpResult = {
      ok: false,
      error: "no expected command",
      latencyMs: 0,
    };
    let predictedExec: CdpResult = {
      ok: false,
      error: "no predicted command",
      latencyMs: 0,
    };
    let expectedSkipped = false;
    let predictedSkipped = false;
    let expectedSetupFailed = false;
    let predictedSetupFailed = false;

    // Runs the setup commands for `method` (if any) and reports
    // whether they all succeeded. A setup step that returns ok:false
    // or throws is surfaced here so the caller can distinguish
    // harness-fault from model-fault failures.
    async function runSetup(method: string): Promise<{ ok: true } | { ok: false; error: string }> {
      const setup = getSetupCommands(method);
      if (!setup) return { ok: true };
      try {
        for (const cmd of setup) {
          const r = await browser.queue.execute(cmd.method, cmd.params);
          if (!r.ok) {
            return {
              ok: false,
              error: `${cmd.method} returned error: ${r.error}`,
            };
          }
        }
        if (method === "Page.handleJavaScriptDialog") {
          await Bun.sleep(150);
        }
        return { ok: true };
      } catch (e) {
        return { ok: false, error: e instanceof Error ? e.message : String(e) };
      }
    }

    async function runExecution() {
      // Reset browser state
      await ensureBrowserAlive();

      // --- Expected ---
      const expSetup = await runSetup(expectedMethod);
      if (!expSetup.ok) {
        expectedSetupFailed = true;
        expectedExec = {
          ok: false,
          error: `setup: ${expSetup.error}`,
          latencyMs: 0,
        };
        console.error(`  setup failed (expected ${expectedMethod}): ${expSetup.error}`);
      } else if (sample.expected.length > 0) {
        const exp = sample.expected[0]!;
        if (SKIP_EXECUTION.has(exp.name)) {
          expectedSkipped = true;
          expectedExec = { ok: true, error: undefined, latencyMs: 0 };
        } else {
          const patchedArgs = await resolveRuntimeArgs(
            exp.name,
            exp.arguments as Record<string, unknown>,
            browser.view,
          );
          expectedExec = await dispatchWithExpansion(
            browser.queue,
            exp.name,
            patchedArgs,
            args.expandInputs,
          );
        }
      }

      if (DESTRUCTIVE_METHODS.has(expectedMethod)) {
        await ensureBrowserAlive();
      }

      // --- Predicted ---
      await ensureBrowserAlive();
      const predSetup = await runSetup(predictedMethod);
      if (!predSetup.ok) {
        predictedSetupFailed = true;
        predictedExec = {
          ok: false,
          error: `setup: ${predSetup.error}`,
          latencyMs: 0,
        };
        console.error(`  setup failed (predicted ${predictedMethod}): ${predSetup.error}`);
      } else if (predicted.length > 0) {
        const pred = predicted[0]!;
        if (SKIP_EXECUTION.has(pred.name)) {
          predictedSkipped = true;
          predictedExec = { ok: true, error: undefined, latencyMs: 0 };
        } else {
          // AX-tree grounding rewrites coordinates against the real page before
          // resolveRuntimeArgs + execution. Runs only when --grounding is set.
          let groundedName = pred.name;
          let groundedArgs = pred.arguments as Record<string, unknown>;
          if (args.grounding) {
            const g = await groundToolCall(
              sample.user,
              { name: pred.name, arguments: groundedArgs },
              browser.view,
            );
            if (g.grounded) {
              groundedName = g.call.name;
              groundedArgs = g.call.arguments;
              groundedCount++;
            }
          }
          const patchedArgs = await resolveRuntimeArgs(groundedName, groundedArgs, browser.view);
          predictedExec = await dispatchWithExpansion(
            browser.queue,
            groundedName,
            patchedArgs,
            args.expandInputs,
          );
        }
      }

      if (DESTRUCTIVE_METHODS.has(predictedMethod)) {
        await ensureBrowserAlive();
      }
    }

    try {
      await runExecution();
    } catch (e) {
      // Browser is in an unrecoverable state — force recreate and move on
      const err = e instanceof Error ? e.message : String(e);
      if (!expectedExec.ok && expectedExec.error === "no expected command") {
        expectedExec = {
          ok: false,
          error: `browser crashed: ${err}`,
          latencyMs: 0,
        };
      }
      if (!predictedExec.ok && predictedExec.error === "no predicted command") {
        predictedExec = {
          ok: false,
          error: `browser crashed: ${err}`,
          latencyMs: 0,
        };
      }
      try {
        browser.view.close();
      } catch (closeErr) {
        console.error(
          `  browser.view.close failed: ${closeErr instanceof Error ? closeErr.message : String(closeErr)}`,
        );
      }
      try {
        browser.view = await createBrowser({ initialUrl: emptyUrl });
        browser.queue = createQueue(browser.view, NO_RETRY);
      } catch (recreateErr) {
        console.error(
          `  browser recreate failed: ${recreateErr instanceof Error ? recreateErr.message : String(recreateErr)}`,
        );
      }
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
      expectedSkipped,
      predictedSkipped,
      expectedSetupFailed,
      predictedSetupFailed,
    });
  }

  // Compute metrics and report
  const metrics = computeMetrics(judged);
  const failures = judged.filter((s) => !s.toolMatch || !s.predictedExec.ok);
  const reportMd = buildReport(metrics, failures, args.maxFailures);

  await Bun.write(EXEC_REPORT_MD, reportMd);
  await Bun.write(EXEC_REPORT_JSON, JSON.stringify({ metrics, judged }, null, 2));

  // Print summary
  const t = metrics.total;
  const sm = metrics.stringMatch;
  const ex = metrics.execution;
  console.error("\n" + "=".repeat(72));
  console.error(
    `String match — model picked the right tool name:           ${pct(sm.toolMatch, t)}`,
  );
  console.error(
    `String match — required params present in prediction:      ${pct(sm.paramsMatch, t)}`,
  );
  const expExecuted = t - ex.expectedSkipped;
  const predExecuted = t - ex.predictedSkipped;
  console.error(
    `Execution    — ground-truth runs in Chrome (raw):          ${pct(ex.expectedSucceeded, t)}`,
  );
  console.error(
    `Execution    — ground-truth runs (excl. ${ex.expectedSkipped} skipped):          ${pct(ex.expectedSucceeded - ex.expectedSkipped, expExecuted)}`,
  );
  console.error(
    `Execution    — predicted runs in Chrome (raw):             ${pct(ex.predictedSucceeded, t)}`,
  );
  console.error(
    `Execution    — predicted runs (excl. ${ex.predictedSkipped} skipped):             ${pct(ex.predictedSucceeded - ex.predictedSkipped, predExecuted)}`,
  );
  console.error(
    `Combined     — right tool AND command executes:            ${pct(ex.matchedAndExecuted, t)}`,
  );
  console.error(
    `Combined     — right tool BUT command fails (false positive): ${pct(ex.matchedButFailed, t)}`,
  );
  if (args.grounding) {
    console.error(
      `Grounding    — predictions rewritten via AX tree:          ${groundedCount}/${t}`,
    );
  }
  console.error("=".repeat(72));
  console.error(`\nReport: ${EXEC_REPORT_MD}`);

  // Cleanup
  try {
    closeBrowser(browser.view);
  } catch {}
}

main().catch((err) => {
  console.error("Fatal:", err);
  process.exit(1);
});

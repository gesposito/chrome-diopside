#!/usr/bin/env bun
/**
 * Grounding benchmark harness.
 *
 * Runs `groundToolCall` against hermetic HTML fixtures and reports
 * pass/fail per case + optional diff against a snapshotted baseline.
 * Independent of `eval:exec` — that measures model output quality;
 * this measures grounding-layer correctness given a synthetic tool
 * call. Fixtures are static so results are stable across runs, unlike
 * real websites (HN stories rotate, CMP banners change, etc).
 *
 * Usage:
 *   bun run bench:ground                    # full suite, writes report
 *   bun run bench:ground --filter iframe    # only cases whose fixture or prompt contains "iframe"
 *   bun run bench:ground --snapshot         # snapshot the latest report as baseline
 *   bun run bench:ground --no-diff          # skip baseline comparison
 */

import { join } from "node:path";
import { groundToolCall } from "../src/grounding.ts";
import { webviewAdapter } from "../src/cdp/webview.ts";
import { createBrowser, closeBrowser } from "../src/browser.ts";
import type { CdpAdapter } from "../src/cdp/adapter.ts";
import type { ParsedToolCall } from "../src/inference.ts";

const ROOT = join(import.meta.dirname, "..");
const DEFAULT_FIXTURES_DIR = join(ROOT, "dataset", "grounding-fixtures");
const DEFAULT_CASES = join(ROOT, "dataset", "grounding-cases.json");
const DEFAULT_REPORT = join(ROOT, "outputs", "grounding", "bench-report.json");
const DEFAULT_BASELINE = join(ROOT, "outputs", "grounding", "bench-baseline.json");

type Mode = "coord" | "focus" | "nodeId";

interface BenchCase {
  fixture: string;
  prompt: string;
  expected: string;
  mode: Mode;
  /** When true, success = grounding returns `grounded: false, reason: "…covered by…"` */
  expectOccluded?: boolean;
}

interface CaseResult {
  case: BenchCase;
  passed: boolean;
  grounded: boolean;
  matched: string | null;
  reason?: string;
}

interface Report {
  results: CaseResult[];
  generatedAt: string;
}

interface Args {
  casesPath: string;
  fixturesDir: string;
  reportPath: string;
  baselinePath: string;
  filter?: string;
  snapshot: boolean;
  noDiff: boolean;
}

function parseArgs(): Args {
  const argv = process.argv.slice(2);
  const args: Args = {
    casesPath: DEFAULT_CASES,
    fixturesDir: DEFAULT_FIXTURES_DIR,
    reportPath: DEFAULT_REPORT,
    baselinePath: DEFAULT_BASELINE,
    snapshot: false,
    noDiff: false,
  };
  for (let i = 0; i < argv.length; i++) {
    switch (argv[i]) {
      case "--cases":
        args.casesPath = argv[++i]!;
        break;
      case "--fixtures-dir":
        args.fixturesDir = argv[++i]!;
        break;
      case "--filter":
        args.filter = argv[++i]!;
        break;
      case "--baseline":
        args.baselinePath = argv[++i]!;
        break;
      case "--snapshot":
        args.snapshot = true;
        break;
      case "--no-diff":
        args.noDiff = true;
        break;
      case "-h":
      case "--help":
        console.log(
          "Usage: bun run bench:ground [options]\n\n" +
            "Options:\n" +
            "  --cases <path>           JSON case manifest (default: dataset/grounding-cases.json)\n" +
            "  --fixtures-dir <path>    HTML fixtures dir (default: dataset/grounding-fixtures)\n" +
            "  --filter <substring>     Run only cases whose fixture or prompt includes this substring\n" +
            "  --baseline <path>        Baseline report to diff against (default: outputs/grounding/bench-baseline.json)\n" +
            "  --snapshot               Copy latest report to baseline and exit\n" +
            "  --no-diff                Skip baseline comparison\n",
        );
        process.exit(0);
    }
  }
  return args;
}

// ── Fixture server (Bun.serve on OS-assigned port) ────────────────────────

function startFixtureServer(fixturesDir: string) {
  const server = Bun.serve({
    port: 0,
    async fetch(req) {
      const url = new URL(req.url);
      const name = url.pathname.replace(/^\//, "");
      if (!name) return new Response("specify a fixture path", { status: 400 });
      const path = join(fixturesDir, name);
      const file = Bun.file(path);
      if (!(await file.exists())) return new Response("not found", { status: 404 });
      return new Response(file, {
        headers: { "content-type": "text/html; charset=utf-8" },
      });
    },
  });
  return {
    url: `http://localhost:${server.port}`,
    stop: () => server.stop(true),
  };
}

// ── Per-case execution ────────────────────────────────────────────────────

async function runCase(c: BenchCase, baseUrl: string, adapter: CdpAdapter): Promise<CaseResult> {
  await adapter.cdp("Page.navigate", { url: `${baseUrl}/${c.fixture}` });
  // Simple wait for render. Fixtures are single HTML files with no JS load
  // events, so a short settle time is enough. Sub-100ms flakes occasionally.
  await new Promise((r) => setTimeout(r, 200));

  const toolCall = synthesize(c);
  const result = await groundToolCall(c.prompt, toolCall, adapter);

  if (c.expectOccluded) {
    if (!result.grounded && (result.reason ?? "").includes("covered")) {
      return { case: c, passed: true, grounded: false, matched: null, reason: result.reason };
    }
    return {
      case: c,
      passed: false,
      grounded: result.grounded,
      matched: null,
      reason: `expected occlusion passthrough; got grounded=${result.grounded}, reason=${result.reason ?? "(none)"}`,
    };
  }

  if (!result.grounded) {
    return {
      case: c,
      passed: false,
      grounded: false,
      matched: null,
      reason: `not grounded: ${result.reason ?? "(no reason)"}`,
    };
  }

  const matched = await verifyExpected(c, result.call, adapter);
  if (matched === c.expected) {
    return { case: c, passed: true, grounded: true, matched };
  }
  return {
    case: c,
    passed: false,
    grounded: true,
    matched,
    reason: `expected=${c.expected} matched=${matched ?? "(null)"}`,
  };
}

function synthesize(c: BenchCase): ParsedToolCall {
  switch (c.mode) {
    case "coord":
      return {
        name: "Input.dispatchMouseEvent",
        arguments: { type: "mousePressed", button: "left", x: 0, y: 0, clickCount: 1 },
      };
    case "focus":
      return {
        name: "Input.insertText",
        arguments: { text: "placeholder" },
      };
    case "nodeId":
      return {
        name: "DOM.scrollIntoViewIfNeeded",
        arguments: {},
      };
  }
}

/**
 * Read the element actually resolved by grounding and return its
 * `data-expected-id` attribute (or `null` if the resolved position/node
 * doesn't map to a tagged fixture element).
 */
async function verifyExpected(
  c: BenchCase,
  groundedCall: ParsedToolCall,
  adapter: CdpAdapter,
): Promise<string | null> {
  const args = groundedCall.arguments as Record<string, unknown>;

  if (c.mode === "coord") {
    const x = args.x as number;
    const y = args.y as number;
    return evalLookup(
      adapter,
      `document.elementFromPoint(${JSON.stringify(x)}, ${JSON.stringify(y)})?.closest('[data-expected-id]')?.getAttribute('data-expected-id') ?? null`,
    );
  }

  if (c.mode === "focus") {
    // Focus-target grounding calls DOM.focus as a side effect. Check what
    // document.activeElement ended up as. `closest()` handles the case
    // where the expected element is the ancestor (e.g., <label><input/></label>).
    return evalLookup(
      adapter,
      `document.activeElement?.closest('[data-expected-id]')?.getAttribute('data-expected-id') ?? document.activeElement?.getAttribute?.('data-expected-id') ?? null`,
    );
  }

  // nodeId mode: grounded call injected `nodeId` into args. Resolve it via
  // DOM.describeNode and read the data-expected-id attribute off the
  // returned node.
  const nodeId = args.nodeId as number | undefined;
  if (typeof nodeId !== "number") return null;
  const described = (await adapter.cdp("DOM.describeNode", { nodeId })) as {
    node?: { attributes?: string[] };
  };
  const attrs = described.node?.attributes ?? [];
  for (let i = 0; i < attrs.length; i += 2) {
    if (attrs[i] === "data-expected-id") return attrs[i + 1] ?? null;
  }
  return null;
}

async function evalLookup(adapter: CdpAdapter, expression: string): Promise<string | null> {
  const res = (await adapter.cdp("Runtime.evaluate", {
    expression: `(() => ${expression})()`,
    returnByValue: true,
  })) as { result?: { value?: string | null } };
  const v = res.result?.value;
  return typeof v === "string" ? v : null;
}

// ── Report + baseline diff ────────────────────────────────────────────────

async function loadReport(path: string): Promise<Report | null> {
  const f = Bun.file(path);
  if (!(await f.exists())) return null;
  return JSON.parse(await f.text()) as Report;
}

function keyOf(r: CaseResult): string {
  return `${r.case.fixture} :: ${r.case.prompt}`;
}

function printDiff(current: CaseResult[], baseline: CaseResult[]): void {
  const prev = new Map(baseline.map((r) => [keyOf(r), r]));
  const curr = new Map(current.map((r) => [keyOf(r), r]));
  const keys = new Set([...prev.keys(), ...curr.keys()]);

  const rows: Array<{ key: string; annotation: string }> = [];
  for (const key of keys) {
    const a = curr.get(key);
    const b = prev.get(key);
    if (a && !b) rows.push({ key, annotation: a.passed ? "NEW ✓" : "NEW ✗" });
    else if (b && !a) rows.push({ key, annotation: "REMOVED" });
    else if (a && b && a.passed !== b.passed) {
      rows.push({ key, annotation: a.passed ? "FIXED ✓" : "REGRESSED ✗" });
    }
    // unchanged cases omitted from diff listing
  }

  if (rows.length === 0) {
    console.log("Diff vs baseline: no changes.");
    return;
  }
  console.log("\nDiff vs baseline:");
  const keyW = Math.max(...rows.map((r) => r.key.length));
  for (const r of rows) {
    console.log(`  ${r.key.padEnd(keyW)}  ${r.annotation}`);
  }
}

// ── Main ──────────────────────────────────────────────────────────────────

async function snapshot(args: Args): Promise<void> {
  const src = Bun.file(args.reportPath);
  if (!(await src.exists())) {
    console.error(`No report at ${args.reportPath}. Run the bench first.`);
    process.exit(1);
  }
  await Bun.write(args.baselinePath, await src.text());
  console.log(`Baseline snapshotted: ${args.baselinePath}`);
}

async function main(): Promise<void> {
  const args = parseArgs();
  if (args.snapshot) {
    await snapshot(args);
    return;
  }

  const cases = JSON.parse(await Bun.file(args.casesPath).text()) as BenchCase[];
  const filtered = args.filter
    ? cases.filter((c) => c.fixture.includes(args.filter!) || c.prompt.includes(args.filter!))
    : cases;

  if (filtered.length === 0) {
    console.error(`No cases matched filter "${args.filter ?? ""}".`);
    process.exit(1);
  }

  const server = startFixtureServer(args.fixturesDir);
  console.log(`Fixture server: ${server.url}`);
  console.log(`Running ${filtered.length} case(s)...\n`);

  const view = await createBrowser({ initialUrl: `${server.url}/basic.html` });
  const adapter = webviewAdapter(view);

  const results: CaseResult[] = [];
  for (const [i, c] of filtered.entries()) {
    const idx = `[${i + 1}/${filtered.length}]`.padStart(7);
    process.stdout.write(`${idx} ${c.fixture.padEnd(18)} ${c.prompt} ... `);
    try {
      const r = await runCase(c, server.url, adapter);
      results.push(r);
      if (r.passed) {
        console.log("✓");
      } else {
        console.log(`✗ (${r.reason ?? "unknown"})`);
      }
    } catch (err) {
      const reason = err instanceof Error ? err.message : String(err);
      results.push({
        case: c,
        passed: false,
        grounded: false,
        matched: null,
        reason: `exception: ${reason}`,
      });
      console.log(`✗ exception: ${reason}`);
    }
  }

  closeBrowser(view);
  server.stop();

  const passed = results.filter((r) => r.passed).length;
  const total = results.length;
  console.log(`\n${passed}/${total} passed (${((passed / total) * 100).toFixed(1)}%)`);

  // Per-fixture breakdown
  const byFixture = new Map<string, { pass: number; total: number }>();
  for (const r of results) {
    const bucket = byFixture.get(r.case.fixture) ?? { pass: 0, total: 0 };
    bucket.total++;
    if (r.passed) bucket.pass++;
    byFixture.set(r.case.fixture, bucket);
  }
  if (byFixture.size > 1) {
    console.log("\nBy fixture:");
    const keyW = Math.max(...[...byFixture.keys()].map((k) => k.length));
    for (const [fx, b] of [...byFixture.entries()].sort()) {
      console.log(`  ${fx.padEnd(keyW)}  ${b.pass}/${b.total}`);
    }
  }

  const report: Report = { results, generatedAt: new Date().toISOString() };
  await Bun.write(args.reportPath, JSON.stringify(report, null, 2));
  console.log(`\nReport: ${args.reportPath}`);

  if (!args.noDiff) {
    const baseline = await loadReport(args.baselinePath);
    if (baseline) printDiff(results, baseline.results);
  }

  process.exit(passed === total ? 0 : 1);
}

main().catch((err) => {
  console.error("Fatal:", err);
  process.exit(1);
});

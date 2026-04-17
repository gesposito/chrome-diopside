#!/usr/bin/env bun
/**
 * Analyze outputs/eval/exec-report.json: confusion pairs and false-positive
 * breakdown, with optional diff against a snapshotted baseline.
 *
 * Usage:
 *   bun run eval:analyze                    # current report; diffs against baseline if present
 *   bun run eval:analyze --baseline <path>  # compare against a specific file
 *   bun run eval:baseline                   # snapshot current report as baseline
 */

import { join } from "node:path";

const ROOT = join(import.meta.dirname, "..");
const REPORT_PATH = join(ROOT, "outputs", "eval", "exec-report.json");
const BASELINE_PATH = join(ROOT, "outputs", "eval", "exec-baseline.json");

interface JudgedSample {
  expected: Array<{ name: string }>;
  predicted: Array<{ name: string }>;
  toolMatch: boolean;
  paramsMatch: boolean;
  predictedSkipped?: boolean;
  predictedExec?: { ok: boolean };
}

interface Report {
  judged: JudgedSample[];
}

interface Analysis {
  total: number;
  misses: number;
  toolMatch: number;
  paramsMatch: number;
  combined: number;
  fp: number;
  pairs: Record<string, number>;
  fpByTool: Record<string, number>;
}

function analyze(report: Report): Analysis {
  let toolMatch = 0;
  let paramsMatch = 0;
  let combined = 0;
  let fp = 0;
  const pairs: Record<string, number> = {};
  const fpByTool: Record<string, number> = {};

  for (const j of report.judged) {
    if (j.toolMatch) toolMatch++;
    if (j.paramsMatch) paramsMatch++;
    const predOk = j.predictedSkipped || j.predictedExec?.ok;
    if (j.toolMatch && predOk) combined++;
    if (
      j.toolMatch &&
      j.predictedExec &&
      !j.predictedExec.ok &&
      !j.predictedSkipped
    ) {
      fp++;
      const name = j.predicted[0]?.name ?? "(none)";
      fpByTool[name] = (fpByTool[name] ?? 0) + 1;
    }
    if (!j.toolMatch) {
      const exp = j.expected[0]?.name ?? "(none)";
      const pred = j.predicted[0]?.name ?? "(none)";
      const key = `${exp} → ${pred}`;
      pairs[key] = (pairs[key] ?? 0) + 1;
    }
  }

  return {
    total: report.judged.length,
    misses: report.judged.length - toolMatch,
    toolMatch,
    paramsMatch,
    combined,
    fp,
    pairs,
    fpByTool,
  };
}

function pct(n: number, total: number): string {
  return total === 0 ? "0.0%" : `${((n / total) * 100).toFixed(1)}%`;
}

function pctDelta(
  curr: number,
  currTotal: number,
  prev: number,
  prevTotal: number,
): string {
  const c = currTotal === 0 ? 0 : (curr / currTotal) * 100;
  const p = prevTotal === 0 ? 0 : (prev / prevTotal) * 100;
  const d = c - p;
  const sign = d > 0 ? "+" : "";
  return `${c.toFixed(1)}%  (${sign}${d.toFixed(1)} vs ${p.toFixed(1)}%)`;
}

function countAnnotation(
  curr: number,
  prev: number,
  hasBaseline: boolean,
): string {
  if (!hasBaseline) return "";
  if (curr === 0 && prev > 0) return `  FIXED (was ${prev})`;
  if (curr > 0 && prev === 0) return "  NEW";
  if (curr === prev) return "  (=)";
  const d = curr - prev;
  const sign = d > 0 ? "+" : "";
  return `  (${sign}${d} vs ${prev})`;
}

async function loadReport(path: string): Promise<Report | null> {
  const file = Bun.file(path);
  if (!(await file.exists())) return null;
  return JSON.parse(await file.text()) as Report;
}

async function main() {
  const argv = process.argv.slice(2);

  if (argv.includes("--snapshot")) {
    const file = Bun.file(REPORT_PATH);
    if (!(await file.exists())) {
      console.error(
        `No report at ${REPORT_PATH}. Run \`bun run eval:exec\` first.`,
      );
      process.exit(1);
    }
    await Bun.write(BASELINE_PATH, await file.text());
    console.log(`Snapshotted baseline: ${BASELINE_PATH}`);
    return;
  }

  const baselineIdx = argv.indexOf("--baseline");
  const baselinePath =
    baselineIdx >= 0 && argv[baselineIdx + 1]
      ? argv[baselineIdx + 1]!
      : BASELINE_PATH;

  const report = await loadReport(REPORT_PATH);
  if (!report) {
    console.error(
      `No report at ${REPORT_PATH}. Run \`bun run eval:exec\` first.`,
    );
    process.exit(1);
  }
  const curr = analyze(report);

  const prevReport = await loadReport(baselinePath);
  const prev = prevReport ? analyze(prevReport) : null;

  // Summary
  console.log(
    `Samples: ${curr.total}${prev ? `    (baseline: ${prev.total})` : ""}`,
  );
  console.log();
  const rows: Array<[string, number, number | undefined]> = [
    ["Tool match", curr.toolMatch, prev?.toolMatch],
    ["Params match", curr.paramsMatch, prev?.paramsMatch],
    ["Right tool AND executes", curr.combined, prev?.combined],
    ["False positives (right tool, fails)", curr.fp, prev?.fp],
  ];
  const labelW = Math.max(...rows.map((r) => r[0].length));
  for (const [label, n, p] of rows) {
    const left = label.padEnd(labelW);
    if (prev && p !== undefined) {
      console.log(`  ${left}  ${pctDelta(n, curr.total, p, prev.total)}`);
    } else {
      console.log(`  ${left}  ${pct(n, curr.total)}`);
    }
  }
  console.log();

  // Confusion pairs
  console.log(`Confusion pairs (${curr.misses} misses):`);
  const pairKeys = new Set([
    ...Object.keys(curr.pairs),
    ...(prev ? Object.keys(prev.pairs) : []),
  ]);
  const pairRows = Array.from(pairKeys)
    .map((k) => ({
      key: k,
      curr: curr.pairs[k] ?? 0,
      prev: prev?.pairs[k] ?? 0,
    }))
    .sort((a, b) => b.curr - a.curr || b.prev - a.prev);
  const pairKeyW = Math.max(...pairRows.map((r) => r.key.length), 0);
  for (const row of pairRows) {
    if (row.curr === 0 && row.prev === 0) continue;
    const annot = countAnnotation(row.curr, row.prev, !!prev);
    console.log(
      `  ${String(row.curr).padStart(2)}x  ${row.key.padEnd(pairKeyW)}${annot}`,
    );
  }
  console.log();

  // FPs
  console.log(`False positives by tool (${curr.fp} total):`);
  const fpKeys = new Set([
    ...Object.keys(curr.fpByTool),
    ...(prev ? Object.keys(prev.fpByTool) : []),
  ]);
  const fpRows = Array.from(fpKeys)
    .map((k) => ({
      key: k,
      curr: curr.fpByTool[k] ?? 0,
      prev: prev?.fpByTool[k] ?? 0,
    }))
    .sort((a, b) => b.curr - a.curr || b.prev - a.prev);
  const fpKeyW = Math.max(...fpRows.map((r) => r.key.length), 0);
  for (const row of fpRows) {
    if (row.curr === 0 && row.prev === 0) continue;
    const annot = countAnnotation(row.curr, row.prev, !!prev);
    console.log(
      `  ${String(row.curr).padStart(2)}x  ${row.key.padEnd(fpKeyW)}${annot}`,
    );
  }
}

main().catch((err) => {
  console.error("Fatal:", err);
  process.exit(1);
});

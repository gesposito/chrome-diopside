#!/usr/bin/env bun
/**
 * Test that the embedding-based tool pre-filter selects the correct tool
 * for every training example. If this fails, the model can never pick the
 * right tool because it won't be in the prompt.
 *
 * Usage:
 *   bun run test:tools              # run against all examples
 *   bun run test:tools --num-tools 4  # test with fewer tools in prompt
 */

import { readFileSync, writeFileSync, mkdirSync } from "node:fs";
import { join } from "node:path";
import {
  loadModels,
  selectTools,
  makeProgressLogger,
} from "../src/inference.ts";

const ROOT = join(import.meta.dirname, "..");
const DATASET_DIR = join(ROOT, "dataset", "formatted");
const TOOLS_PATH = join(DATASET_DIR, "tools.json");
const CACHE_DIR = join(ROOT, "outputs", "hf-cache");
const OUTPUT_DIR = join(ROOT, "outputs", "eval");
const REPORT_MD = join(OUTPUT_DIR, "tool-selection-report.md");
const REPORT_JSON = join(OUTPUT_DIR, "tool-selection-report.json");

// Parse CLI args
let numTools = 8;
const argv = process.argv.slice(2);
for (let i = 0; i < argv.length; i++) {
  if (argv[i] === "--num-tools") numTools = Number(argv[++i]);
}

const allTools = JSON.parse(readFileSync(TOOLS_PATH, "utf-8"));
const single = JSON.parse(
  readFileSync(join(DATASET_DIR, "single-step.json"), "utf-8"),
);
const multi = JSON.parse(
  readFileSync(join(DATASET_DIR, "multi-step.json"), "utf-8"),
);
const examples = [...single, ...multi];

console.log(
  `Testing tool selection (top-${numTools}) on ${examples.length} examples\n`,
);

const handle = await loadModels(
  "gesposito/chrome-diopside-onnx",
  CACHE_DIR,
  makeProgressLogger(),
);

let hits = 0;
let total = 0;
const misses: { user: string; expected: string; got: string[] }[] = [];

for (const ex of examples) {
  const user = ex.find((m: any) => m.role === "user")?.content ?? "";
  const expected =
    ex.find((m: any) => m.role === "assistant")?.tool_calls?.[0]?.function
      ?.name ?? "";
  if (!expected) continue;

  const selected = await selectTools(
    user,
    allTools,
    numTools,
    handle,
    TOOLS_PATH,
  );
  const selectedNames = selected.map((t: any) => t.function.name);
  total++;

  if (selectedNames.includes(expected)) {
    hits++;
  } else {
    misses.push({
      user: user.slice(0, 80),
      expected,
      got: selectedNames,
    });
  }
}

// Aggregate misses by expected tool
const missesByTool: Record<string, typeof misses> = {};
for (const m of misses) {
  (missesByTool[m.expected] ??= []).push(m);
}
const totalByTool: Record<string, number> = {};
for (const ex of examples) {
  const expected =
    ex.find((m: any) => m.role === "assistant")?.tool_calls?.[0]?.function
      ?.name ?? "";
  if (expected) totalByTool[expected] = (totalByTool[expected] ?? 0) + 1;
}
const sortedMissTools = Object.entries(missesByTool).sort(
  (a, b) => b[1].length - a[1].length,
);

// Write machine-readable JSON
mkdirSync(OUTPUT_DIR, { recursive: true });
writeFileSync(
  REPORT_JSON,
  JSON.stringify(
    {
      numTools,
      total,
      hits,
      recall: hits / total,
      byTool: Object.fromEntries(
        sortedMissTools.map(([tool, missList]) => [
          tool,
          { total: totalByTool[tool] ?? 0, misses: missList.length },
        ]),
      ),
      misses,
    },
    null,
    2,
  ),
);

// Write markdown report
const lines: string[] = [];
lines.push(`# Tool Selection Report`);
lines.push("");
lines.push(
  `Top-${numTools} embedding pre-filter on ${total} training examples.`,
);
lines.push("");
lines.push(
  `**Recall: ${hits}/${total} (${((100 * hits) / total).toFixed(1)}%)**`,
);
lines.push("");
lines.push(`## Misses by expected tool`);
lines.push("");
lines.push(`| Tool | Misses / Total | Rate |`);
lines.push(`| --- | --- | --- |`);
for (const [tool, missList] of sortedMissTools) {
  const t = totalByTool[tool] ?? 0;
  const pct = t ? ((missList.length / t) * 100).toFixed(0) + "%" : "-";
  lines.push(`| ${tool} | ${missList.length} / ${t} | ${pct} |`);
}
lines.push("");
lines.push(`## Sample misses (top 3 per tool)`);
lines.push("");
for (const [tool, missList] of sortedMissTools) {
  lines.push(`### ${tool}`);
  for (const m of missList.slice(0, 3)) {
    lines.push(`- "${m.user}"`);
  }
  lines.push("");
}
writeFileSync(REPORT_MD, lines.join("\n"));

// Console summary
console.log(
  `\nTool selection recall: ${hits}/${total} (${((100 * hits) / total).toFixed(1)}%)\n`,
);
if (sortedMissTools.length > 0) {
  console.log(`Top missed tools:`);
  for (const [tool, missList] of sortedMissTools.slice(0, 10)) {
    const t = totalByTool[tool] ?? 0;
    console.log(`  ${tool.padEnd(45)} ${missList.length}/${t}`);
  }
}
console.log(`\nReport: ${REPORT_MD}`);
console.log(`        ${REPORT_JSON}`);

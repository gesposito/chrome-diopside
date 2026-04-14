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

import { readFileSync } from "node:fs";
import { join } from "node:path";
import { loadModels, selectTools, makeProgressLogger } from "../src/inference.ts";

const ROOT = join(import.meta.dirname, "..");
const DATASET_DIR = join(ROOT, "dataset", "formatted");
const TOOLS_PATH = join(DATASET_DIR, "tools.json");
const CACHE_DIR = join(ROOT, "outputs", "hf-cache");

// Parse CLI args
let numTools = 8;
const argv = process.argv.slice(2);
for (let i = 0; i < argv.length; i++) {
  if (argv[i] === "--num-tools") numTools = Number(argv[++i]);
}

const allTools = JSON.parse(readFileSync(TOOLS_PATH, "utf-8"));
const single = JSON.parse(readFileSync(join(DATASET_DIR, "single-step.json"), "utf-8"));
const multi = JSON.parse(readFileSync(join(DATASET_DIR, "multi-step.json"), "utf-8"));
const examples = [...single, ...multi];

console.log(`Testing tool selection (top-${numTools}) on ${examples.length} examples\n`);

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
    ex.find((m: any) => m.role === "assistant")?.tool_calls?.[0]?.function?.name ?? "";
  if (!expected) continue;

  const selected = await selectTools(user, allTools, numTools, handle, TOOLS_PATH);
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

// Report
console.log(`\nTool selection recall: ${hits}/${total} (${((100 * hits) / total).toFixed(1)}%)\n`);

if (misses.length > 0) {
  console.log(`Misses (${misses.length}):\n`);
  for (const miss of misses) {
    console.log(`  "${miss.user}"`);
    console.log(`    expected: ${miss.expected}`);
    console.log(`    got:      ${miss.got.join(", ")}\n`);
  }
  process.exit(1);
} else {
  console.log("All examples have the correct tool in the top-K selection.");
}

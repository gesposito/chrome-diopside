#!/usr/bin/env bun
/**
 * Clean cached outputs that go stale between pipeline runs.
 *
 * Usage:
 *   bun run clean:eval    # remove stale eval predictions, reports, pending jobs
 *   bun run clean:model   # remove cached ONNX model (forces re-download on next infer)
 */
import { $ } from "bun";
import { join } from "node:path";

const ROOT = join(import.meta.dirname, "..");

const targets: Record<string, { dirs: string[]; files: string[]; label: string }> = {
  eval: {
    dirs: [join(ROOT, "outputs", "eval")],
    files: [],
    label: "outputs/eval/ (predictions, reports, pending jobs)",
  },
  model: {
    dirs: [join(ROOT, "outputs", "hf-cache", "gesposito")],
    files: [join(ROOT, "outputs", "tool-embeddings.json")],
    label: "outputs/hf-cache/gesposito/ + tool-embeddings.json",
  },
};

const arg = process.argv[2];
const target = arg ? targets[arg] : null;

if (!target) {
  console.error(
    `Usage: bun scripts/clean.ts <${Object.keys(targets).join("|")}>`,
  );
  process.exit(1);
}

for (const dir of target.dirs) {
  await $`rm -rf ${dir}`;
  await $`mkdir -p ${dir}`;
}
for (const file of target.files) {
  await $`rm -f ${file}`;
}
console.log(`Cleared ${target.label}`);

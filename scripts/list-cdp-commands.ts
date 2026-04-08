#!/usr/bin/env bun

// Reads raw CDP logs to build the *tool pool* — user-facing commands plus
// natural distractors from the same domains. Only the truly off-task domains
// (Runtime, IO, Fetch, Performance) are excluded.
//
// The training data only uses the user-facing subset (filtered in format-dataset.ts),
// so the distractors teach the model to discriminate without polluting examples.

import { readdirSync, readFileSync, writeFileSync, mkdirSync } from "fs";
import { join } from "path";

const ROOT = join(import.meta.dirname, "..");
const DATASET = join(ROOT, "dataset");
const FORMATTED = join(DATASET, "formatted");

// Drop entire domains that don't represent user-actionable commands.
// Runtime/IO/Fetch/Performance are pure plumbing — including them as
// distractors would just confuse the model.
const EXCLUDED_DOMAINS = new Set(["Runtime", "IO", "Fetch", "Performance"]);

const commands = new Set<string>();

for (const library of ["puppeteer", "playwright"]) {
  const dir = join(DATASET, library);
  let files: string[];
  try {
    files = readdirSync(dir).filter((f) => f.endsWith(".json"));
  } catch {
    continue;
  }

  for (const file of files) {
    const raw = JSON.parse(readFileSync(join(dir, file), "utf-8"));
    for (const cmd of raw.commands) {
      if (cmd.direction !== "send" || !cmd.method) continue;
      const domain = cmd.method.split(".")[0];
      if (EXCLUDED_DOMAINS.has(domain)) continue;
      commands.add(cmd.method);
    }
  }
}

const sorted = [...commands].sort();
mkdirSync(FORMATTED, { recursive: true });
writeFileSync(
  join(FORMATTED, "cdp-commands.json"),
  JSON.stringify(sorted, null, 2),
);
console.log(`${sorted.length} CDP commands written to dataset/formatted/cdp-commands.json`);
console.log(`(includes user-facing commands + same-domain distractors for discrimination)`);

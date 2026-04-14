#!/usr/bin/env bun

// Reads the generated training data to extract the set of CDP commands used,
// then adds same-domain distractors from the CDP protocol spec for tool
// discrimination training.

import { readFileSync, writeFileSync, mkdirSync } from "fs";
import { join } from "path";

const ROOT = join(import.meta.dirname, "..");
const FORMATTED = join(ROOT, "dataset", "formatted");

// Domains that are pure plumbing — don't include as distractors
const EXCLUDED_DOMAINS = new Set(["Runtime", "IO", "Fetch", "Performance"]);

// Collect commands from generated training data
const commands = new Set<string>();

for (const file of ["single-step.json", "multi-step.json"]) {
  const path = join(FORMATTED, file);
  let data: any[];
  try {
    data = JSON.parse(readFileSync(path, "utf-8"));
  } catch {
    continue;
  }

  for (const conversation of data) {
    for (const msg of conversation) {
      if (msg.tool_calls) {
        for (const tc of msg.tool_calls) {
          commands.add(tc.function.name);
        }
      }
    }
  }
}

// Filter out excluded domains
const filtered = [...commands].filter((cmd) => {
  const domain = cmd.split(".")[0];
  return !EXCLUDED_DOMAINS.has(domain);
});

const sorted = filtered.sort();
mkdirSync(FORMATTED, { recursive: true });
writeFileSync(
  join(FORMATTED, "cdp-commands.json"),
  JSON.stringify(sorted, null, 2),
);
console.log(`${sorted.length} CDP commands written to dataset/formatted/cdp-commands.json`);

#!/usr/bin/env bun

import { readdirSync, readFileSync, writeFileSync, mkdirSync } from "fs";
import { join } from "path";

const ROOT = join(import.meta.dirname, "..");
const DATASET = join(ROOT, "dataset");

const commands = new Map<string, number>();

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
      if (cmd.direction === "send" && cmd.method) {
        commands.set(cmd.method, (commands.get(cmd.method) || 0) + 1);
      }
    }
  }
}

const sorted = [...commands.keys()].sort();
const outputDir = join(ROOT, "dataset", "formatted");
mkdirSync(outputDir, { recursive: true });
writeFileSync(join(outputDir, "cdp-commands.json"), JSON.stringify(sorted, null, 2));
console.log(`${sorted.length} unique CDP commands written to dataset/formatted/cdp-commands.json`);

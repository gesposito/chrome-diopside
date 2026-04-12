#!/usr/bin/env bun
/**
 * Hyperparameter sweep — spawns run.py using the local Python venv.
 *
 * run.py uses W&B's Bayesian optimizer to pick hyperparameters and fires
 * async training runs on Cerebrium. This script just ensures it runs under
 * the correct Python with all dependencies available.
 *
 * Usage:
 *   bun run sweep
 */

import { spawn } from "node:child_process";
import { join } from "node:path";

const ROOT = join(import.meta.dirname, "..");
const pythonBin = process.env.PYTHON ?? join(ROOT, ".venv", "bin", "python");

const proc = spawn(pythonBin, [join(ROOT, "run.py")], {
  stdio: "inherit",
  env: { ...process.env },
});

proc.on("close", (code) => {
  process.exit(code ?? 1);
});

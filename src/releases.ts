/**
 * Load a frozen release manifest written by `bun run release`.
 *
 * Release files live in `releases/<name>.json` and capture the HF commit
 * SHAs of the dataset, base model, LoRA adapter, and ONNX export that were
 * HEAD when the release was cut.
 */

import { join } from "node:path";

export interface ReleaseArtifact {
  repo: string;
  sha: string | null;
}

export interface Release {
  name: string;
  created_at: string;
  notes: string | null;
  git_sha: string | null;
  wandb: { run_id: string; url: string };
  dataset: ReleaseArtifact;
  base_model: ReleaseArtifact;
  lora: ReleaseArtifact;
  onnx: ReleaseArtifact;
  eval_metrics: unknown;
}

const RELEASES_DIR = join(import.meta.dirname, "..", "releases");

export async function loadRelease(name: string): Promise<Release> {
  const path = join(RELEASES_DIR, `${name}.json`);
  const file = Bun.file(path);
  if (!(await file.exists())) {
    throw new Error(`No release file at ${path}`);
  }
  return JSON.parse(await file.text()) as Release;
}

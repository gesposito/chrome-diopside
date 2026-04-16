#!/usr/bin/env bun
/**
 * Upload the formatted dataset to HuggingFace Hub.
 *
 * Pushes dataset/formatted/ to a private HF dataset repo. Each push is a git
 * commit, giving automatic versioning. Training (main.py) downloads from the
 * repo at runtime instead of reading bundled files, so dataset changes don't
 * require a `cerebrium deploy`.
 *
 * Usage:
 *   bun run push-dataset
 *   bun run push-dataset --repo gesposito/chrome-diopside-dataset
 */

import { createRepo, uploadFiles } from "@huggingface/hub";
import { join } from "node:path";

const ROOT = join(import.meta.dirname, "..");
const DATASET_DIR = join(ROOT, "dataset", "formatted");
const DEFAULT_REPO = "gesposito/chrome-diopside-dataset";

async function main() {
  const repo = process.argv.includes("--repo")
    ? (process.argv[process.argv.indexOf("--repo") + 1] ?? DEFAULT_REPO)
    : DEFAULT_REPO;

  const token = process.env.HF_TOKEN;
  if (!token) {
    console.error("Error: HF_TOKEN is required. Set it in .env");
    process.exit(1);
  }

  const credentials = { accessToken: token };
  const repoId = { name: repo, type: "dataset" as const };

  // Create repo if it doesn't exist (private by default)
  try {
    await createRepo({ repo: repoId, credentials, private: true });
    console.log(`Created repo: ${repo}`);
  } catch {
    // Already exists — fine
  }

  // Collect all files in dataset/formatted/
  const fileNames: string[] = [];
  const glob = new Bun.Glob("*");
  for await (const name of glob.scan({ cwd: DATASET_DIR, onlyFiles: true })) {
    fileNames.push(name);
  }
  const files = await Promise.all(
    fileNames.map(async (name) => ({
      path: name,
      content: new Blob([await Bun.file(join(DATASET_DIR, name)).bytes()]),
    })),
  );

  console.log(`Uploading ${files.length} files to ${repo}:`);
  for (const f of files) {
    console.log(`  ${f.path} (${(f.content.size / 1024).toFixed(0)} KB)`);
  }

  await uploadFiles({
    repo: repoId,
    credentials,
    files,
    commitTitle: `Update dataset (${new Date().toISOString().split("T")[0]})`,
  });

  console.log(`Pushed to https://huggingface.co/datasets/${repo}`);

  // Touch marker so pipeline can detect dataset freshness.
  // Bun.write auto-creates parent dirs.
  const marker = join(
    import.meta.dirname,
    "..",
    "outputs",
    ".last-push-dataset",
  );
  await Bun.write(marker, new Date().toISOString());
}

main().catch((err) => {
  console.error("Fatal:", err);
  process.exit(1);
});

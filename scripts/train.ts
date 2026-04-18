#!/usr/bin/env bun
/**
 * Trigger a single training run on Cerebrium.
 *
 * Fires train_model async and prints the W&B run URL when available.
 * All hyperparameters use the defaults in main.py unless overridden.
 *
 * Usage:
 *   bun run train --name v9-experiment
 *   bun run train --name v9 --hub-repo gesposito/chrome-diopside
 *   bun run train --name v9 --lora-r 64
 */

import { loadRelease } from "../src/releases.ts";

const CEREBRIUM_API_KEY = process.env.CEREBRIUM_API_KEY;
const ENDPOINT_BASE = (
  process.env.CEREBRIUM_ENDPOINT_URL ??
  "https://api.aws.us-east-1.cerebrium.ai/v4/p-xxxxxxxx/chrome-diopside-train"
).replace(/\/$/, "");

if (!CEREBRIUM_API_KEY) {
  console.error("Error: CEREBRIUM_API_KEY is required. Set it in .env");
  process.exit(1);
}

function parseArgs(): Record<string, unknown> {
  const argv = process.argv.slice(2);
  const params: Record<string, unknown> = {};

  for (let i = 0; i < argv.length; i++) {
    const flag = argv[i];
    if (flag === "-h" || flag === "--help") {
      console.log(
        "Usage: bun run train --name <run_name> [options]\n\n" +
          "Options:\n" +
          "  --name <name>               Run name (required)\n" +
          "  --hub-repo <repo>           Push LoRA to HF Hub on completion\n" +
          "  --release <name>            Pin dataset commit SHA from releases/<name>.json\n" +
          "  --dataset-revision <sha>    Pin dataset to a specific HF commit SHA directly\n" +
          "  --lora-r <n>                LoRA rank (default: 32)\n" +
          "  --lora-alpha <n>            LoRA alpha (default: 64)\n" +
          "  --learning-rate <n>         Learning rate (default: 2e-4)\n" +
          "  --num-train-epochs <n>      Epochs (default: 3)\n" +
          "  --batch-size <n>            Per-device batch size (default: 1)\n" +
          "  --max-examples-per-tool <n> Cap examples per tool (default: 50, 0=off)\n" +
          "  --lr-scheduler-type <s>     constant|linear|cosine (default: linear)\n",
      );
      process.exit(0);
    }

    const value = argv[++i];
    switch (flag) {
      case "--name":
        params.run_name = value;
        break;
      case "--hub-repo":
        params.hub_repo = value;
        break;
      case "--release":
        params._release_name = value;
        break;
      case "--dataset-revision":
        params.dataset_revision = value;
        break;
      case "--lora-r":
        params.lora_r = Number(value);
        break;
      case "--lora-alpha":
        params.lora_alpha = Number(value);
        break;
      case "--learning-rate":
        params.learning_rate = Number(value);
        break;
      case "--num-train-epochs":
        params.num_train_epochs = Number(value);
        break;
      case "--batch-size":
        params.batch_size = Number(value);
        break;
      case "--max-examples-per-tool":
        params.max_examples_per_tool = Number(value);
        break;
      case "--lr-scheduler-type":
        params.lr_scheduler_type = value;
        break;
      default:
        console.error(`Unknown flag: ${flag}`);
        process.exit(1);
    }
  }

  if (!params.run_name) {
    console.error("Error: --name is required");
    process.exit(1);
  }

  return params;
}

async function main() {
  const params = parseArgs();

  // Resolve --release <name> → dataset_revision (unless already set directly)
  if (params._release_name) {
    const release = await loadRelease(params._release_name as string);
    if (release.dataset.sha && !params.dataset_revision) {
      params.dataset_revision = release.dataset.sha;
    }
    console.log(
      `Release ${release.name} → dataset@${release.dataset.sha?.slice(0, 8) ?? "HEAD"}`,
    );
    delete params._release_name;
  }

  const url = `${ENDPOINT_BASE}/train_model?async=true`;

  console.log(`Training: ${params.run_name}`);
  console.log(`Params: ${JSON.stringify(params, null, 2)}\n`);

  const res = await fetch(url, {
    method: "POST",
    headers: {
      Authorization: `Bearer ${CEREBRIUM_API_KEY}`,
      "Content-Type": "application/json",
    },
    body: JSON.stringify({ params }),
  });

  if (res.status !== 202) {
    const text = await res.text();
    console.error(`Failed (${res.status}): ${text.slice(0, 300)}`);
    process.exit(1);
  }

  const body = (await res.json()) as { run_id?: string };
  console.log(`Triggered → Cerebrium run_id: ${body.run_id}`);
  console.log(`\nMonitor: bun run pipeline`);
  if (params.hub_repo) {
    console.log(`Model will be pushed to: ${params.hub_repo}`);
  }
}

main().catch((err) => {
  console.error("Fatal:", err);
  process.exit(1);
});

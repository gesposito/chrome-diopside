#!/usr/bin/env bun
/**
 * Convert a trained LoRA to ONNX for cross-platform local inference.
 *
 * Calls the convert_to_onnx endpoint on Cerebrium, which merges the LoRA
 * into the base model and exports ONNX. The result is uploaded to a
 * HuggingFace Hub repo for download.
 *
 * After conversion, inference runs in pure Bun/Node via
 * @huggingface/transformers + onnxruntime-node. No Python at runtime.
 *
 * Usage:
 *   bun run convert lpm34vo5                          # W&B run ID
 *   bun run convert lpm34vo5 --repo gesposito/chrome-diopside
 *   bun run convert --path /persistent-storage/.../lora
 */

const CEREBRIUM_API_KEY = process.env.CEREBRIUM_API_KEY;
const ENDPOINT_BASE = (
  process.env.CEREBRIUM_ENDPOINT_URL ??
  "https://api.aws.us-east-1.cerebrium.ai/v4/p-xxxxxxxx/chrome-diopside-train"
).replace(/\/$/, "");
const DEFAULT_REPO = "gesposito/chrome-diopside";

if (!CEREBRIUM_API_KEY) {
  console.error("Error: CEREBRIUM_API_KEY is required. Set it in .env");
  process.exit(1);
}

interface CliArgs {
  runId?: string;
  loraPath?: string;
  hubRepo: string;
}

function parseArgs(): CliArgs {
  const args: CliArgs = {
    hubRepo: DEFAULT_REPO,
  };

  const argv = process.argv.slice(2);
  for (let i = 0; i < argv.length; i++) {
    switch (argv[i]) {
      case "--repo":
        args.hubRepo = argv[++i];
        break;
      case "--path":
        args.loraPath = argv[++i];
        break;
      case "-h":
      case "--help":
        console.log(
          "Usage: bun run convert <wandb_run_id> [--repo <hf_repo>]\n" +
            "       bun run convert --path <lora_path> [--repo <hf_repo>]",
        );
        process.exit(0);
      default:
        if (!argv[i].startsWith("-")) {
          args.runId = argv[i];
        }
    }
  }

  if (!args.runId && !args.loraPath) {
    console.error("Error: pass a W&B run ID or --path <lora_path>");
    process.exit(1);
  }

  args.loraPath ??= `/persistent-storage/functiongemma-cdp-${args.runId}/lora`;

  return args;
}

async function main() {
  const args = parseArgs();
  const onnxRepo = `${args.hubRepo}-onnx`;
  const url = `${ENDPOINT_BASE}/convert_to_onnx`;

  console.log(`Converting to ONNX on Cerebrium:`);
  console.log(`  LoRA: ${args.loraPath}`);
  console.log(`  Upload to: ${onnxRepo}\n`);

  const res = await fetch(url, {
    method: "POST",
    headers: {
      Authorization: `Bearer ${CEREBRIUM_API_KEY}`,
      "Content-Type": "application/json",
    },
    body: JSON.stringify({
      params: {
        lora_path: args.loraPath,
        hub_repo: args.hubRepo,
      },
    }),
    signal: AbortSignal.timeout(15 * 60 * 1000), // 15 min
  });

  if (!res.ok) {
    const text = await res.text();
    console.error(`Cerebrium returned ${res.status}: ${text.slice(0, 300)}`);
    process.exit(1);
  }

  const body = (await res.json()) as any;
  const result = body.result ?? body;

  if (result.error) {
    console.error(`Conversion failed: ${result.error}`);
    process.exit(1);
  }

  console.log(`\nONNX model uploaded to: ${result.hub_url}`);
  console.log(`\nTo run inference in Bun (no Python needed):`);
  console.log(`  import { pipeline } from "@huggingface/transformers";`);
  console.log(`  const generator = await pipeline("text-generation", "${onnxRepo}");`);
}

main().catch((err) => {
  console.error("Fatal:", err);
  process.exit(1);
});

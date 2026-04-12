#!/usr/bin/env bun
/**
 * Merge a LoRA adapter into the base model and push to HuggingFace Hub.
 *
 * Calls the merge_and_push endpoint on Cerebrium. The merged model
 * (safetensors + tokenizer) loads directly in @huggingface/transformers
 * in Bun/Node — no ONNX/GGUF conversion needed.
 *
 * This bypasses all conversion compatibility issues with FunctionGemma's
 * custom tokenizer and Gemma 3 architecture.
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

  console.log(`Converting to ONNX on Cerebrium (transformers 4.x):`);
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
    signal: AbortSignal.timeout(10 * 60 * 1000),
  });

  if (!res.ok) {
    const text = await res.text();
    console.error(`Cerebrium returned ${res.status}: ${text.slice(0, 300)}`);
    process.exit(1);
  }

  const body = (await res.json()) as any;
  const result = body.result ?? body;

  if (result.error) {
    console.error(`Failed: ${result.error}`);
    process.exit(1);
  }

  console.log(`\nMerged model uploaded to: ${result.hub_url}`);
  console.log(`\nRun inference in Bun (no Python needed):`);
  console.log(`  bun run infer "navigate to github.com"`);
}

main().catch((err) => {
  console.error("Fatal:", err);
  process.exit(1);
});

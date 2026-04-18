#!/usr/bin/env bun
/**
 * Push a trained LoRA from Cerebrium's persistent storage to HuggingFace Hub.
 *
 * Calls the push_lora endpoint on Cerebrium. The LoRA path is constructed
 * from a W&B run ID, or you can pass a full path directly.
 *
 * Usage:
 *   bun run push lpm34vo5                    # W&B run ID → auto-constructs path
 *   bun run push --path /persistent-storage/functiongemma-cdp-lpm34vo5/lora
 *   bun run push lpm34vo5 --repo gesposito/chrome-diopside  # custom repo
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

function parseArgs() {
  const argv = process.argv.slice(2);
  let runId: string | undefined;
  let loraPath: string | undefined;
  let repo = DEFAULT_REPO;

  for (let i = 0; i < argv.length; i++) {
    if (argv[i] === "--path") {
      loraPath = argv[++i];
    } else if (argv[i] === "--repo") {
      repo = argv[++i];
    } else if (argv[i] === "-h" || argv[i] === "--help") {
      console.log(
        "Usage: bun run push <wandb_run_id> [--repo <hf_repo>]\n" +
          "       bun run push --path <lora_path> [--repo <hf_repo>]",
      );
      process.exit(0);
    } else if (!argv[i].startsWith("-")) {
      runId = argv[i];
    }
  }

  if (!runId && !loraPath) {
    console.error("Error: pass a W&B run ID or --path <lora_path>");
    process.exit(1);
  }

  loraPath ??= `/persistent-storage/functiongemma-cdp-${runId}/lora`;

  return { loraPath, repo };
}

async function main() {
  const { loraPath, repo } = parseArgs();
  const url = `${ENDPOINT_BASE}/push_lora`;

  console.log(`Pushing LoRA to HuggingFace Hub:`);
  console.log(`  from: ${loraPath}`);
  console.log(`  to:   ${repo}\n`);

  const res = await fetch(url, {
    method: "POST",
    headers: {
      Authorization: `Bearer ${CEREBRIUM_API_KEY}`,
      "Content-Type": "application/json",
    },
    body: JSON.stringify({
      params: { hub_repo: repo, lora_path: loraPath },
    }),
    signal: AbortSignal.timeout(60_000),
  });

  if (!res.ok) {
    const text = await res.text();
    console.error(`Failed (${res.status}): ${text}`);
    process.exit(1);
  }

  const body = (await res.json()) as any;
  const result = body.result ?? body;

  if (result.error) {
    console.error(`Error: ${result.error}`);
    process.exit(1);
  }

  console.log(`Pushed: ${result.hub_url}`);
}

main().catch((err) => {
  console.error("Fatal:", err);
  process.exit(1);
});

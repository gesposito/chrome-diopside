#!/usr/bin/env bun
/**
 * Freeze a production release: capture dataset/base/LoRA/ONNX commit SHAs,
 * W&B run, eval metrics, and current git SHA into releases/<name>.json so
 * the bundle is reproducible.
 *
 * Usage:
 *   bun run release v19 <wandb_run_id>                 # full form (both positional)
 *   bun run release v19 --run h0qiilug                 # name positional, runId flag
 *   bun run release --run h0qiilug                     # runId only; name auto-generated
 *   bun run release v19 h0qiilug --notes "..."
 *   bun run release v19 h0qiilug --lora-repo me/custom
 *
 * The pipeline Ship stage invokes the third form (--run from selected W&B run).
 *
 * After writing, tag the commit:
 *   git add releases/v19.json && git commit -m "Release v19"
 *   git tag v19 && git push --tags
 */

import { join } from "node:path";

const ROOT = join(import.meta.dirname, "..");
const RELEASES_DIR = join(ROOT, "releases");
const REPORT_PATH = join(ROOT, "outputs", "eval", "exec-report.json");

const DEFAULTS = {
  datasetRepo: "gesposito/chrome-diopside-dataset",
  baseModel: "unsloth/functiongemma-270m-it",
  loraRepo: "gesposito/chrome-diopside",
  onnxRepo: "gesposito/chrome-diopside-onnx",
  wandbProject: process.env.WANDB_PROJECT ?? "nutcore/chrome-diopside",
};

interface Args {
  name: string;
  wandbRunId: string;
  notes?: string;
  datasetRepo: string;
  baseModel: string;
  loraRepo: string;
  onnxRepo: string;
}

function autoName(runId: string): string {
  const date = new Date().toISOString().slice(0, 10).replace(/-/g, "");
  return `r-${date}-${runId.slice(0, 6)}`;
}

function parseArgs(): Args {
  const argv = process.argv.slice(2);
  const help =
    "Usage:\n" +
    "  bun run release <name> <run_id>        # both positional\n" +
    "  bun run release <name> --run <run_id>\n" +
    "  bun run release --run <run_id>         # name auto-generated\n\n" +
    "Options:\n" +
    `  --run <id>                 W&B run ID (required unless given positionally)\n` +
    `  --notes <text>             Free-form description\n` +
    `  --dataset-repo <id>        HF dataset repo (default: ${DEFAULTS.datasetRepo})\n` +
    `  --base-model <id>          HF base model (default: ${DEFAULTS.baseModel})\n` +
    `  --lora-repo <id>           HF LoRA repo (default: ${DEFAULTS.loraRepo})\n` +
    `  --onnx-repo <id>           HF ONNX repo (default: ${DEFAULTS.onnxRepo})\n`;
  if (argv.includes("-h") || argv.includes("--help")) {
    console.log(help);
    process.exit(0);
  }

  const args: Args = {
    name: "",
    wandbRunId: "",
    datasetRepo: DEFAULTS.datasetRepo,
    baseModel: DEFAULTS.baseModel,
    loraRepo: DEFAULTS.loraRepo,
    onnxRepo: DEFAULTS.onnxRepo,
  };

  const positional: string[] = [];
  let runFromFlag: string | undefined;

  for (let i = 0; i < argv.length; i++) {
    const a = argv[i]!;
    switch (a) {
      case "--run":
        runFromFlag = argv[++i];
        break;
      case "--notes":
        args.notes = argv[++i];
        break;
      case "--dataset-repo":
        args.datasetRepo = argv[++i] ?? args.datasetRepo;
        break;
      case "--base-model":
        args.baseModel = argv[++i] ?? args.baseModel;
        break;
      case "--lora-repo":
        args.loraRepo = argv[++i] ?? args.loraRepo;
        break;
      case "--onnx-repo":
        args.onnxRepo = argv[++i] ?? args.onnxRepo;
        break;
      default:
        if (a.startsWith("--")) {
          console.error(`Unknown flag: ${a}`);
          process.exit(1);
        }
        positional.push(a);
    }
  }

  if (runFromFlag) {
    args.wandbRunId = runFromFlag;
    args.name = positional[0] ?? autoName(runFromFlag);
  } else if (positional.length >= 2) {
    args.name = positional[0]!;
    args.wandbRunId = positional[1]!;
  } else {
    console.error(help);
    process.exit(1);
  }

  return args;
}

async function fetchHfSha(
  kind: "models" | "datasets",
  repo: string,
  token: string | undefined,
): Promise<string> {
  const url = `https://huggingface.co/api/${kind}/${repo}`;
  const headers: Record<string, string> = {};
  if (token) headers.Authorization = `Bearer ${token}`;
  const res = await fetch(url, { headers });
  if (!res.ok) {
    const body = (await res.text()).slice(0, 200);
    throw new Error(`HF API ${res.status} for ${url}: ${body}`);
  }
  const data = (await res.json()) as { sha?: string };
  if (!data.sha) throw new Error(`No sha in HF response for ${repo}`);
  return data.sha;
}

async function currentGitSha(): Promise<string | null> {
  const proc = Bun.spawn(["git", "rev-parse", "HEAD"], {
    cwd: ROOT,
    stdout: "pipe",
    stderr: "pipe",
  });
  const out = await new Response(proc.stdout).text();
  const exit = await proc.exited;
  if (exit !== 0) return null;
  return out.trim();
}

interface EvalMetrics {
  total_samples: number;
  tool_match: number;
  params_match: number;
  combined: number;
  false_positives: number;
}

async function readEvalMetrics(): Promise<EvalMetrics | null> {
  const file = Bun.file(REPORT_PATH);
  if (!(await file.exists())) return null;

  interface JudgedSample {
    toolMatch: boolean;
    paramsMatch: boolean;
    predictedSkipped?: boolean;
    predictedExec?: { ok: boolean };
  }
  const report = JSON.parse(await file.text()) as { judged: JudgedSample[] };
  const j = report.judged ?? [];
  if (j.length === 0) return null;

  let toolMatch = 0;
  let paramsMatch = 0;
  let combined = 0;
  let fp = 0;
  for (const s of j) {
    if (s.toolMatch) toolMatch++;
    if (s.paramsMatch) paramsMatch++;
    const predOk = s.predictedSkipped || s.predictedExec?.ok;
    if (s.toolMatch && predOk) combined++;
    if (
      s.toolMatch &&
      s.predictedExec &&
      !s.predictedExec.ok &&
      !s.predictedSkipped
    ) {
      fp++;
    }
  }
  const n = j.length;
  return {
    total_samples: n,
    tool_match: toolMatch / n,
    params_match: paramsMatch / n,
    combined: combined / n,
    false_positives: fp / n,
  };
}

async function main() {
  const args = parseArgs();
  const token = process.env.HF_TOKEN;
  if (!token) {
    console.error(
      "Warning: HF_TOKEN not set — SHA fetches for private repos will 401.",
    );
  }

  console.error(`Freezing ${args.name} (W&B run ${args.wandbRunId})...`);

  const [datasetSha, baseModelSha, loraSha, onnxSha, gitSha, metrics] =
    await Promise.all([
      fetchHfSha("datasets", args.datasetRepo, token).catch((e: Error) => {
        console.error(`  dataset: ${e.message}`);
        return null;
      }),
      fetchHfSha("models", args.baseModel, token).catch((e: Error) => {
        console.error(`  base model: ${e.message}`);
        return null;
      }),
      fetchHfSha("models", args.loraRepo, token).catch((e: Error) => {
        console.error(`  lora: ${e.message}`);
        return null;
      }),
      fetchHfSha("models", args.onnxRepo, token).catch((e: Error) => {
        console.error(`  onnx: ${e.message}`);
        return null;
      }),
      currentGitSha(),
      readEvalMetrics(),
    ]);

  const release = {
    name: args.name,
    created_at: new Date().toISOString(),
    notes: args.notes ?? null,
    git_sha: gitSha,
    wandb: {
      run_id: args.wandbRunId,
      url: `https://wandb.ai/${DEFAULTS.wandbProject}/runs/${args.wandbRunId}`,
    },
    dataset: { repo: args.datasetRepo, sha: datasetSha },
    base_model: { repo: args.baseModel, sha: baseModelSha },
    lora: { repo: args.loraRepo, sha: loraSha },
    onnx: { repo: args.onnxRepo, sha: onnxSha },
    eval_metrics: metrics,
  };

  const outPath = join(RELEASES_DIR, `${args.name}.json`);
  await Bun.write(outPath, JSON.stringify(release, null, 2));
  console.error(`\nWritten: ${outPath}\n`);
  console.error(`Next:`);
  console.error(
    `  git add releases/${args.name}.json && git commit -m "Release ${args.name}"`,
  );
  console.error(`  git tag ${args.name}`);
  console.error(`  git push --tags`);
}

main().catch((err) => {
  console.error("Fatal:", err);
  process.exit(1);
});

#!/usr/bin/env bun
/**
 * Poll a W&B run until it reaches a terminal state.
 *
 * Cerebrium has no GET endpoint for async run status, `runs list --async`
 * never transitions off `processing`, and `cerebrium logs --since` is
 * flaky (500 errors, 0-line returns, 200-line cap). W&B's GraphQL is
 * reliable and returns both state and final summary metrics directly —
 * so for anything that calls `wandb.init()` (all training runs), this
 * is the cleanest way to wait for completion.
 *
 * Usage:
 *   bun run watch v22                 # watch the most recent run named "v22"
 *   bun run watch --id vj1ycokp       # watch by W&B run id directly
 *   bun run watch v22 --interval 30   # custom poll interval (seconds, default 15)
 *   bun run watch v22 --timeout 3600  # hard stop after N seconds
 *
 * Exit codes:
 *   0 — run finished successfully
 *   1 — usage / setup error
 *   2 — run crashed / failed
 *   3 — timeout waiting for terminal state
 */
import { fetchRecentRuns, fetchRun, type WandbRun } from "./pipeline/wandb";

interface Args {
  displayName?: string;
  runId?: string;
  interval: number;
  timeout: number;
}

function parseArgs(): Args {
  const argv = process.argv.slice(2);
  const args: Args = { interval: 15, timeout: 0 };

  for (let i = 0; i < argv.length; i++) {
    const flag = argv[i];
    if (flag === "-h" || flag === "--help") {
      console.log(
        "Usage: bun run watch <run_name> [options]\n" +
          "       bun run watch --id <wandb_run_id> [options]\n\n" +
          "Options:\n" +
          "  --id <wandb_id>       Watch by W&B run id (e.g. vj1ycokp)\n" +
          "  --interval <seconds>  Poll interval (default 15)\n" +
          "  --timeout <seconds>   Hard stop after N seconds (default: no limit)\n",
      );
      process.exit(0);
    }
    if (flag === "--id") {
      args.runId = argv[++i];
    } else if (flag === "--interval") {
      args.interval = Number(argv[++i]);
    } else if (flag === "--timeout") {
      args.timeout = Number(argv[++i]);
    } else if (!flag.startsWith("--") && !args.displayName) {
      args.displayName = flag;
    } else {
      console.error(`Unknown flag: ${flag}`);
      process.exit(1);
    }
  }

  if (!args.displayName && !args.runId) {
    console.error("Error: pass a run name or --id <wandb_id>");
    process.exit(1);
  }
  return args;
}

async function resolveRunId(displayName: string, intervalSec: number): Promise<string> {
  // Cerebrium async runs take ~30-90s to boot the container and call
  // `wandb.init()` — the run may not be visible in wandb immediately
  // after we trigger it. Retry until it appears (the caller's --timeout
  // bounds total wait).
  for (;;) {
    const runs = await fetchRecentRuns();
    const match = runs.find((r) => r.displayName === displayName);
    if (match) return match.name;
    const recent = runs
      .slice(0, 5)
      .map((r) => `  ${r.displayName} (${r.name}, ${r.state})`)
      .join("\n");
    console.error(
      `[${new Date().toISOString()}] waiting for wandb run "${displayName}" — not yet visible. Recent:\n${recent}`,
    );
    await Bun.sleep(intervalSec * 1000);
  }
}

const TERMINAL_STATES = new Set(["finished", "crashed", "failed", "killed"]);

function formatMetrics(summaryJson: string): string {
  if (!summaryJson) return "(no summary)";
  try {
    const s = JSON.parse(summaryJson) as Record<string, unknown>;
    const interesting = [
      "train_loss",
      "eval/loss",
      "train/loss",
      "train_runtime",
      "train/global_step",
      "train/epoch",
      "_runtime",
    ];
    const out: string[] = [];
    for (const key of interesting) {
      if (key in s) {
        const v = s[key];
        const formatted =
          typeof v === "number" ? (Number.isInteger(v) ? String(v) : v.toFixed(4)) : String(v);
        out.push(`${key}=${formatted}`);
      }
    }
    return out.length > 0 ? out.join(" | ") : JSON.stringify(s).slice(0, 200);
  } catch {
    return summaryJson.slice(0, 200);
  }
}

async function main() {
  const args = parseArgs();

  const runId = args.runId ?? (await resolveRunId(args.displayName!, args.interval));
  console.error(`Watching W&B run ${runId}${args.displayName ? ` (${args.displayName})` : ""}`);

  const startedAt = Date.now();
  let lastState = "";
  let lastStep = "";

  while (true) {
    let run: WandbRun;
    try {
      run = await fetchRun(runId);
    } catch (err) {
      console.error(`[${new Date().toISOString()}] wandb fetch failed: ${err}`);
      await Bun.sleep(args.interval * 1000);
      continue;
    }

    if (!run) {
      console.error(`Run ${runId} not found`);
      process.exit(1);
    }

    const summary = run.summaryMetrics
      ? (JSON.parse(run.summaryMetrics) as Record<string, unknown>)
      : {};
    const step = summary["train/global_step"] ?? summary._step ?? "—";
    const stepStr = String(step);

    if (run.state !== lastState || stepStr !== lastStep) {
      const runtime = summary._runtime ?? summary.runtime ?? "—";
      console.error(
        `[${new Date().toISOString()}] state=${run.state} step=${stepStr} runtime=${runtime}s`,
      );
      lastState = run.state;
      lastStep = stepStr;
    }

    if (TERMINAL_STATES.has(run.state)) {
      console.log(`\nFinal state: ${run.state}`);
      console.log(`Metrics: ${formatMetrics(run.summaryMetrics)}`);
      console.log(
        `URL: https://wandb.ai/${process.env.WANDB_ENTITY ?? ""}/${process.env.WANDB_PROJECT ?? "chrome-diopside"}/runs/${runId}`,
      );
      process.exit(run.state === "finished" ? 0 : 2);
    }

    if (args.timeout > 0 && (Date.now() - startedAt) / 1000 > args.timeout) {
      console.error(`Timed out after ${args.timeout}s (still ${run.state})`);
      process.exit(3);
    }

    await Bun.sleep(args.interval * 1000);
  }
}

main().catch((err) => {
  console.error("Fatal:", err);
  process.exit(1);
});

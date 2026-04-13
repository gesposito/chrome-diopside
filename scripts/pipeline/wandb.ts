/**
 * W&B GraphQL client — types, queries, and helpers for training runs.
 */

const WANDB_ENTITY = process.env.WANDB_ENTITY ?? "";
const WANDB_PROJECT = process.env.WANDB_PROJECT ?? "chrome-diopside";
const WANDB_API = "https://api.wandb.ai/graphql";

export function loraPath(runId: string): string {
  return `/persistent-storage/functiongemma-cdp-${runId}/lora`;
}

// ---------------------------------------------------------------------------
// Types
// ---------------------------------------------------------------------------

export interface WandbRun {
  name: string; // wandb run ID (e.g. "abc12345")
  displayName: string; // human name (e.g. "v2-clean-data")
  state: string;
  config: string; // JSON
  summaryMetrics: string; // JSON
  createdAt: string;
}

// ---------------------------------------------------------------------------
// GraphQL
// ---------------------------------------------------------------------------

async function wandbQuery(
  query: string,
  variables?: Record<string, unknown>,
): Promise<any> {
  const key = process.env.WANDB_API_KEY;
  if (!key) throw new Error("WANDB_API_KEY is required");

  const res = await fetch(WANDB_API, {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
      Authorization: `Basic ${btoa(`api:${key}`)}`,
    },
    body: JSON.stringify({ query, variables }),
  });

  if (!res.ok) throw new Error(`W&B API ${res.status}: ${await res.text()}`);
  const body = await res.json();
  if (body.errors) throw new Error(`W&B GraphQL: ${body.errors[0].message}`);
  return body.data;
}

export async function fetchRecentRuns(): Promise<WandbRun[]> {
  const data = await wandbQuery(`{
    project(name: "${WANDB_PROJECT}", entityName: "${WANDB_ENTITY}") {
      runs(first: 20, order: "-created_at") {
        edges { node { name displayName state config summaryMetrics createdAt } }
      }
    }
  }`);
  return data.project.runs.edges.map((e: any) => e.node);
}

export async function fetchRun(runId: string): Promise<WandbRun> {
  const data = await wandbQuery(
    `query($runId: String!) {
      project(name: "${WANDB_PROJECT}", entityName: "${WANDB_ENTITY}") {
        run(name: $runId) { name displayName state config summaryMetrics createdAt }
      }
    }`,
    { runId },
  );
  return data.project.run;
}

export async function fetchSweepRuns(sweepId: string): Promise<WandbRun[]> {
  const data = await wandbQuery(
    `query($sweepId: String!) {
      project(name: "${WANDB_PROJECT}", entityName: "${WANDB_ENTITY}") {
        sweep(sweepName: $sweepId) {
          runs { edges { node { name displayName state config summaryMetrics createdAt } } }
        }
      }
    }`,
    { sweepId },
  );
  return data.project.sweep.runs.edges.map((e: any) => e.node);
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

export function parseMetrics(run: WandbRun) {
  try {
    return JSON.parse(run.summaryMetrics || "{}");
  } catch {
    return {};
  }
}

export function parseConfig(run: WandbRun) {
  try {
    return JSON.parse(run.config || "{}");
  } catch {
    return {};
  }
}

export function fmt(n: number | undefined): string {
  if (n == null || isNaN(n)) return "\u2014";
  return n.toFixed(4);
}

export function bestFinishedRun(runs: WandbRun[]): WandbRun | null {
  const finished = runs.filter((r) => r.state === "finished");
  if (finished.length === 0) return null;
  return finished.sort((a, b) => {
    const la = parseMetrics(a)["eval/loss"] ?? Infinity;
    const lb = parseMetrics(b)["eval/loss"] ?? Infinity;
    return la - lb;
  })[0];
}

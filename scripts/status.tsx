#!/usr/bin/env bun
import React, { useState, useEffect } from "react";
import { render, Box, Text, useInput, useApp } from "ink";
import { $ } from "bun";

// ---------------------------------------------------------------------------
// Config
// ---------------------------------------------------------------------------

const WANDB_ENTITY = process.env.WANDB_ENTITY ?? "";
const WANDB_PROJECT = process.env.WANDB_PROJECT ?? "chrome-diopside";
const WANDB_API = "https://api.wandb.ai/graphql";

function loraPath(runId: string): string {
  return `/persistent-storage/functiongemma-cdp-${runId}/lora`;
}

// ---------------------------------------------------------------------------
// W&B GraphQL
// ---------------------------------------------------------------------------

interface WandbRun {
  name: string; // wandb run ID (e.g. "abc12345")
  displayName: string; // human name (e.g. "v2-clean-data")
  state: string;
  config: string; // JSON
  summaryMetrics: string; // JSON
  createdAt: string;
}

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

async function fetchRecentRuns(): Promise<WandbRun[]> {
  const data = await wandbQuery(`{
    project(name: "${WANDB_PROJECT}", entityName: "${WANDB_ENTITY}") {
      runs(first: 20, order: "-created_at") {
        edges { node { name displayName state config summaryMetrics createdAt } }
      }
    }
  }`);
  return data.project.runs.edges.map((e: any) => e.node);
}

async function fetchRun(runId: string): Promise<WandbRun> {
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

async function fetchSweepRuns(sweepId: string): Promise<WandbRun[]> {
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

function parseMetrics(run: WandbRun) {
  try {
    return JSON.parse(run.summaryMetrics || "{}");
  } catch {
    return {};
  }
}

function parseConfig(run: WandbRun) {
  try {
    return JSON.parse(run.config || "{}");
  } catch {
    return {};
  }
}

function fmt(n: number | undefined): string {
  if (n == null || isNaN(n)) return "\u2014";
  return n.toFixed(4);
}

function bestFinishedRun(runs: WandbRun[]): WandbRun | null {
  const finished = runs.filter((r) => r.state === "finished");
  if (finished.length === 0) return null;
  return finished.sort((a, b) => {
    const la = parseMetrics(a)["eval/loss"] ?? Infinity;
    const lb = parseMetrics(b)["eval/loss"] ?? Infinity;
    return la - lb;
  })[0];
}

// ---------------------------------------------------------------------------
// Components
// ---------------------------------------------------------------------------

function StateTag({ state }: { state: string }) {
  const color =
    state === "finished"
      ? "green"
      : state === "running"
        ? "yellow"
        : state === "crashed" || state === "failed"
          ? "red"
          : "gray";
  return <Text color={color}>{state.padEnd(10)}</Text>;
}

function RunTable({
  runs,
  onSelect,
}: {
  runs: WandbRun[];
  onSelect: (run: WandbRun) => void;
}) {
  const [cursor, setCursor] = useState(0);

  useInput((input, key) => {
    if (key.upArrow) setCursor((c) => Math.max(0, c - 1));
    if (key.downArrow) setCursor((c) => Math.min(runs.length - 1, c + 1));
    if (key.return) {
      const run = runs[cursor];
      if (run?.state === "finished") onSelect(run);
    }
  });

  return (
    <Box flexDirection="column">
      <Box gap={1}>
        <Text bold color="white">
          {"  Name".padEnd(32)}
        </Text>
        <Text bold color="white">
          {"Status".padEnd(10)}
        </Text>
        <Text bold color="white">
          {"eval/loss".padEnd(10)}
        </Text>
        <Text bold color="white">
          {"train/loss".padEnd(10)}
        </Text>
        <Text bold color="white">
          lora_path
        </Text>
      </Box>
      {runs.map((run, i) => {
        const m = parseMetrics(run);
        const label = run.displayName
          ? `${run.displayName} (${run.name})`
          : run.name;
        const pointer = i === cursor ? "> " : "  ";
        const isCurrent = i === cursor;
        return (
          <Box key={run.name} gap={1}>
            <Text
              color={isCurrent ? "cyan" : undefined}
              bold={isCurrent}
            >
              {(pointer + label).padEnd(32)}
            </Text>
            <StateTag state={run.state} />
            <Text>{fmt(m["eval/loss"]).padEnd(10)}</Text>
            <Text>{fmt(m["train/loss"]).padEnd(10)}</Text>
            <Text dimColor>
              {run.state === "finished" ? loraPath(run.name) : "\u2014"}
            </Text>
          </Box>
        );
      })}
      <Box marginTop={1}>
        <Text dimColor>
          Arrow keys to move, Enter to eval a finished run, Ctrl+C to quit
        </Text>
      </Box>
    </Box>
  );
}

function SweepTable({ runs, sweepId }: { runs: WandbRun[]; sweepId: string }) {
  const sorted = [...runs]
    .filter((r) => r.state === "finished")
    .sort((a, b) => {
      const la = parseMetrics(a)["eval/loss"] ?? Infinity;
      const lb = parseMetrics(b)["eval/loss"] ?? Infinity;
      return la - lb;
    });

  const winner = sorted[0];

  return (
    <Box flexDirection="column" gap={1}>
      <Text bold>Sweep {sweepId} ranking by eval/loss:</Text>
      <Box flexDirection="column">
        {sorted.map((run, i) => {
          const m = parseMetrics(run);
          const c = parseConfig(run);
          const tag = i === 0 ? " *" : "";
          return (
            <Box key={run.name} gap={1}>
              <Text color={i === 0 ? "green" : "white"}>
                {`${(i + 1).toString().padStart(3)}. ${(run.displayName || run.name).padEnd(20)}`}
              </Text>
              <Text dimColor>
                lr={c.learning_rate ?? "?"} r={c.lora_r ?? "?"}
              </Text>
              <Text>
                eval/loss: {fmt(m["eval/loss"])}
                {tag}
              </Text>
            </Box>
          );
        })}
      </Box>
      {winner && (
        <Box flexDirection="column">
          <Text bold color="green">
            Winner: {winner.displayName || winner.name} ({winner.name})
          </Text>
          <Text dimColor>Eval command:</Text>
          <Text>bun run eval --remote {loraPath(winner.name)}</Text>
        </Box>
      )}
    </Box>
  );
}

// ---------------------------------------------------------------------------
// App
// ---------------------------------------------------------------------------

type Mode =
  | { type: "list" }
  | { type: "sweep"; sweepId: string };

function SelectedRun({ run }: { run: WandbRun }) {
  const { exit } = useApp();
  const m = parseMetrics(run);
  const label = run.displayName
    ? `${run.displayName} (${run.name})`
    : run.name;

  useEffect(() => {
    exit();
  }, []);

  return (
    <Box flexDirection="column">
      <Text>
        Selected: {label} {"\u2014"} eval/loss: {fmt(m["eval/loss"])}
      </Text>
      <Text />
      <Text dimColor>Run eval with:</Text>
      <Text bold>  bun run eval --remote {run.name}</Text>
    </Box>
  );
}

function App({ mode }: { mode: Mode }) {
  const [status, setStatus] = useState<"loading" | "done" | "error">("loading");
  const [runs, setRuns] = useState<WandbRun[]>([]);
  const [selectedRun, setSelectedRun] = useState<WandbRun | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    (async () => {
      try {
        if (mode.type === "list") {
          const r = await fetchRecentRuns();
          setRuns(r);
          setStatus("done");
        } else if (mode.type === "sweep") {
          const r = await fetchSweepRuns(mode.sweepId);
          setRuns(r);
          setStatus("done");
        }
      } catch (e: any) {
        setError(e.message);
        setStatus("error");
      }
    })();
  }, []);

  if (status === "loading") {
    return <Text color="yellow">Loading from W&B...</Text>;
  }

  if (status === "error") {
    return <Text color="red">Error: {error}</Text>;
  }

  // A run was selected from the interactive list
  if (selectedRun) {
    return <SelectedRun run={selectedRun} />;
  }

  if (mode.type === "sweep") {
    return <SweepTable runs={runs} sweepId={mode.sweepId} />;
  }

  return <RunTable runs={runs} onSelect={setSelectedRun} />;
}

// ---------------------------------------------------------------------------
// CLI
// ---------------------------------------------------------------------------

function parseCliMode(): Mode {
  const argv = process.argv.slice(2);

  for (let i = 0; i < argv.length; i++) {
    if (argv[i] === "--sweep") {
      const sweepId = argv[i + 1];
      if (!sweepId || sweepId.startsWith("-")) {
        console.error("--sweep requires a sweep ID");
        process.exit(1);
      }
      return { type: "sweep", sweepId };
    }
  }

  return { type: "list" };
}

const mode = parseCliMode();
render(<App mode={mode} />);

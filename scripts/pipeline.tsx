#!/usr/bin/env bun
/**
 * Pipeline CLI — interactive control panel for the chrome-diopside workflow.
 *
 * Default mode shows all pipeline stages and lets you fire each step
 * sequentially. The "Select W&B run" step opens an inline run picker
 * and stores the selected run ID for use in subsequent steps.
 *
 * Usage:
 *   bun run pipeline                # interactive pipeline view
 *   bun run pipeline --sweep <id>   # sweep results
 */
import React, { useState, useEffect } from "react";
import { render, Box, Text, useInput, useApp } from "ink";
import { readFileSync, existsSync } from "node:fs";
import { join } from "node:path";
import type { WandbRun } from "./pipeline/wandb";
import { fetchRecentRuns, fetchSweepRuns } from "./pipeline/wandb";
import { PIPELINE, ALL_STEPS, formatArgHint } from "./pipeline/steps";
import {
  RunTable,
  SweepTable,
  TextInput,
  CommandRunner,
} from "./pipeline/components";

const ROOT = join(import.meta.dirname, "..");
const ONNX_MODEL = "gesposito/chrome-diopside-onnx";
const CACHE_DIR = join(ROOT, "outputs", "hf-cache");
const REV_FILE = join(CACHE_DIR, ".revisions", ONNX_MODEL.replace("/", "--"));

// Marker files touched by push-dataset and deploy scripts
const DATASET_MARKER = join(ROOT, "outputs", ".last-push-dataset");
const DEPLOY_MARKER = join(ROOT, "outputs", ".last-deploy");

// Source files that matter for each
const DATASET_SOURCES = [
  join(ROOT, "dataset", "formatted", "single-step.json"),
  join(ROOT, "dataset", "formatted", "multi-step.json"),
  join(ROOT, "dataset", "formatted", "tools.json"),
];
const DEPLOY_SOURCES = [
  join(ROOT, "main.py"),
  join(ROOT, "cerebrium.toml"),
  join(ROOT, "pyproject.toml"),
];

type ModelStatus =
  | { state: "checking" }
  | { state: "current"; sha: string }
  | { state: "stale"; local: string; remote: string }
  | { state: "not-cached"; remote: string }
  | { state: "error" };

type SyncStatus = "synced" | "dirty" | "unknown";

/**
 * Check if source files are newer than a marker file.
 * The marker is touched by the corresponding push/deploy script.
 */
function checkSyncStatus(
  markerPath: string,
  sourcePaths: string[],
): SyncStatus {
  if (!existsSync(markerPath)) return "unknown";
  const { statSync } = require("node:fs");
  const markerMtime = statSync(markerPath).mtimeMs;
  for (const src of sourcePaths) {
    if (!existsSync(src)) continue;
    if (statSync(src).mtimeMs > markerMtime) return "dirty";
  }
  return "synced";
}

async function checkModelStatus(): Promise<ModelStatus> {
  try {
    const headers: Record<string, string> = {};
    const token = process.env.HF_TOKEN;
    if (token) headers.Authorization = `Bearer ${token}`;

    const res = await fetch(`https://huggingface.co/api/models/${ONNX_MODEL}`, {
      headers,
      signal: AbortSignal.timeout(5000),
    });
    if (!res.ok) return { state: "error" };
    const { sha } = (await res.json()) as { sha: string };

    if (!existsSync(REV_FILE)) {
      return { state: "not-cached", remote: sha.slice(0, 8) };
    }
    const local = readFileSync(REV_FILE, "utf-8").trim().slice(0, 8);
    if (local === sha.slice(0, 8)) {
      return { state: "current", sha: local };
    }
    return { state: "stale", local, remote: sha.slice(0, 8) };
  } catch {
    return { state: "error" };
  }
}

// ---------------------------------------------------------------------------
// Pipeline view
// ---------------------------------------------------------------------------

type PipelineState =
  | { type: "browsing" }
  | { type: "input"; stepIndex: number }
  | { type: "running"; stepIndex: number; command: string }
  | { type: "loading-runs" }
  | { type: "select-run"; runs: WandbRun[] };

function ModelStatusBadge({ status }: { status: ModelStatus }) {
  switch (status.state) {
    case "checking":
      return <Text dimColor>model: checking...</Text>;
    case "current":
      return <Text color="green">model: {status.sha} ✓</Text>;
    case "stale":
      return (
        <Text color="red">
          model: {status.local} → {status.remote} (stale)
        </Text>
      );
    case "not-cached":
      return (
        <Text color="yellow">model: not cached ({status.remote} on Hub)</Text>
      );
    case "error":
      return <Text dimColor>model: offline</Text>;
  }
}

function PipelineView() {
  const [cursor, setCursor] = useState(0);
  const [state, setState] = useState<PipelineState>({ type: "browsing" });
  const [runId, setRunId] = useState<string | null>(null);
  const [modelStatus, setModelStatus] = useState<ModelStatus>({
    state: "checking",
  });
  const [datasetSync, setDatasetSync] = useState<SyncStatus>("unknown");
  const [deploySync, setDeploySync] = useState<SyncStatus>("unknown");
  const { exit } = useApp();

  // Check freshness on mount
  useEffect(() => {
    checkModelStatus().then(setModelStatus);
    setDatasetSync(checkSyncStatus(DATASET_MARKER, DATASET_SOURCES));
    setDeploySync(checkSyncStatus(DEPLOY_MARKER, DEPLOY_SOURCES));
  }, []);

  // Refresh model status after convert or infer steps complete
  const refreshModelStatus = () => checkModelStatus().then(setModelStatus);

  // Fetch W&B runs when entering the run picker
  useEffect(() => {
    if (state.type !== "loading-runs") return;
    let cancelled = false;
    (async () => {
      try {
        const runs = await fetchRecentRuns();
        if (!cancelled) setState({ type: "select-run", runs });
      } catch {
        if (!cancelled) setState({ type: "browsing" });
      }
    })();
    return () => {
      cancelled = true;
    };
  }, [state.type]);

  useInput((input, key) => {
    if (state.type !== "browsing") return;
    if (key.upArrow) setCursor((c) => Math.max(0, c - 1));
    if (key.downArrow) setCursor((c) => Math.min(ALL_STEPS.length - 1, c + 1));
    if (key.return) {
      const step = ALL_STEPS[cursor];

      // Interactive: open the run picker
      if (step.view === "runs") {
        setState({ type: "loading-runs" });
        return;
      }

      if (!step.command) return;

      // Auto-fill run ID from context when available
      if (step.arg) {
        const autoValue = step.arg.from === "runId" ? runId : null;
        if (autoValue) {
          const flag = step.arg.flag
            ? ` ${step.arg.flag} ${autoValue}`
            : ` ${autoValue}`;
          setState({
            type: "running",
            stepIndex: cursor,
            command: step.command + flag,
          });
        } else if (step.arg.required) {
          setState({ type: "input", stepIndex: cursor });
        } else {
          setState({
            type: "running",
            stepIndex: cursor,
            command: step.command,
          });
        }
      } else {
        setState({
          type: "running",
          stepIndex: cursor,
          command: step.command,
        });
      }
    }
    if (input === "q") exit();
  });

  // Loading W&B runs
  if (state.type === "loading-runs") {
    return <Text color="yellow">Loading runs from W&B...</Text>;
  }

  // Run picker
  if (state.type === "select-run") {
    return (
      <Box flexDirection="column">
        <Box marginBottom={1}>
          <Text bold color="yellow">
            Select a finished W&B run
          </Text>
        </Box>
        <RunTable
          runs={state.runs}
          onSelect={(run) => {
            setRunId(run.name);
            setCursor((c) => Math.min(c + 1, ALL_STEPS.length - 1));
            setState({ type: "browsing" });
          }}
          onCancel={() => setState({ type: "browsing" })}
        />
      </Box>
    );
  }

  // Input state: collecting a required argument
  if (state.type === "input") {
    const step = ALL_STEPS[state.stepIndex];
    return (
      <Box flexDirection="column">
        <Box gap={1} marginBottom={1}>
          <Text bold color={step.stageColor}>
            {step.stageName}
          </Text>
          <Text bold>
            {"\u2192"} {step.name}
          </Text>
        </Box>
        <Text dimColor>{step.description}</Text>
        <Box marginTop={1}>
          <TextInput
            label={step.arg!.label}
            onSubmit={(value) => {
              let cmd = step.command!;
              cmd += step.arg?.flag
                ? ` ${step.arg.flag} ${value}`
                : ` ${value}`;
              setState({
                type: "running",
                stepIndex: state.stepIndex,
                command: cmd,
              });
            }}
            onCancel={() => setState({ type: "browsing" })}
          />
        </Box>
        <Box marginTop={1}>
          <Text dimColor>Enter to confirm, Escape to cancel</Text>
        </Box>
      </Box>
    );
  }

  // Running state: command is executing
  if (state.type === "running") {
    const step = ALL_STEPS[state.stepIndex];
    return (
      <CommandRunner
        command={state.command}
        step={step}
        onDone={() => {
          if (step.id === "convert" || step.id === "infer")
            refreshModelStatus();
          if (step.id === "push-dataset" || step.id === "build")
            setDatasetSync(checkSyncStatus(DATASET_MARKER, DATASET_SOURCES));
          if (step.id === "deploy")
            setDeploySync(checkSyncStatus(DEPLOY_MARKER, DEPLOY_SOURCES));
          setCursor((c) => Math.min(c + 1, ALL_STEPS.length - 1));
          setState({ type: "browsing" });
        }}
      />
    );
  }

  // Browsing state: show pipeline
  const active = ALL_STEPS[cursor];

  return (
    <Box flexDirection="column">
      <Box marginBottom={1} flexDirection="column">
        <Box>
          <Text bold>chrome-diopside</Text>
          <Text dimColor> {"\u2014"} pipeline</Text>
        </Box>
        <Box gap={2}>
          <Text>{"  "}</Text>
          {runId ? (
            <Text color="cyan">run: {runId}</Text>
          ) : (
            <Text dimColor>run: none</Text>
          )}
          {datasetSync === "dirty" ? (
            <Text color="red">dataset: rebuilt, not pushed</Text>
          ) : datasetSync === "synced" ? (
            <Text color="green">dataset: pushed ✓</Text>
          ) : (
            <Text dimColor>dataset: unknown</Text>
          )}
          {deploySync === "dirty" ? (
            <Text color="red">deploy: code changed, not deployed</Text>
          ) : deploySync === "synced" ? (
            <Text color="green">deploy: current ✓</Text>
          ) : (
            <Text dimColor>deploy: unknown</Text>
          )}
          <ModelStatusBadge status={modelStatus} />
        </Box>
      </Box>
      {PIPELINE.map((stage, si) => (
        <Box key={stage.name} flexDirection="column" marginTop={si > 0 ? 1 : 0}>
          <Text bold color={stage.color}>
            {"  " + stage.name}
          </Text>
          {stage.steps.map((step) => {
            const i = ALL_STEPS.findIndex((s) => s.id === step.id);
            const isCurrent = i === cursor;
            const pointer = isCurrent ? ">" : " ";
            return (
              <Box key={step.id}>
                <Text color={isCurrent ? "cyan" : undefined} bold={isCurrent}>
                  {"    " + pointer + " " + step.name.padEnd(28)}
                </Text>
                <Text dimColor>
                  {step.command
                    ? step.command +
                      (step.arg?.from === "runId" && runId
                        ? step.arg.flag
                          ? ` ${step.arg.flag} ${runId}`
                          : ` ${runId}`
                        : formatArgHint(step))
                    : runId
                      ? `(selected: ${runId})`
                      : "(select run)"}
                </Text>
              </Box>
            );
          })}
        </Box>
      ))}
      <Box marginTop={1}>
        <Text color={active.stageColor}>{active.description}</Text>
      </Box>
      <Box marginTop={1}>
        <Text dimColor>{"\u2191\u2193"} navigate Enter run q quit</Text>
      </Box>
    </Box>
  );
}

// ---------------------------------------------------------------------------
// Sweep view (--sweep)
// ---------------------------------------------------------------------------

function SweepApp({ sweepId }: { sweepId: string }) {
  const [status, setStatus] = useState<"loading" | "done" | "error">("loading");
  const [runs, setRuns] = useState<WandbRun[]>([]);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    (async () => {
      try {
        const r = await fetchSweepRuns(sweepId);
        setRuns(r);
        setStatus("done");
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
  return <SweepTable runs={runs} sweepId={sweepId} />;
}

// ---------------------------------------------------------------------------
// App
// ---------------------------------------------------------------------------

type Mode = { type: "pipeline" } | { type: "sweep"; sweepId: string };

function App({ mode }: { mode: Mode }) {
  if (mode.type === "sweep") {
    return <SweepApp sweepId={mode.sweepId} />;
  }
  return <PipelineView />;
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

  return { type: "pipeline" };
}

const mode = parseCliMode();
render(<App mode={mode} />);

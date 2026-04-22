/**
 * Shared UI components for the pipeline CLI.
 */
import React, { useState, useEffect } from "react";
import { Box, Text, useInput } from "ink";
import { spawn } from "node:child_process";
import type { WandbRun } from "./wandb";
import { loraPath, parseMetrics, parseConfig, fmt } from "./wandb";
import { ALL_STEPS } from "./steps";

// ---------------------------------------------------------------------------
// W&B components
// ---------------------------------------------------------------------------

export function StateTag({ state }: { state: string }) {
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

export function RunTable({
  runs,
  onSelect,
  onCancel,
}: {
  runs: WandbRun[];
  onSelect: (run: WandbRun) => void;
  onCancel?: () => void;
}) {
  const [cursor, setCursor] = useState(0);

  useInput((input, key) => {
    if (key.upArrow) setCursor((c) => Math.max(0, c - 1));
    if (key.downArrow) setCursor((c) => Math.min(runs.length - 1, c + 1));
    if (key.return) {
      const run = runs[cursor];
      // Accept running too — the `watch` step operates on live runs.
      // Steps that need a finished artifact (push/convert/release) will
      // fail naturally at their own pre-flight when the LoRA isn't up yet.
      if (run?.state === "finished" || run?.state === "running") onSelect(run);
    }
    if (key.escape && onCancel) onCancel();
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
            <Text color={isCurrent ? "cyan" : undefined} bold={isCurrent}>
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
          {onCancel
            ? "Arrow keys to move, Enter to select, Escape to go back"
            : "Arrow keys to move, Enter to select a running or finished run, Ctrl+C to quit"}
        </Text>
      </Box>
    </Box>
  );
}

export function SweepTable({
  runs,
  sweepId,
}: {
  runs: WandbRun[];
  sweepId: string;
}) {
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
// Pipeline components
// ---------------------------------------------------------------------------

export function TextInput({
  label,
  initial,
  onSubmit,
  onCancel,
}: {
  label: string;
  initial?: string;
  onSubmit: (value: string) => void;
  onCancel: () => void;
}) {
  const [value, setValue] = useState(initial ?? "");

  useInput((input, key) => {
    if (key.return) {
      if (value.trim()) onSubmit(value.trim());
      return;
    }
    if (key.escape) {
      onCancel();
      return;
    }
    if (key.backspace || key.delete) {
      setValue((v) => v.slice(0, -1));
      return;
    }
    if (input && !key.ctrl && !key.meta) {
      setValue((v) => v + input);
    }
  });

  return (
    <Box>
      <Text bold>{label}: </Text>
      <Text color="cyan">{value}</Text>
      <Text dimColor>_</Text>
    </Box>
  );
}

export function CommandRunner({
  command,
  step,
  onDone,
}: {
  command: string;
  step: (typeof ALL_STEPS)[number];
  onDone: (exitCode: number) => void;
}) {
  const [lines, setLines] = useState<string[]>([]);
  const [exitCode, setExitCode] = useState<number | null>(null);

  useEffect(() => {
    const proc = spawn("sh", ["-c", command], {
      stdio: ["ignore", "pipe", "pipe"],
      env: { ...process.env },
    });

    const onData = (data: Buffer) => {
      const newLines = data.toString().split("\n");
      setLines((prev) => [...prev, ...newLines].slice(-100));
    };

    proc.stdout?.on("data", onData);
    proc.stderr?.on("data", onData);
    proc.on("close", (code) => setExitCode(code ?? 1));

    return () => {
      if (!proc.killed) proc.kill();
    };
  }, [command]);

  useInput(() => {
    if (exitCode !== null) onDone(exitCode);
  });

  const visible = lines.slice(-20);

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
      <Text dimColor>$ {command}</Text>
      <Box flexDirection="column" marginTop={1}>
        {visible.map((line, i) => (
          <Text key={i}>{line}</Text>
        ))}
      </Box>
      <Box marginTop={1}>
        {exitCode === null ? (
          <Text color="yellow">Running...</Text>
        ) : exitCode === 0 ? (
          <Text color="green">Done. Press any key to continue.</Text>
        ) : (
          <Text color="red">
            Failed (exit {exitCode}). Press any key to continue.
          </Text>
        )}
      </Box>
    </Box>
  );
}

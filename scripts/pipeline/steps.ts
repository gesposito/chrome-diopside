/**
 * Pipeline stage and step definitions.
 *
 * Each stage groups related steps. Steps can run shell commands, prompt for
 * arguments, or open interactive sub-views (e.g. the W&B run picker).
 */

export interface PipelineStep {
  id: string;
  name: string;
  description: string;
  /** Shell command to run. Omit for interactive-only steps (e.g. run picker). */
  command?: string;
  /** Opens an interactive sub-view instead of (or before) running a command. */
  view?: "runs";
  /** Optional argument appended to the command. */
  arg?: {
    label: string;
    /** CLI flag prefix (e.g. "--name"). Omit for positional args. */
    flag?: string;
    /** Auto-fill from app context. "runId" = selected W&B run. */
    from?: "runId";
    required?: boolean;
  };
}

export interface PipelineStage {
  name: string;
  color: string;
  steps: PipelineStep[];
}

export const PIPELINE: PipelineStage[] = [
  {
    name: "Dataset",
    color: "blue",
    steps: [
      {
        id: "generate",
        name: "Generate training data",
        description: "Synthetic dataset via Claude API (~28 tools \u00d7 50 examples)",
        command: "bun run generate",
      },
      {
        id: "build",
        name: "Build commands + tools",
        description: "Extract command list + build tool schemas from CDP spec",
        command: "bun run build",
      },
      {
        id: "push-dataset",
        name: "Push dataset to Hub",
        description: "Upload dataset/formatted/ to HuggingFace Hub",
        command: "bun run push-dataset",
      },
    ],
  },
  {
    name: "Training",
    color: "yellow",
    steps: [
      {
        id: "deploy",
        name: "Deploy to Cerebrium",
        description: "Deploy main.py + deps (only when code changes)",
        command: "bun run deploy",
      },
      {
        id: "train",
        name: "Single training run",
        description: "Fire train_model on Cerebrium GPU",
        command: "bun run train",
        arg: { label: "Run name", flag: "--name", required: true },
      },
      {
        id: "watch",
        name: "Watch training run",
        description:
          "Poll W&B until the selected run reaches a terminal state (finished/crashed/timeout)",
        command: "bun run watch",
        arg: { label: "W&B run ID", flag: "--id", from: "runId", required: true },
      },
      {
        id: "sweep",
        name: "Hyperparameter sweep",
        description: "Bayesian sweep via W\u0026B (5 runs default)",
        command: "bun run sweep",
      },
      {
        id: "select-run",
        name: "Select W\u0026B run",
        description: "Pick a running or finished run \u2192 sets active run ID for next steps",
        view: "runs",
      },
    ],
  },
  {
    name: "Evaluation",
    color: "magenta",
    steps: [
      {
        id: "clear-eval",
        name: "Clear remote eval cache",
        description: "Remove stale Cerebrium predictions, reports, and pending jobs",
        command: "bun run clean:eval",
      },
      {
        id: "eval:remote",
        name: "Trigger remote eval",
        description: "Fire base + fine-tuned inference async on Cerebrium",
        command: "bun run eval:remote",
        arg: { label: "W\u0026B run ID", from: "runId" },
      },
      {
        id: "eval:fetch",
        name: "Fetch remote eval results",
        description: "Fetch predictions from Cerebrium, judge locally, write report",
        command: "bun run eval:fetch",
      },
    ],
  },
  {
    name: "Ship",
    color: "green",
    steps: [
      {
        id: "push",
        name: "Push LoRA to Hub",
        description: "Push trained LoRA from Cerebrium to HuggingFace Hub",
        command: "bun run push",
        arg: { label: "W\u0026B run ID", from: "runId", required: true },
      },
      {
        id: "convert",
        name: "Merge + export",
        description: "Merge LoRA into base model, push safetensors to HF Hub",
        command: "bun run convert",
        arg: { label: "W\u0026B run ID", from: "runId", required: true },
      },
      {
        id: "clear-model-cache",
        name: "Clear model cache",
        description: "Remove cached ONNX model so next inference downloads the fresh version",
        command: "bun run clean:model",
      },
      {
        id: "eval:exec",
        name: "Execution-based eval",
        description:
          "Run predictions against a real browser using the local ONNX model (runtime-aligned: mouse/key press auto-release)",
        command: "bun run eval:exec --expand-inputs",
      },
      {
        id: "eval:analyze",
        name: "Analyze eval failures",
        description: "Confusion pairs + FP breakdown (diffs vs baseline if present)",
        command: "bun run eval:analyze",
      },
      {
        id: "eval:baseline",
        name: "Snapshot eval baseline",
        description:
          "Freeze current exec-report.json \u2192 future eval:analyze runs diff against it",
        command: "bun run eval:baseline",
      },
      {
        id: "infer",
        name: "Local inference",
        description: "Pure Bun inference \u2014 no Python needed",
        command: "bun run infer",
        arg: { label: "Message", required: true },
      },
      {
        id: "release",
        name: "Freeze release",
        description:
          "Snapshot SHAs + metrics into releases/<name>.json (name auto-generated; rename after to tag)",
        command: "bun run release",
        arg: {
          label: "W\u0026B run ID",
          flag: "--run",
          from: "runId",
          required: true,
        },
      },
    ],
  },
];

/** Flat list of all steps with stage metadata for easy indexing. */
export const ALL_STEPS = PIPELINE.flatMap((stage) =>
  stage.steps.map((step) => ({
    ...step,
    stageName: stage.name,
    stageColor: stage.color,
  })),
);

export function formatArgHint(step: PipelineStep): string {
  if (!step.arg) return "";
  if (step.arg.flag) return ` ${step.arg.flag} <${step.arg.label.toLowerCase()}>`;
  return ` <${step.arg.label.toLowerCase()}>`;
}

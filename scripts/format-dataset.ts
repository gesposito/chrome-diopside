#!/usr/bin/env bun

import { readdirSync, readFileSync, writeFileSync, mkdirSync } from "fs";
import { join } from "path";

const ROOT = join(import.meta.dirname, "..");
const DATASET = join(ROOT, "dataset");
const OUTPUT = join(ROOT, "dataset", "formatted");

interface CdpLogEntry {
  direction: "send" | "receive";
  method?: string;
  params?: any;
  id?: number;
  result?: any;
  error?: any;
  sessionId?: string;
  timestamp: number;
  step: string;
}

interface RawLog {
  test: string;
  timestamp: number;
  commands: CdpLogEntry[];
}

interface ToolCall {
  type: "function";
  function: {
    name: string;
    arguments: Record<string, any>;
  };
}

interface Message {
  role: "user" | "assistant";
  content?: string;
  tool_calls?: ToolCall[];
}

type Conversation = Message[];

interface Step {
  intent: string;
  commands: CdpLogEntry[];
}

function containsSourceURL(value: any): boolean {
  if (typeof value === "string") return value.includes("sourceURL=");
  if (value && typeof value === "object") {
    for (const v of Object.values(value)) {
      if (containsSourceURL(v)) return true;
    }
  }
  return false;
}

function extractSteps(raw: RawLog): Step[] {
  const steps: Step[] = [];
  let currentStep = "";
  let currentCommands: CdpLogEntry[] = [];

  for (const entry of raw.commands) {
    if (entry.direction !== "send") continue;
    if (!entry.step || !entry.method) continue;
    if (entry.params?.functionDeclaration) continue;
    if (containsSourceURL(entry.params)) continue;

    if (entry.step !== currentStep) {
      if (currentStep && currentCommands.length > 0) {
        steps.push({ intent: currentStep, commands: currentCommands });
      }
      currentStep = entry.step;
      currentCommands = [entry];
    } else {
      currentCommands.push(entry);
    }
  }
  if (currentStep && currentCommands.length > 0) {
    steps.push({ intent: currentStep, commands: currentCommands });
  }

  return steps;
}

function stepToTurn(step: Step): [Message, Message] {
  return [
    { role: "user", content: step.intent },
    {
      role: "assistant",
      tool_calls: step.commands.map((cmd) => ({
        type: "function" as const,
        function: {
          name: cmd.method!,
          arguments: cmd.params ?? {},
        },
      })),
    },
  ];
}

// --- Main ---

mkdirSync(OUTPUT, { recursive: true });

const singleStep: Conversation[] = []; // 1 user → 1 tool_call
const multiStep: Conversation[] = [];  // 1 user → N tool_calls
const multiTurn: Conversation[] = [];  // N user→assistant exchanges

for (const library of ["puppeteer", "playwright"]) {
  const dir = join(DATASET, library);
  let files: string[];
  try {
    files = readdirSync(dir).filter((f) => f.endsWith(".json"));
  } catch {
    continue;
  }

  console.log(`Processing ${library}: ${files.length} files`);

  for (const file of files) {
    const raw: RawLog = JSON.parse(readFileSync(join(dir, file), "utf-8"));
    const steps = extractSteps(raw);
    if (steps.length === 0) continue;

    // Multi-turn: tests with 2+ steps become full conversations
    if (steps.length > 1) {
      const conversation: Conversation = [];
      for (const step of steps) {
        conversation.push(...stepToTurn(step));
      }
      multiTurn.push(conversation);
    }

    // Classify each individual step as single-step or multi-step
    for (const step of steps) {
      const [user, assistant] = stepToTurn(step);
      const pair: Conversation = [user, assistant];
      if (step.commands.length === 1) {
        singleStep.push(pair);
      } else {
        multiStep.push(pair);
      }
    }
  }
}

writeFileSync(
  join(OUTPUT, "single-step.json"),
  JSON.stringify(singleStep, null, 2),
);
writeFileSync(
  join(OUTPUT, "multi-step.json"),
  JSON.stringify(multiStep, null, 2),
);
writeFileSync(
  join(OUTPUT, "multi-turn.json"),
  JSON.stringify(multiTurn, null, 2),
);

console.log(`\nDone:`);
console.log(`  single-step.json: ${singleStep.length} (1 user → 1 tool_call)`);
console.log(`  multi-step.json:  ${multiStep.length} (1 user → N tool_calls)`);
console.log(`  multi-turn.json:  ${multiTurn.length} (N user→assistant exchanges)`);
console.log(`  Written to dataset/formatted/`);

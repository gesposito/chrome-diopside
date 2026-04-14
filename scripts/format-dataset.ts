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

// Drop entries whose serialized params exceed this size (8KB).
// These are mostly internal Runtime.evaluate calls with embedded JS bodies
// from Puppeteer/Playwright polling helpers — too large for the model.
const MAX_PARAMS_BYTES = 8000;

// Drop CDP commands that are pure plumbing — they don't map to user intent.
// Runtime.* asks the model to write JS, not emit CDP args. *.enable / *.disable
// are domain init. The named set covers internal state queries and session mgmt.
const PLUMBING_METHODS = new Set([
  "Browser.getVersion",
  "DOM.describeNode",
  "DOM.getBoxModel",
  "DOM.getContentQuads",
  "DOM.getFrameOwner",
  "DOM.resolveNode",
  "Emulation.setFocusEmulationEnabled",
  "Emulation.setScriptExecutionDisabled",
  "Network.getResponseBody",
  "Network.setCacheDisabled",
  "Page.createIsolatedWorld",
  "Page.getFrameTree",
  "Page.getNavigationHistory",
  "Page.setBypassCSP",
  "Page.setInterceptFileChooserDialog",
  "Page.setLifecycleEventsEnabled",
  "Target.detachFromTarget",
  "Target.disposeBrowserContext",
  "Target.setAutoAttach",
  "Target.setDiscoverTargets",
]);

function isPlumbing(method: string): boolean {
  if (method.startsWith("Runtime.")) return true;
  if (method.startsWith("IO.")) return true;
  if (method.startsWith("Fetch.")) return true;
  if (method.startsWith("Performance.")) return true;
  if (method.endsWith(".enable")) return true;
  if (method.endsWith(".disable")) return true;
  return PLUMBING_METHODS.has(method);
}

// Step labels from stepVariants whose primary CDP command is filtered as
// plumbing (Runtime.evaluate, Target.closeTarget, etc). The surviving CDP
// commands are unrelated side effects — the label "run a script on the page"
// would get attached to an Input.dispatchMouseEvent, teaching the model wrong
// associations. Drop these steps entirely.
//
// Derived from the stepVariants in vendor/puppeteer/test/build/mocha-utils.js.
const POISONED_STEP_PATTERNS = [
  // evaluate / evaluateHandle → Runtime.evaluate (filtered)
  /\b(run|execute|evaluate)\b.*(script|javascript|code|function)/i,
  // setContent → Page.setLifecycleEventsEnabled (filtered)
  /\b(set|replace|load|update)\b.*(page\s+(content|html|markup))/i,
  // title / content / url → reads via Runtime.evaluate (filtered)
  /\b(get|read|check|grab)\b.*(page\s+(title|content|html|source|url))/i,
  /\bsee what (url|page)/i,
  // waitFor* → Runtime.evaluate polling (filtered)
  /\b(wait|hold on)\b.*(appear|visible|shows? up|element.*load|condition|met|changes|navigation|navigate|finish|page.*(loads?|navigate))/i,
  // screenshot → Page.captureScreenshot (often filtered or parameterless)
  /\b(take|capture|grab|snap)\b.*(screenshot|picture)/i,
  /\bscreenshot\b/i,
  // close → Target.closeTarget (filtered)
  /\b(close|shut down)\b.*(page|tab)/i,
  // bringToFront → internal page focus
  /\b(bring.*front|switch.*tab|focus this page)/i,
];

function isPoisonedStep(intent: string): boolean {
  return POISONED_STEP_PATTERNS.some((re) => re.test(intent));
}

function extractSteps(raw: RawLog): Step[] {
  const steps: Step[] = [];
  let currentStep = "";
  let currentCommands: CdpLogEntry[] = [];

  for (const entry of raw.commands) {
    if (entry.direction !== "send") continue;
    if (!entry.step || !entry.method) continue;
    if (isPlumbing(entry.method)) continue;
    if (entry.params?.functionDeclaration) continue;
    if (containsSourceURL(entry.params)) continue;
    if (JSON.stringify(entry.params ?? {}).length > MAX_PARAMS_BYTES) continue;

    if (entry.step !== currentStep) {
      if (currentStep && currentCommands.length > 0 && !isPoisonedStep(currentStep)) {
        steps.push({ intent: currentStep, commands: currentCommands });
      }
      currentStep = entry.step;
      currentCommands = [entry];
    } else {
      currentCommands.push(entry);
    }
  }
  if (currentStep && currentCommands.length > 0 && !isPoisonedStep(currentStep)) {
    steps.push({ intent: currentStep, commands: currentCommands });
  }

  return steps;
}

// Runtime identifiers are Chrome-assigned per-session values (hex strings,
// incrementing IDs). The model can't predict them — strip so it focuses on
// user-derived values and configuration constants.
const RUNTIME_PARAMS = new Set([
  "frameId",
  "sessionId",
  "executionContextId",
  "nodeId",
  "backendNodeId",
  "objectId",
  "browserContextId",
  "targetId",
  "contextId",
]);

function stripRuntimeParams(params: any): any {
  if (params == null || typeof params !== "object") return params;
  if (Array.isArray(params)) return params.map(stripRuntimeParams).filter((v: any) => v != null);
  const cleaned: Record<string, any> = {};
  for (const [key, value] of Object.entries(params)) {
    if (RUNTIME_PARAMS.has(key)) continue;
    if (value === null || value === undefined) continue;
    if (typeof value === "object") {
      const sub = stripRuntimeParams(value);
      // Drop objects that became empty after cleaning
      if (typeof sub === "object" && !Array.isArray(sub) && Object.keys(sub).length === 0) continue;
      cleaned[key] = sub;
    } else {
      cleaned[key] = value;
    }
  }
  return cleaned;
}

function stepToTurn(step: Step): [Message, Message] | null {
  const toolCalls = step.commands
    .map((cmd) => {
      const args = stripRuntimeParams(cmd.params ?? {});
      // Drop tool calls that have no user-facing params left
      if (Object.keys(args).length === 0) return null;
      return {
        type: "function" as const,
        function: {
          name: cmd.method!,
          arguments: args,
        },
      };
    })
    .filter(Boolean);

  if (toolCalls.length === 0) return null;

  return [
    { role: "user", content: step.intent },
    { role: "assistant", tool_calls: toolCalls as ToolCall[] },
  ];
}

// ---------------------------------------------------------------------------
// Deduplication — keep at most MAX_PER_TEMPLATE examples per (tool, phrasing)
// combination. The vendor test patches generate diverse phrasings via
// stepVariants (e.g. 9 variants of "navigate to {url}"), but each variant
// appears ~70 times with different URLs. The model learns the phrasing from
// one example — the rest are redundant and crowd out rarer tools.
// ---------------------------------------------------------------------------

const MAX_PER_TEMPLATE = 3;

function normalizeUserMessage(msg: string): string {
  let s = msg.toLowerCase().trim();
  s = s.replace(/https?:\/\/\S+/g, "{url}");
  s = s.replace(/"[^"]*"/g, "{sel}");
  s = s.replace(/'[^']*'/g, "{sel}");
  s = s.replace(/\b\d+(\.\d+)?\b/g, "{n}");
  return s;
}

function deduplicateByTemplate(examples: Conversation[]): Conversation[] {
  const byKey = new Map<string, Conversation[]>();

  for (const ex of examples) {
    const userMsg = ex.find((m) => m.role === "user")?.content ?? "";
    const tool = ex.find((m) => m.role === "assistant")?.tool_calls?.[0]?.function.name ?? "";
    const key = `${tool}::${normalizeUserMessage(userMsg)}`;

    if (!byKey.has(key)) byKey.set(key, []);
    byKey.get(key)!.push(ex);
  }

  const result: Conversation[] = [];
  for (const [key, group] of byKey) {
    if (group.length > MAX_PER_TEMPLATE) {
      console.log(`  dedup: ${key} — ${group.length} → ${MAX_PER_TEMPLATE}`);
    }
    result.push(...group.slice(0, MAX_PER_TEMPLATE));
  }
  return result;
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

  let totalSteps = 0;
  let droppedPoisoned = 0;
  console.log(`Processing ${library}: ${files.length} files`);

  for (const file of files) {
    const raw: RawLog = JSON.parse(readFileSync(join(dir, file), "utf-8"));

    // Count poisoned steps for logging
    const allStepLabels = new Set<string>();
    for (const entry of raw.commands) {
      if (entry.step) allStepLabels.add(entry.step);
    }
    for (const label of allStepLabels) {
      totalSteps++;
      if (isPoisonedStep(label)) droppedPoisoned++;
    }

    const steps = extractSteps(raw);
    if (steps.length === 0) continue;

    // Multi-turn: tests with 2+ steps become full conversations
    if (steps.length > 1) {
      const conversation: Conversation = [];
      for (const step of steps) {
        const turn = stepToTurn(step);
        if (turn) conversation.push(...turn);
      }
      if (conversation.length > 0) multiTurn.push(conversation);
    }

    // Classify each individual step as single-step or multi-step
    for (const step of steps) {
      const turn = stepToTurn(step);
      if (!turn) continue;
      const [user, assistant] = turn;
      const pair: Conversation = [user, assistant];
      const callCount = (assistant.tool_calls ?? []).length;
      if (callCount === 1) {
        singleStep.push(pair);
      } else {
        multiStep.push(pair);
      }
    }
  }
  console.log(`  ${library}: ${totalSteps} total steps, ${droppedPoisoned} poisoned labels dropped`);
}

// Deduplicate before writing
console.log(`\nBefore dedup: single=${singleStep.length}, multi=${multiStep.length}`);
const dedupedSingle = deduplicateByTemplate(singleStep);
const dedupedMulti = deduplicateByTemplate(multiStep);
console.log(`After dedup:  single=${dedupedSingle.length}, multi=${dedupedMulti.length}`);

writeFileSync(
  join(OUTPUT, "single-step.json"),
  JSON.stringify(dedupedSingle, null, 2),
);
writeFileSync(
  join(OUTPUT, "multi-step.json"),
  JSON.stringify(dedupedMulti, null, 2),
);
writeFileSync(
  join(OUTPUT, "multi-turn.json"),
  JSON.stringify(multiTurn, null, 2),
);

console.log(`\nDone:`);
console.log(`  single-step.json: ${dedupedSingle.length} (1 user → 1 tool_call)`);
console.log(`  multi-step.json:  ${dedupedMulti.length} (1 user → N tool_calls)`);
console.log(`  multi-turn.json:  ${multiTurn.length} (N user→assistant exchanges)`);
console.log(`  Written to dataset/formatted/`);

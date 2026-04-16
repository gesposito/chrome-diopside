#!/usr/bin/env bun
/**
 * Generate a synthetic training dataset for CDP tool calling.
 *
 * Uses Claude to generate diverse (user_intent, tool_call) pairs for each
 * user-facing CDP tool. Produces clean, balanced data with guaranteed correct
 * label-to-command mappings — no mislabeling, no runtime IDs, no class imbalance.
 *
 * Usage:
 *   bun run generate                          # generate full dataset
 *   bun run generate --per-tool 100           # 100 examples per tool (default: 50)
 *   bun run generate --tools Page.navigate    # single tool only
 *   bun run generate --model claude-opus-4-7  # override default model
 *   bun run generate --temperature 0.5        # override sampling temp (default: 0.7)
 *   bun run generate --concurrency 8          # parallel API calls (default: 5)
 *   bun run generate --dry-run                # show prompts, don't call API
 *
 * Env: ANTHROPIC_MODEL overrides default model.
 *
 * Outputs (dataset/formatted/):
 *   single-step.json          generated examples
 *   generation-manifest.json  audit trail: model, temperature, per-tool response_ids
 */

import Anthropic from "@anthropic-ai/sdk";
import { join } from "node:path";

const ROOT = join(import.meta.dirname, "..");
const TOOLS_PATH = join(ROOT, "dataset", "formatted", "tools.json");
const OUTPUT = join(ROOT, "dataset", "formatted");

// ── Generation config ──────────────────────────────────────────────────────
// Generation is non-deterministic even at temp=0 (Anthropic API doesn't
// guarantee bitwise reproducibility). We pin temperature so the knob is
// explicit, and persist the per-tool response_id in generation-manifest.json
// so each batch is traceable to its source API call.
const DEFAULT_MODEL = process.env.ANTHROPIC_MODEL ?? "claude-sonnet-4-6";
const DEFAULT_TEMPERATURE = 0.7;
const DEFAULT_CONCURRENCY = 5;

// ── User-facing tools ─────────────────────────────────────────────────────
// Only tools that a user would directly request through natural language.
// Excludes plumbing (Target.*, Runtime.*, *.enable) and dev-only tools.

const USER_FACING_TOOLS: Record<string, ToolConfig> = {
  "Page.navigate": {
    description: "Navigate to a URL",
    examples: [
      "go to https://github.com",
      "open the React docs",
      "take me to my email inbox",
    ],
    paramHints:
      "url is required. referrerPolicy is optional (usually omitted).",
  },
  "Page.reload": {
    description: "Reload / refresh the current page",
    examples: ["reload the page", "refresh", "reload without cache"],
    paramHints: "ignoreCache=true to bypass cache, false for normal reload.",
  },
  "Page.navigateToHistoryEntry": {
    description: "Go back or forward in browser history",
    examples: ["go back to the previous page", "go forward", "navigate back"],
    paramHints: "entryId is a number. Use small positive integers (1-50).",
  },
  "Page.printToPDF": {
    description: "Save / export / print page as PDF",
    examples: [
      "save this page as a PDF",
      "export to PDF in landscape",
      "print the page",
    ],
    paramHints:
      "landscape (bool), printBackground (bool), scale (number 0.1-2), " +
      "paperWidth/paperHeight in inches (8.5/11 for letter). " +
      "marginTop/Bottom/Left/Right in inches. preferCSSPageSize (bool). " +
      "Only include params the user explicitly mentioned.",
  },
  "Page.handleJavaScriptDialog": {
    description: "Accept or dismiss a browser dialog (alert, confirm, prompt)",
    examples: [
      "accept the popup",
      "dismiss the alert dialog",
      "click OK on the confirm",
      "in the prompt, type 'yes' and confirm",
      "the page is asking 'Are you sure?' — say no",
      "respond to the dialog with 'admin' and accept",
      "cancel the prompt that appeared",
    ],
    paramHints:
      "accept=true to accept, false to dismiss. " +
      "promptText only if the user provides text for a prompt() dialog.",
    constraint:
      "Every message MUST explicitly reference a JavaScript dialog/alert/confirm/prompt/popup/modal that the page has shown. " +
      "Use phrases like 'in the alert', 'on the dialog', 'the prompt that appeared', 'the confirm popup', 'this modal'. " +
      "Do NOT generate generic typing, clicking, or keypress instructions — those belong to Input.* tools. " +
      "If a message could plausibly mean 'type into a regular form field' rather than 'respond to a prompt dialog', do NOT generate it.",
  },
  "Input.dispatchMouseEvent": {
    description: "Click, hover, or move the mouse at specific coordinates",
    examples: [
      "click at position 350, 200",
      "right-click at 100, 500",
      "move the mouse to 200, 300",
      "double-click at 400, 150",
      "hover over coordinates 250, 80",
    ],
    paramHints:
      "type: 'mousePressed', 'mouseReleased', or 'mouseMoved'. " +
      "x, y: pixel coordinates (integers, realistic range 0-1920, 0-1080). " +
      "button: 'left', 'right', 'middle', or 'none' (for mouseMoved). " +
      "clickCount: 1 for single click, 2 for double click. " +
      "Vary the coordinates across examples. " +
      "For a click, type should be 'mousePressed'.",
  },
  "Input.dispatchKeyEvent": {
    description: "Press a keyboard key (Enter, Tab, Escape, arrow keys, etc.)",
    examples: [
      "press Enter",
      "hit the Escape key",
      "press Tab to move to the next field",
      "press the down arrow",
    ],
    paramHints:
      "type: 'keyDown' or 'keyUp'. " +
      "key: the key name ('Enter', 'Tab', 'Escape', 'ArrowDown', 'Backspace', etc). " +
      "code: the physical key code ('Enter', 'Tab', 'Escape', 'ArrowDown', etc). " +
      "Only include key, code, and type. Don't add windowsVirtualKeyCode or other low-level fields.",
  },
  "Input.insertText": {
    description: "Type / insert text into the focused element",
    examples: [
      "type 'hello world'",
      "enter my email address",
      "fill in the search box with 'weather today'",
    ],
    paramHints: "text: the string to type. Always required.",
  },
  "Input.dispatchTouchEvent": {
    description: "Tap or perform touch gestures on a touchscreen",
    examples: [
      "tap at 200, 300",
      "touch the screen at 150, 400",
      "perform a tap gesture at 500, 250",
    ],
    paramHints:
      "type: 'touchStart', 'touchEnd', or 'touchMove'. " +
      "touchPoints: array of {x, y} objects. " +
      "For a simple tap, use [{x, y}] with type 'touchStart'.",
  },
  "Emulation.setDeviceMetricsOverride": {
    description: "Set viewport size, device emulation, or mobile mode",
    examples: [
      "set the viewport to 1024x768",
      "switch to mobile view",
      "resize to 500 by 500",
      "emulate an iPhone screen",
    ],
    paramHints:
      "width, height: integers (pixels). " +
      "deviceScaleFactor: usually 1 (desktop) or 2-3 (mobile retina). " +
      "mobile: true for mobile emulation, false for desktop. " +
      "screenOrientation: {angle: 0, type: 'portraitPrimary'} for portrait.",
  },
  "Emulation.setUserAgentOverride": {
    description: "Change the browser's user agent string",
    examples: [
      "pretend to be an iPhone",
      "set user agent to Chrome on Android",
      "change the user agent to a bot crawler",
    ],
    paramHints:
      "userAgent: the full user agent string. Use realistic UA strings. " +
      "platform: optional (e.g. 'iPhone', 'Linux', 'Win32').",
  },
  "Emulation.setGeolocationOverride": {
    description: "Set a fake GPS location",
    examples: [
      "set my location to New York",
      "pretend I'm in Tokyo",
      "change geolocation to London",
    ],
    paramHints:
      "latitude, longitude: decimal degrees. Use real coordinates. " +
      "accuracy: meters (e.g. 10). " +
      "Example: NYC = {latitude: 40.7128, longitude: -74.0060, accuracy: 10}.",
  },
  "Network.getCookies": {
    description: "Get / list browser cookies",
    examples: [
      "show me the cookies",
      "list all cookies",
      "get cookies for this page",
    ],
    paramHints: "urls: optional array of URL strings to filter cookies for.",
  },
  "Network.setCookies": {
    description: "Set browser cookies",
    examples: [
      "set a cookie named 'session' with value 'abc123'",
      "add an auth cookie for example.com",
    ],
    paramHints:
      "cookies: array of {name, value, domain, path} objects. " +
      "domain should be a realistic domain like '.example.com'.",
  },
  "Network.deleteCookies": {
    description: "Delete / clear browser cookies",
    examples: [
      "clear all cookies",
      "delete the session cookie",
      "remove cookies for example.com",
    ],
    paramHints: "name: cookie name. url or domain to scope the deletion.",
  },
  "Browser.setWindowBounds": {
    description: "Resize or reposition the browser window",
    examples: [
      "resize the window to 800x600",
      "maximize the browser window",
      "set the window position to 100, 100",
    ],
    paramHints:
      "windowId: use a small integer (1-10). " +
      "bounds: {width, height, left, top, windowState}. " +
      "windowState: 'normal', 'minimized', 'maximized', 'fullscreen'.",
  },
  "DOM.scrollIntoViewIfNeeded": {
    description: "Scroll an element into view",
    examples: [
      "scroll to the submit button",
      "bring the footer into view",
      "scroll down to the comments section",
    ],
    paramHints:
      "rect: optional {x, y, width, height} of the area to scroll to. " +
      "Usually just {} or omitted — the browser scrolls the element itself.",
  },
  "Emulation.setLocaleOverride": {
    description: "Change the browser's language / locale",
    examples: [
      "switch to French",
      "set the language to Japanese",
      "change locale to es-ES",
    ],
    paramHints:
      "locale: BCP 47 language tag (e.g. 'fr-FR', 'ja-JP', 'es-ES', 'de-DE').",
  },
  "Page.addScriptToEvaluateOnNewDocument": {
    description: "Inject a script that runs on every new page load",
    examples: [
      "inject a script that disables animations",
      "add code to override console.log on every page",
      "run a setup script before each page loads",
    ],
    paramHints:
      "source: JavaScript code as a string. worldName: optional isolated world name.",
  },
  "Browser.close": {
    description: "Close the browser completely",
    examples: [
      "close the browser",
      "quit the browser",
      "shut down the browser",
    ],
    paramHints: "No parameters.",
  },
  "Page.close": {
    description: "Close the current tab / page",
    examples: ["close this tab", "close the page", "close this window"],
    paramHints: "No parameters.",
  },
  "Page.bringToFront": {
    description: "Switch to / activate an existing tab",
    examples: [
      "switch to this tab",
      "bring this tab to the front",
      "focus this page",
      "activate the current tab",
      "make this window active",
      "raise this window to the foreground",
    ],
    paramHints: "No parameters.",
    constraint:
      "Every message MUST be about activating, focusing, or raising an EXISTING, already-open tab or window. " +
      "Do NOT generate messages about opening new tabs, creating windows, or navigating to URLs — those belong to Target.createTarget or Page.navigate. " +
      "The user is selecting/switching to a tab that already exists in the browser.",
  },
  "DOM.setFileInputFiles": {
    description: "Upload a file to a file input element",
    examples: [
      "upload photo.jpg",
      "attach the file resume.pdf",
      "select document.xlsx for upload",
    ],
    paramHints:
      "files: array of file path strings (e.g. ['/Users/me/photo.jpg']). " +
      "Use realistic file paths with common extensions (.jpg, .pdf, .png, .csv, .xlsx, .doc).",
  },
  "Emulation.setEmulatedMedia": {
    description: "Switch media type (dark mode, print preview, reduced motion)",
    examples: [
      "switch to dark mode",
      "show print preview",
      "enable reduced motion",
      "switch to light color scheme",
    ],
    paramHints:
      "media: 'screen' or 'print' (or empty string to reset). " +
      "features: array of {name, value} objects. Common features: " +
      "{name: 'prefers-color-scheme', value: 'dark'}, " +
      "{name: 'prefers-reduced-motion', value: 'reduce'}, " +
      "{name: 'prefers-color-scheme', value: 'light'}.",
  },
  "Emulation.clearDeviceMetricsOverride": {
    description: "Reset viewport / device emulation to defaults",
    examples: [
      "reset the viewport",
      "clear device emulation",
      "go back to default screen size",
    ],
    paramHints: "No parameters.",
  },
  "Input.dispatchDragEvent": {
    description: "Drag an element from one position to another",
    examples: [
      "drag from 100, 200 to 400, 300",
      "drag the item to the right",
      "move the card from the left column to the right",
    ],
    paramHints:
      "type: 'dragEnter', 'dragOver', 'drop', or 'dragCancel'. " +
      "x, y: pixel coordinates of the drag target. " +
      "data: {items: [{mimeType: 'text/plain', data: '...'}], dragOperationsMask: 1}. " +
      "Vary coordinates across examples.",
  },
  "Network.emulateNetworkConditions": {
    description: "Simulate network conditions (slow 3G, offline, throttling)",
    examples: [
      "simulate slow 3G",
      "go offline",
      "throttle the network to 1 Mbps",
      "simulate a flaky connection",
    ],
    paramHints:
      "offline: true/false. " +
      "latency: milliseconds (e.g. 100 for 3G, 0 for fast). " +
      "downloadThroughput: bytes per second (-1 for no limit, 750000 for 3G). " +
      "uploadThroughput: bytes per second (-1 for no limit, 250000 for 3G).",
  },
  "Target.createTarget": {
    description: "Open a new tab / page",
    examples: [
      "open a new tab",
      "create a new page",
      "open https://github.com in a new tab",
    ],
    paramHints:
      "url: the URL to open (use 'about:blank' for empty tab). " +
      "background: true to open in background, false to focus. " +
      "newWindow: true for new window, false for new tab.",
  },
};

interface ToolConfig {
  description: string;
  examples: string[];
  paramHints: string;
  /**
   * Hard constraint added to the prompt to narrow what counts as a valid
   * example. Use to fix over-prediction when a tool gets confused with
   * similar ones.
   */
  constraint?: string;
}

interface GeneratedExample {
  user: string;
  arguments: Record<string, unknown>;
}

interface ToolCall {
  type: "function";
  function: {
    name: string;
    arguments: Record<string, unknown>;
  };
}

interface Message {
  role: "user" | "assistant";
  content?: string;
  tool_calls?: ToolCall[];
}

type Conversation = Message[];

// ── CLI ───────────────────────────────────────────────────────────────────

interface CliArgs {
  perTool: number;
  tools: string[];
  dryRun: boolean;
  model: string;
  temperature: number;
  concurrency: number;
}

function parseArgs(): CliArgs {
  const args: CliArgs = {
    perTool: 50,
    tools: Object.keys(USER_FACING_TOOLS),
    dryRun: false,
    model: DEFAULT_MODEL,
    temperature: DEFAULT_TEMPERATURE,
    concurrency: DEFAULT_CONCURRENCY,
  };

  const argv = process.argv.slice(2);
  for (let i = 0; i < argv.length; i++) {
    switch (argv[i]) {
      case "--per-tool":
        args.perTool = Number(argv[++i]);
        break;
      case "--tools":
        args.tools = (argv[++i] ?? "").split(",");
        break;
      case "--dry-run":
        args.dryRun = true;
        break;
      case "--model":
        args.model = argv[++i] ?? args.model;
        break;
      case "--temperature":
        args.temperature = Number(argv[++i]);
        break;
      case "--concurrency":
        args.concurrency = Number(argv[++i]);
        break;
      case "-h":
      case "--help":
        console.log(
          "Usage: bun run generate [--per-tool 50] [--tools Page.navigate,...]\n" +
            "                       [--model claude-sonnet-4-6] [--temperature 0.7]\n" +
            "                       [--concurrency 5] [--dry-run]",
        );
        process.exit(0);
    }
  }
  return args;
}

// ── Generation ────────────────────────────────────────────────────────────

function buildPrompt(
  toolName: string,
  toolSchema: any,
  config: ToolConfig,
  n: number,
): string {
  const params = toolSchema.function.parameters.properties ?? {};
  const paramList = Object.entries(params)
    .map(
      ([k, v]: [string, any]) =>
        `  ${k}: ${v.type}${v.enum ? ` (${v.enum.join("|")})` : ""}`,
    )
    .join("\n");

  const constraintBlock = config.constraint
    ? `\nIMPORTANT CONSTRAINT — read carefully:\n${config.constraint}\n`
    : "";

  return `You are generating training data for a small language model that translates natural language into Chrome DevTools Protocol (CDP) commands for browser automation.

Tool: ${toolName}
Description: ${config.description}
Parameters:
${paramList || "  (none)"}

Parameter guidance: ${config.paramHints}
${constraintBlock}
Generate exactly ${n} diverse user messages that should trigger this tool. Requirements:
- Vary phrasing: casual ("click there"), imperative ("navigate to X"), question ("can you reload?"), shorthand ("refresh")
- Vary specificity: some vague ("change the size"), some precise ("set viewport to 1280x720")
- Vary scenarios: different realistic use cases
- Include edge cases: minimal messages ("refresh"), verbose messages, slightly ambiguous ones
- Each message should be 3-15 words typically
- NO technical jargon about CDP — write as a non-technical user would speak
- Parameters must be realistic and varied (don't repeat the same values)
- Do NOT include runtime IDs (frameId, sessionId, nodeId, objectId, executionContextId) — those come from the browser, not the user
- Only include parameters the user explicitly or implicitly specified
- For optional parameters not mentioned by the user, omit them

Example messages for this tool:
${config.examples.map((e) => `  "${e}"`).join("\n")}

Output a JSON array of exactly ${n} objects. Each object has:
- "user": the natural language message (string)
- "arguments": the CDP command arguments matching the user's intent (object)

Output ONLY the JSON array, no other text.`;
}

async function generateForTool(
  client: Anthropic,
  toolName: string,
  toolSchema: any,
  config: ToolConfig,
  n: number,
  model: string,
  temperature: number,
): Promise<{ examples: GeneratedExample[]; responseId: string }> {
  const prompt = buildPrompt(toolName, toolSchema, config, n);

  const response = await client.messages.create({
    model,
    max_tokens: 8192,
    temperature,
    messages: [{ role: "user", content: prompt }],
  });

  const first = response.content[0];
  const text = first?.type === "text" ? first.text : "";

  // Extract JSON array from response
  const jsonMatch = text.match(/\[[\s\S]*\]/);
  if (!jsonMatch) {
    throw new Error(`No JSON array found in response for ${toolName}`);
  }

  const examples: GeneratedExample[] = JSON.parse(jsonMatch[0]);

  // Validate
  for (const ex of examples) {
    if (typeof ex.user !== "string" || !ex.user.trim()) {
      throw new Error(
        `Invalid user message for ${toolName}: ${JSON.stringify(ex)}`,
      );
    }
    if (typeof ex.arguments !== "object") {
      throw new Error(
        `Invalid arguments for ${toolName}: ${JSON.stringify(ex)}`,
      );
    }
  }

  return { examples, responseId: response.id };
}

// ── Validation ────────────────────────────────────────────────────────────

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

function typeMatches(expectedType: string, value: unknown): boolean {
  if (value === null || value === undefined) return false;
  switch (expectedType) {
    case "string":
      return typeof value === "string";
    case "number":
      return typeof value === "number";
    case "integer":
      return typeof value === "number" && Number.isInteger(value);
    case "boolean":
      return typeof value === "boolean";
    case "array":
      return Array.isArray(value);
    case "object":
      return typeof value === "object" && !Array.isArray(value);
    default:
      return true;
  }
}

function validateExample(
  toolName: string,
  ex: GeneratedExample,
  schema: any,
): string[] {
  const errors: string[] = [];

  if (ex.arguments === null || ex.arguments === undefined) {
    errors.push("Arguments is null/undefined");
    return errors;
  }

  const params = schema.function.parameters.properties ?? {};
  const validParams = new Set(Object.keys(params));
  const requiredParams: string[] = schema.function.parameters.required ?? [];

  for (const key of Object.keys(ex.arguments)) {
    if (RUNTIME_PARAMS.has(key)) {
      errors.push(`Runtime param "${key}" should not be in training data`);
      continue;
    }
    if (!validParams.has(key)) {
      errors.push(`Unknown param "${key}" for ${toolName}`);
      continue;
    }
    const expectedType = params[key]?.type;
    if (expectedType && !typeMatches(expectedType, ex.arguments[key])) {
      errors.push(
        `Type mismatch for "${key}": expected ${expectedType}, got ${typeof ex.arguments[key]}`,
      );
    }
  }

  for (const required of requiredParams) {
    if (!(required in ex.arguments)) {
      errors.push(`Missing required param "${required}" for ${toolName}`);
    }
  }

  return errors;
}

// ── Concurrency ────────────────────────────────────────────────────────────

async function pMap<T, R>(
  items: T[],
  concurrency: number,
  fn: (item: T, index: number) => Promise<R>,
): Promise<R[]> {
  const results: R[] = new Array(items.length);
  let nextIndex = 0;
  async function worker() {
    while (true) {
      const i = nextIndex++;
      if (i >= items.length) return;
      results[i] = await fn(items[i]!, i);
    }
  }
  await Promise.all(
    Array.from({ length: Math.min(concurrency, items.length) }, worker),
  );
  return results;
}

// ── Main ──────────────────────────────────────────────────────────────────

interface ToolResult {
  toolName: string;
  conversations: Conversation[];
  kept: number;
  dropped: number;
  dropReasons: Record<string, number>;
  responseId: string;
  error?: string;
}

async function main() {
  const args = parseArgs();
  const allToolSchemas = JSON.parse(await Bun.file(TOOLS_PATH).text());
  const schemaByName = new Map(
    allToolSchemas.map((t: any) => [t.function.name, t]),
  );

  const toolsToGenerate = args.tools.filter((toolName) => {
    if (!USER_FACING_TOOLS[toolName]) {
      console.error(`No config for ${toolName} — skipping`);
      return false;
    }
    if (!schemaByName.has(toolName)) {
      console.error(`No schema for ${toolName} in tools.json — skipping`);
      return false;
    }
    return true;
  });

  if (args.dryRun) {
    for (const toolName of toolsToGenerate) {
      const config = USER_FACING_TOOLS[toolName]!;
      const schema = schemaByName.get(toolName);
      console.log(`--- ${toolName} ---`);
      console.log(buildPrompt(toolName, schema, config, args.perTool));
      console.log();
    }
    return;
  }

  const client = new Anthropic();
  console.log(
    `Generating ${args.perTool} examples for ${toolsToGenerate.length} tools ` +
      `(model=${args.model}, temp=${args.temperature}, concurrency=${args.concurrency})\n`,
  );

  const startedAt = new Date().toISOString();

  const results = await pMap(
    toolsToGenerate,
    args.concurrency,
    async (toolName): Promise<ToolResult> => {
      const config = USER_FACING_TOOLS[toolName]!;
      const schema = schemaByName.get(toolName);
      try {
        const { examples, responseId } = await generateForTool(
          client,
          toolName,
          schema,
          config,
          args.perTool,
          args.model,
          args.temperature,
        );

        const conversations: Conversation[] = [];
        const toolDropReasons: Record<string, number> = {};
        let dropped = 0;

        for (const ex of examples) {
          const errors = validateExample(toolName, ex, schema);
          if (errors.length > 0) {
            dropped++;
            for (const error of errors) {
              const category = (error.split(/[":]/)[0] ?? error).trim();
              toolDropReasons[category] = (toolDropReasons[category] ?? 0) + 1;
            }
            continue;
          }

          const cleanArgs: Record<string, unknown> = {};
          for (const [k, v] of Object.entries(ex.arguments)) {
            if (v !== null && v !== undefined) cleanArgs[k] = v;
          }

          conversations.push([
            { role: "user", content: ex.user },
            {
              role: "assistant",
              tool_calls: [
                {
                  type: "function",
                  function: { name: toolName, arguments: cleanArgs },
                },
              ],
            },
          ]);
        }

        const kept = conversations.length;
        console.log(`  ${toolName}: ${kept} kept, ${dropped} dropped`);
        return {
          toolName,
          conversations,
          kept,
          dropped,
          dropReasons: toolDropReasons,
          responseId,
        };
      } catch (err: any) {
        console.error(`  ${toolName}: FAILED — ${err.message}`);
        return {
          toolName,
          conversations: [],
          kept: 0,
          dropped: 0,
          dropReasons: {},
          responseId: "",
          error: err.message,
        };
      }
    },
  );

  const singleStep: Conversation[] = [];
  let totalGenerated = 0;
  let totalDropped = 0;
  const dropReasons: Record<string, number> = {};
  const manifestTools: Record<
    string,
    { response_id: string; kept: number; dropped: number; error?: string }
  > = {};

  for (const r of results) {
    singleStep.push(...r.conversations);
    totalGenerated += r.kept;
    totalDropped += r.dropped;
    for (const [k, v] of Object.entries(r.dropReasons)) {
      dropReasons[k] = (dropReasons[k] ?? 0) + v;
    }
    manifestTools[r.toolName] = {
      response_id: r.responseId,
      kept: r.kept,
      dropped: r.dropped,
      ...(r.error ? { error: r.error } : {}),
    };
  }

  // Bun.write creates parent directories as needed.
  await Bun.write(
    join(OUTPUT, "single-step.json"),
    JSON.stringify(singleStep, null, 2),
  );
  await Bun.write(join(OUTPUT, "multi-step.json"), "[]");
  await Bun.write(join(OUTPUT, "multi-turn.json"), "[]");

  const manifest = {
    model: args.model,
    temperature: args.temperature,
    per_tool_requested: args.perTool,
    started_at: startedAt,
    finished_at: new Date().toISOString(),
    tools: manifestTools,
  };
  await Bun.write(
    join(OUTPUT, "generation-manifest.json"),
    JSON.stringify(manifest, null, 2),
  );

  console.log(
    `\nDone: ${totalGenerated} examples generated, ${totalDropped} dropped`,
  );
  if (Object.keys(dropReasons).length > 0) {
    console.log("Drop reasons (errors per category):");
    for (const [reason, count] of Object.entries(dropReasons).sort(
      (a, b) => b[1] - a[1],
    )) {
      console.log(`  ${reason}: ${count}`);
    }
  }
  console.log(`Written to ${OUTPUT}/single-step.json`);
  console.log(`Manifest:  ${OUTPUT}/generation-manifest.json`);
}

main().catch((err) => {
  console.error("Fatal:", err);
  process.exit(1);
});

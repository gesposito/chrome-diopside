/**
 * Shared inference module for CDP tool-call generation.
 *
 * Loads the ONNX model + embedding model, selects relevant tools by semantic
 * similarity, generates CDP commands, and parses FunctionGemma output format.
 *
 * Used by both scripts/infer.ts (CLI) and scripts/eval-exec.ts (execution eval).
 */

import { readFileSync, writeFileSync, existsSync } from "node:fs";
import { join } from "node:path";
import { createHash } from "node:crypto";

export const SYSTEM_MSG =
  "You are a browser automation assistant that translates user requests " +
  "into Chrome DevTools Protocol commands.";

const EMBEDDING_MODEL = "Xenova/all-MiniLM-L6-v2";
const BASE_TOKENIZER = "unsloth/functiongemma-270m-it";

// ── Types ──────────────────────────────────────────────────────────────────

export interface ParsedToolCall {
  name: string;
  arguments: Record<string, unknown>;
}

export interface InferenceHandle {
  tokenizer: any;
  model: any;
  embedder: any;
  toolEmbeddings: number[][] | null;
  toolsHash: string | null;
  cacheDir: string;
}

export interface GenerateResult {
  raw: string;
  toolCalls: ParsedToolCall[];
  latencyMs: number;
}

// ── Tool embedding cache ───────────────────────────────────────────────────

function getToolEmbeddingsCachePath(cacheDir: string): string {
  return join(cacheDir, "..", "tool-embeddings.json");
}

// ── Core functions ─────────────────────────────────────────────────────────

/**
 * Build a progress callback that logs download progress to stderr.
 * Only emits output during actual downloads (no-op when cached).
 */
export function makeProgressLogger(): (info: any) => void {
  let lastStep = -1;
  let lastName = "";
  return (info: any) => {
    if (info.status === "initiate" && info.name !== lastName) {
      lastName = info.name;
      lastStep = -1;
    }
    if (info.status === "progress") {
      const pct = Math.round(info.progress);
      const step = Math.floor(pct / 5) * 5;
      if (step > lastStep) {
        lastStep = step;
        const mb = (info.loaded / 1024 / 1024).toFixed(1);
        const totalMb = (info.total / 1024 / 1024).toFixed(1);
        console.error(
          `  ${info.name} ${info.file} ${step}% (${mb}/${totalMb} MB)`,
        );
      }
    }
    if (info.status === "done") {
      lastStep = -1;
    }
  };
}

/**
 * Load the tokenizer, ONNX generation model, and embedding model.
 * Call once, reuse the handle for multiple inferences.
 */
export async function loadModels(
  modelId: string,
  cacheDir: string,
  progress_callback?: (info: any) => void,
): Promise<InferenceHandle> {
  const { AutoTokenizer, AutoModelForCausalLM, pipeline, env } =
    await import("@huggingface/transformers");

  env.cacheDir = cacheDir;

  console.error("Loading embedding model...");
  const embedder = await pipeline("feature-extraction", EMBEDDING_MODEL, {
    dtype: "fp32",
    progress_callback,
  });

  console.error("Loading tokenizer...");
  const tokenizer = await AutoTokenizer.from_pretrained(BASE_TOKENIZER, {
    progress_callback,
  });

  console.error("Loading model...");
  const model = await AutoModelForCausalLM.from_pretrained(modelId, {
    dtype: "fp32",
    subfolder: "",
    progress_callback,
  });

  return {
    tokenizer,
    model,
    embedder,
    toolEmbeddings: null,
    toolsHash: null,
    cacheDir,
  };
}

/**
 * Select the top-K tools most relevant to the user's message using
 * cosine similarity between sentence embeddings.
 *
 * Tool embeddings are cached to disk keyed by a hash of the tools file.
 */
export async function selectTools(
  message: string,
  allTools: any[],
  numTools: number,
  handle: InferenceHandle,
  toolsPath?: string,
): Promise<any[]> {
  if (numTools >= allTools.length) return allTools;

  // Always include these high-frequency tools regardless of embedding score.
  // The embedding model struggles with generic verbs ("open", "pull up") that
  // don't semantically match tool descriptions. These tools cover the most
  // common user actions and should always be available for the model to choose.
  const ALWAYS_INCLUDE = new Set([
    "Page.navigate",
    "Input.dispatchMouseEvent",
    "Input.insertText",
    "DOM.scrollIntoViewIfNeeded",
  ]);

  // Load hints (natural-language phrasings per tool) if available.
  // Hints are kept separate from tools.json so the schema stays clean;
  // they're only used to enrich the embedding text, never shown to the model.
  let toolHints: Record<string, string[]> = {};
  if (toolsPath) {
    const hintsPath = toolsPath.replace(/tools\.json$/, "tool-hints.json");
    if (existsSync(hintsPath)) {
      toolHints = JSON.parse(readFileSync(hintsPath, "utf-8"));
    }
  }

  function toolEmbeddingText(t: any): string {
    const hints = toolHints[t.function.name] ?? [];
    const base = `${t.function.name}: ${t.function.description}`;
    return hints.length ? `${base}\nExamples: ${hints.join("; ")}` : base;
  }

  // Compute or load cached tool embeddings
  let toolEmbs: number[][];
  const embeddingTexts = allTools.map(toolEmbeddingText);
  const toolsHash = createHash("sha256")
    .update(embeddingTexts.join("\n---\n"))
    .digest("hex")
    .slice(0, 16);

  if (handle.toolEmbeddings && handle.toolsHash === toolsHash) {
    toolEmbs = handle.toolEmbeddings;
  } else {
    const cachePath = getToolEmbeddingsCachePath(handle.cacheDir);
    let cache: { hash: string; embeddings: number[][] } | null = null;
    if (existsSync(cachePath)) {
      cache = JSON.parse(readFileSync(cachePath, "utf-8"));
    }

    if (cache && cache.hash === toolsHash) {
      console.error("Using cached tool embeddings");
      toolEmbs = cache.embeddings;
    } else {
      console.error("Computing tool embeddings...");
      toolEmbs = (
        await handle.embedder(embeddingTexts, {
          pooling: "mean",
          normalize: true,
        })
      ).tolist();
      writeFileSync(
        cachePath,
        JSON.stringify({ hash: toolsHash, embeddings: toolEmbs }),
      );
    }

    handle.toolEmbeddings = toolEmbs;
    handle.toolsHash = toolsHash;
  }

  // Strip URLs, selectors, and data: URIs from the message before embedding.
  // The embedding model matches on surface tokens — "go to localhost/input/keyboard.html"
  // would match Input.dispatchKeyEvent instead of Page.navigate because "input"
  // and "keyboard" appear in the URL. Stripping leaves just the intent verb.
  const stripped = message
    .replace(/https?:\/\/\S+/g, "") // URLs
    .replace(/data:\S+/g, "") // data: URIs
    .replace(/about:\S+/g, "") // about: pages
    .replace(/chrome:\S+/g, "") // chrome: pages
    .replace(/"[^"]*"/g, "") // quoted selectors
    .replace(/'[^']*'/g, "") // single-quoted selectors
    .replace(/#[\w-]+/g, "") // #id selectors
    .replace(/\.[\w-]+(?=\s|$)/g, "") // .class selectors
    .replace(/\s+/g, " ")
    .trim();

  // Embed the cleaned query and rank tools
  const queryText = stripped || message; // fall back to original if stripping removed everything
  const queryEmb: number[] = (
    await handle.embedder([queryText], { pooling: "mean", normalize: true })
  ).tolist()[0];

  // Pin the always-included tools, then fill remaining slots by embedding score
  const pinned = allTools.filter((t: any) =>
    ALWAYS_INCLUDE.has(t.function.name),
  );
  const pinnedNames = new Set(pinned.map((t: any) => t.function.name));
  const remainingSlots = numTools - pinned.length;

  const ranked = allTools
    .map((tool: any, i: number) => ({
      tool,
      score: cosineSimilarity(queryEmb, toolEmbs[i]),
    }))
    .filter((s) => !pinnedNames.has(s.tool.function.name))
    .sort((a, b) => b.score - a.score)
    .slice(0, Math.max(0, remainingSlots))
    .map((s) => s.tool);

  return [...pinned, ...ranked];
}

/**
 * Run generation: apply chat template, generate tokens, decode output.
 */
export async function generate(
  messages: Array<{ role: string; content: string }>,
  tools: any[],
  handle: InferenceHandle,
  maxNewTokens = 256,
): Promise<GenerateResult> {
  const inputs = handle.tokenizer.apply_chat_template(messages, {
    tools,
    add_generation_prompt: true,
    return_dict: true,
    return_tensors: "pt",
  });

  const start = performance.now();
  const outputTokens = await handle.model.generate({
    ...inputs,
    max_new_tokens: maxNewTokens,
    do_sample: false,
  });
  const latencyMs = performance.now() - start;

  const promptLength = inputs.input_ids.dims[1];
  const generated = outputTokens.slice(null, [promptLength, null]);
  const output = handle.tokenizer.decode(generated[0], {
    skip_special_tokens: false,
  });

  const raw = typeof output === "string" ? output : JSON.stringify(output);
  return { raw, toolCalls: parseToolCalls(raw), latencyMs };
}

// ── FunctionGemma output parsing ───────────────────────────────────────────

const TOOL_CALL_RE =
  /<start_function_call>call:(\w[\w.]+)\{(.*?)(?:\}<end_function_call>|\}?$)/s;

/**
 * Parse tool calls from FunctionGemma's output format:
 *   <start_function_call>call:ToolName{key:value,...}<end_function_call>
 *
 * Values can be primitives, <escape>-wrapped strings, arrays, or nested objects:
 *   key:<escape>string value<escape>
 *   key:[item1,item2]
 *   key:{subkey:subvalue}
 *   key:[{x:1,y:2},{x:3,y:4}]
 */
export function parseToolCalls(raw: string): ParsedToolCall[] {
  const match = TOOL_CALL_RE.exec(raw);
  if (!match) return [];

  return [{ name: match[1], arguments: parseArgsBody(match[2]) }];
}

function parseArgsBody(body: string): Record<string, unknown> {
  let pos = 0;

  function peek(): string {
    return body[pos] ?? "";
  }

  function advance(): string {
    return body[pos++] ?? "";
  }

  function skipWs(): void {
    while (pos < body.length && " \t\n\r".includes(body[pos])) pos++;
  }

  function parseValue(): unknown {
    skipWs();
    if (body.startsWith("<escape>", pos)) return parseEscaped();
    if (peek() === "[") return parseArray();
    if (peek() === "{") return parseObject();
    return parseLiteral();
  }

  function parseEscaped(): string {
    pos += "<escape>".length;
    const end = body.indexOf("<escape>", pos);
    if (end === -1) {
      const val = body.slice(pos);
      pos = body.length;
      return val;
    }
    const val = body.slice(pos, end);
    pos = end + "<escape>".length;
    return val;
  }

  function parseArray(): unknown[] {
    advance(); // consume [
    const items: unknown[] = [];
    skipWs();
    if (peek() === "]") {
      advance();
      return items;
    }
    items.push(parseValue());
    while (peek() === ",") {
      advance();
      items.push(parseValue());
    }
    if (peek() === "]") advance();
    return items;
  }

  function parseObject(): Record<string, unknown> {
    advance(); // consume {
    const obj: Record<string, unknown> = {};
    skipWs();
    if (peek() === "}") {
      advance();
      return obj;
    }
    parsePairInto(obj);
    while (peek() === ",") {
      advance();
      parsePairInto(obj);
    }
    if (peek() === "}") advance();
    return obj;
  }

  function parsePairInto(target: Record<string, unknown>): void {
    skipWs();
    let key = "";
    while (pos < body.length && /\w/.test(peek())) key += advance();
    skipWs();
    if (peek() === ":") advance();
    const value = parseValue();
    if (key && value !== null) target[key] = value;
  }

  function parseLiteral(): unknown {
    let val = "";
    while (
      pos < body.length &&
      !",}]".includes(peek()) &&
      !body.startsWith("<escape>", pos)
    ) {
      val += advance();
    }
    val = val.trim();
    if (val === "true") return true;
    if (val === "false") return false;
    if (val === "None" || val === "null") return null;
    if (/^-?\d+$/.test(val)) return parseInt(val, 10);
    if (/^-?\d+\.\d+$/.test(val)) return parseFloat(val);
    return val.replace(/^['"]|['"]$/g, "");
  }

  // Parse top-level key:value pairs
  const result: Record<string, unknown> = {};
  skipWs();
  if (pos < body.length) {
    parsePairInto(result);
    while (peek() === ",") {
      advance();
      parsePairInto(result);
    }
  }
  return result;
}

// ── Utilities ──────────────────────────────────────────────────────────────

function cosineSimilarity(a: number[], b: number[]): number {
  let dot = 0,
    normA = 0,
    normB = 0;
  for (let i = 0; i < a.length; i++) {
    dot += a[i] * b[i];
    normA += a[i] * a[i];
    normB += b[i] * b[i];
  }
  return dot / (Math.sqrt(normA) * Math.sqrt(normB));
}

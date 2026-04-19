/**
 * Shared inference module for CDP tool-call generation.
 *
 * Loads the ONNX model + embedding model, selects relevant tools by semantic
 * similarity, generates CDP commands, and parses FunctionGemma output format.
 *
 * Used by both scripts/infer.ts (CLI) and scripts/eval-exec.ts (execution eval).
 */

import { join } from "node:path";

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
  /** Null since baked-in tool knowledge removed the embedder requirement. */
  embedder: any | null;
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
        console.error(`  ${info.name} ${info.file} ${step}% (${mb}/${totalMb} MB)`);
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
 *
 * `options.revision` pins the ONNX model to a specific HF commit SHA.
 * `options.baseTokenizerRevision` pins the tokenizer to a specific SHA of
 * the base model repo. Both default to HEAD of `main`.
 */
export async function loadModels(
  modelId: string,
  cacheDir: string,
  progress_callback?: (info: any) => void,
  options: { revision?: string; baseTokenizerRevision?: string } = {},
): Promise<InferenceHandle> {
  const { AutoTokenizer, AutoModelForCausalLM, env } = await import("@huggingface/transformers");

  env.cacheDir = cacheDir;

  console.error("Loading tokenizer...");
  const tokenizer = await AutoTokenizer.from_pretrained(BASE_TOKENIZER, {
    progress_callback,
    revision: options.baseTokenizerRevision,
  });

  console.error("Loading model...");
  const model = await AutoModelForCausalLM.from_pretrained(modelId, {
    dtype: "fp32",
    subfolder: "",
    progress_callback,
    revision: options.revision,
  });

  return {
    tokenizer,
    model,
    embedder: null,
    toolEmbeddings: null,
    toolsHash: null,
    cacheDir,
  };
}

/**
 * Strip parameter schemas — keep only name and description.
 *
 * The model learns parameter formats from training. Mirrors main.py's
 * compress_tools() so training and inference see the same tool shape.
 */
export function compressTools(tools: any[]): any[] {
  return tools.map((t: any) => {
    const fn = t.function;
    const desc = fn.description ?? "";
    const required: string[] = fn.parameters?.required ?? [];
    return {
      type: "function",
      function: {
        name: fn.name,
        description: required.length ? `${desc} Required: ${required.join(", ")}.` : desc,
      },
    };
  });
}

/**
 * Return all tools in compressed form. With baked-in tool knowledge,
 * the model is trained to always see the full catalog, so no pre-filter
 * is needed — kept as a function for API stability with callers.
 *
 * The `message` and `numTools` parameters are unused in this mode.
 */
export async function selectTools(
  _message: string,
  allTools: any[],
  _numTools: number,
  _handle: InferenceHandle,
  _toolsPath?: string,
): Promise<any[]> {
  return compressTools(allTools);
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
  // Per-phase timing is only computed when PROFILE=1 is set in the env
  // (the zero-cost default path just measures model.generate). Single
  // warm turn with PROFILE=1 is enough to see where the latency lives.
  const profile = process.env.PROFILE === "1";
  const t0 = profile ? performance.now() : 0;

  const inputs = handle.tokenizer.apply_chat_template(messages, {
    tools,
    add_generation_prompt: true,
    return_dict: true,
    return_tensors: "pt",
  });

  const t1 = profile ? performance.now() : 0;
  const start = performance.now();
  const outputTokens = await handle.model.generate({
    ...inputs,
    max_new_tokens: maxNewTokens,
    do_sample: false,
  });
  const latencyMs = performance.now() - start;
  const t2 = profile ? performance.now() : 0;

  const promptLength = inputs.input_ids.dims[1];
  const generated = outputTokens.slice(null, [promptLength, null]);
  const output = handle.tokenizer.decode(generated[0], {
    skip_special_tokens: false,
  });
  const t3 = profile ? performance.now() : 0;

  const raw = typeof output === "string" ? output : JSON.stringify(output);
  const toolCalls = parseToolCalls(raw);
  const t4 = profile ? performance.now() : 0;

  if (profile) {
    const promptTokens = inputs.input_ids.dims[1];
    const generatedTokens = generated.dims[1];
    const fmt = (ms: number) => ms.toFixed(0).padStart(6) + "ms";
    console.error(
      `[profile] tokenize=${fmt(t1 - t0)} generate=${fmt(t2 - t1)} decode=${fmt(t3 - t2)} parse=${fmt(t4 - t3)} total=${fmt(t4 - t0)} | prompt=${promptTokens} gen=${generatedTokens} tok/s=${((generatedTokens / (t2 - t1)) * 1000).toFixed(1)}`,
    );
  }

  return { raw, toolCalls, latencyMs };
}

// ── FunctionGemma output parsing ───────────────────────────────────────────

const TOOL_CALL_RE = /<start_function_call>call:(\w[\w.]+)\{(.*?)(?:\}<end_function_call>|\}?$)/s;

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
    while (pos < body.length && !",}]".includes(peek()) && !body.startsWith("<escape>", pos)) {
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

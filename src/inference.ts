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
  /**
   * KV-cache for the stable system+tools prefix. Built lazily on first
   * `generate()` call and invalidated when the tool set changes. Reusing
   * it across turns skips ~1.7s of prefill per call on our ~1050-token
   * prompt. See `~/.claude/plans/inference-perf.md` §"KV-cache reuse".
   */
  prefixCache: PrefixCache | null;
}

export interface PrefixCache {
  prefixIds: BigInt64Array;
  prefixKV: any;
  prefixLen: number;
  toolsHash: string;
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
    prefixCache: null,
  };
}

/**
 * Stable hash of the compressed tools list. Used to invalidate the KV
 * prefix cache when the tool catalog changes (rare — tools are baked in
 * at deploy time, but defence-in-depth). Order-insensitive on the names
 * because tool ordering doesn't affect the rendered chat template when
 * we use the same shuffled-once list per session.
 */
function hashTools(tools: any[]): string {
  const names = tools
    .map((t: any) => t.function?.name ?? String(t))
    .slice()
    .sort()
    .join("|");
  return `${names}:${tools.length}`;
}

/**
 * Build the KV cache for the stable system+tools prefix.
 *
 * Approach: tokenize two "probe" messages that differ only in their user
 * content, find the longest shared token prefix, run the model forward on
 * just that prefix to obtain `past_key_values`, and return both the token
 * ids and the cache. On subsequent `generate()` calls we tokenize the real
 * message, verify its first `prefixLen` tokens match `prefixIds` exactly,
 * and pass `past_key_values` so the model only prefills the delta.
 *
 * The raw forward on the ONNX model returns `present.N.{key,value}` named
 * tensors; we rename them to `past_key_values.N.{key,value}` and wrap in
 * `DynamicCache` — mirroring what transformers.js's `getPastKeyValues`
 * does internally during `generate()`.
 */
async function buildPrefixCache(handle: InferenceHandle, tools: any[]): Promise<PrefixCache> {
  const { Tensor, DynamicCache } = await import("@huggingface/transformers");

  // Mirror the message shape used by production callers (scripts/infer.ts,
  // src/server.ts, scripts/eval-exec.ts): `developer` for the system
  // prompt, then `user` for the actual request. Probe contents must share
  // NO leading characters — otherwise the tokenizer gives both probes a
  // shared token at the start of the user-content, and the cached prefix
  // bleeds into territory that varies at call time, causing a spurious
  // mismatch against real user messages.
  const probeA = [
    { role: "developer", content: SYSTEM_MSG },
    { role: "user", content: "X" },
  ];
  const probeB = [
    { role: "developer", content: SYSTEM_MSG },
    { role: "user", content: "Y" },
  ];
  const encA = handle.tokenizer.apply_chat_template(probeA, {
    tools,
    add_generation_prompt: true,
    return_dict: true,
    return_tensors: "pt",
  });
  const encB = handle.tokenizer.apply_chat_template(probeB, {
    tools,
    add_generation_prompt: true,
    return_dict: true,
    return_tensors: "pt",
  });

  const idsA = encA.input_ids.data as BigInt64Array;
  const idsB = encB.input_ids.data as BigInt64Array;
  let prefixLen = 0;
  while (
    prefixLen < idsA.length &&
    prefixLen < idsB.length &&
    idsA[prefixLen] === idsB[prefixLen]
  ) {
    prefixLen++;
  }
  if (prefixLen < 100) {
    throw new Error(
      `Prefix probe unexpectedly short (${prefixLen} tokens) — system message or tools list may be empty`,
    );
  }

  const prefixIds = idsA.slice(0, prefixLen);
  const prefixIdsTensor = new Tensor("int64", prefixIds, [1, prefixLen]);
  const prefixMask = new Tensor("int64", new BigInt64Array(prefixLen).fill(1n), [1, prefixLen]);

  const prefixOut = (await (handle.model as any)({
    input_ids: prefixIdsTensor,
    attention_mask: prefixMask,
    use_cache: true,
  })) as any;

  const pkvs: Record<string, any> = Object.create(null);
  for (const name in prefixOut) {
    if (name.startsWith("present.")) {
      const newName = name.replace("present", "past_key_values");
      pkvs[newName] = prefixOut[name];
    }
  }
  const prefixKV = new DynamicCache(pkvs);

  return {
    prefixIds,
    prefixKV,
    prefixLen,
    toolsHash: hashTools(tools),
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
 *
 * Uses KV cache reuse across calls — the stable system+tools prefix is
 * prefilled once and reused on every call, skipping ~1.7s on our
 * ~1050-token prompts. If the current prompt's tokens don't match the
 * cached prefix exactly (e.g. tools changed, or some unexpected input
 * variation), falls back to full prefill and logs a warning.
 */
export async function generate(
  messages: Array<{ role: string; content: string }>,
  tools: any[],
  handle: InferenceHandle,
  maxNewTokens = 256,
): Promise<GenerateResult> {
  // Per-phase timing is only computed when PROFILE=1 is set in the env
  // (the zero-cost default path just measures model.generate).
  const profile = process.env.PROFILE === "1";
  const t0 = profile ? performance.now() : 0;

  const currentHash = hashTools(tools);
  if (!handle.prefixCache || handle.prefixCache.toolsHash !== currentHash) {
    const buildStart = performance.now();
    handle.prefixCache = await buildPrefixCache(handle, tools);
    console.error(
      `[kv-cache] built prefix: ${handle.prefixCache.prefixLen} tokens in ${(performance.now() - buildStart).toFixed(0)}ms`,
    );
  }

  const inputs = handle.tokenizer.apply_chat_template(messages, {
    tools,
    add_generation_prompt: true,
    return_dict: true,
    return_tensors: "pt",
  });

  const t1 = profile ? performance.now() : 0;

  const fullIds = inputs.input_ids.data as BigInt64Array;
  const { prefixIds, prefixKV, prefixLen } = handle.prefixCache;

  // Byte-for-byte verification that the real prompt begins with our
  // cached prefix. Tokenizer-boundary merging or unexpected system-
  // message variation could theoretically shift tokens; we reject those
  // cases rather than silently produce wrong output.
  let matchesPrefix = fullIds.length > prefixLen;
  if (matchesPrefix) {
    for (let i = 0; i < prefixLen; i++) {
      if (fullIds[i] !== prefixIds[i]) {
        matchesPrefix = false;
        break;
      }
    }
  }

  const start = performance.now();
  let outputTokens: any;
  let effectivePromptLen: number;

  if (matchesPrefix) {
    const { Tensor } = await import("@huggingface/transformers");
    const deltaLen = fullIds.length - prefixLen;
    const deltaIds = new Tensor("int64", fullIds.slice(prefixLen), [1, deltaLen]);
    outputTokens = await handle.model.generate({
      input_ids: deltaIds,
      past_key_values: prefixKV,
      max_new_tokens: maxNewTokens,
      do_sample: false,
    });
    effectivePromptLen = deltaLen;
  } else {
    console.error(
      "[kv-cache] prompt does not match cached prefix — full-prefill fallback",
    );
    outputTokens = await handle.model.generate({
      ...inputs,
      max_new_tokens: maxNewTokens,
      do_sample: false,
    });
    effectivePromptLen = inputs.input_ids.dims[1];
  }

  const latencyMs = performance.now() - start;
  const t2 = profile ? performance.now() : 0;

  // `outputTokens` length = effectivePromptLen + generated tokens. Slice
  // off the prompt portion regardless of which path we took.
  const generated = outputTokens.slice(null, [effectivePromptLen, null]);
  const output = handle.tokenizer.decode(generated[0], {
    skip_special_tokens: false,
  });
  const t3 = profile ? performance.now() : 0;

  const raw = typeof output === "string" ? output : JSON.stringify(output);
  const toolCalls = parseToolCalls(raw);
  const t4 = profile ? performance.now() : 0;

  if (profile) {
    const promptTokens = fullIds.length;
    const generatedTokens = generated.dims[1];
    const fmt = (ms: number) => ms.toFixed(0).padStart(6) + "ms";
    const cacheState = matchesPrefix ? "reused" : "fallback";
    console.error(
      `[profile] tokenize=${fmt(t1 - t0)} generate=${fmt(t2 - t1)} decode=${fmt(t3 - t2)} parse=${fmt(t4 - t3)} total=${fmt(t4 - t0)} | prompt=${promptTokens} gen=${generatedTokens} tok/s=${((generatedTokens / (t2 - t1)) * 1000).toFixed(1)} | kv=${cacheState}`,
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

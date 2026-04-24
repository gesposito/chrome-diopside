#!/usr/bin/env bun
/**
 * Smoke test for transformers.js v3 KV-cache reuse.
 *
 * Plan: `~/.claude/plans/inference-perf.md` §"KV-cache reuse plan",
 * step 1 ("Smoke-test transformers.js KV reuse"). Verifies that we can:
 *   - Run `model(...)` once on a prefix to obtain `past_key_values`.
 *   - Reuse those KVs on a second `generate(...)` that sees only the
 *     delta tokens, and get a materially faster first-token.
 *
 * Throwaway — if turn 2's first-token latency drops substantially
 * (target: ≤300ms vs ~1700ms on full prefill), we commit to the plan
 * and start plumbing KV cache into `src/inference.ts` properly. If it
 * doesn't, we document why here and bail out of the plan.
 *
 * Usage:
 *   bun scripts/smoke-kv-cache.ts
 */
import { join } from "node:path";
import { readFileSync } from "node:fs";
import { loadModels, SYSTEM_MSG, compressTools } from "../src/inference.ts";

const ROOT = join(import.meta.dirname, "..");
const MODEL_ID = "gesposito/chrome-diopside-onnx";
const TOOLS_PATH = join(ROOT, "dataset", "formatted", "tools.json");
const CACHE_DIR = join(ROOT, "outputs", "hf-cache");

async function main() {
  const tools = compressTools(JSON.parse(readFileSync(TOOLS_PATH, "utf-8")));
  console.log(`Tools: ${tools.length} compressed tools loaded`);

  const handle = await loadModels(MODEL_ID, CACHE_DIR);
  const { tokenizer, model } = handle;

  // ─────────────────────────────────────────────────────────────────────
  // 1. Build two "full" prompts (system+tools prefix + different user
  //    messages). We discover the shared prefix length by diffing the
  //    two tokenizations below, rather than tokenizing a system-only
  //    prompt separately — the two approaches can disagree on a
  //    trailing whitespace/BOS token.
  // ─────────────────────────────────────────────────────────────────────
  const fullA = [{ role: "user", content: `${SYSTEM_MSG}\n\nclick the submit button` }];
  const fullB = [{ role: "user", content: `${SYSTEM_MSG}\n\nnavigate to github.com` }];

  const encFullA = tokenizer.apply_chat_template(fullA, {
    tools,
    add_generation_prompt: true,
    return_dict: true,
    return_tensors: "pt",
  }) as any;
  const encFullB = tokenizer.apply_chat_template(fullB, {
    tools,
    add_generation_prompt: true,
    return_dict: true,
    return_tensors: "pt",
  }) as any;

  const fullALen = encFullA.input_ids.dims[1];
  const fullBLen = encFullB.input_ids.dims[1];
  console.log(`fullA prompt length: ${fullALen} tokens`);
  console.log(`fullB prompt length: ${fullBLen} tokens`);

  // Find the shared prefix length by walking the two tokenizations
  // until they diverge. This is a robust way to discover the stable
  // system+tools portion without having to re-tokenize separately.
  const idsA = encFullA.input_ids.data as BigInt64Array;
  const idsB = encFullB.input_ids.data as BigInt64Array;
  let prefixLen = 0;
  while (
    prefixLen < idsA.length &&
    prefixLen < idsB.length &&
    idsA[prefixLen] === idsB[prefixLen]
  ) {
    prefixLen++;
  }
  console.log(`Shared prefix length: ${prefixLen} tokens`);
  console.log(`Delta A: ${fullALen - prefixLen} tokens, Delta B: ${fullBLen - prefixLen} tokens`);

  // ─────────────────────────────────────────────────────────────────────
  // 2. Warm-up pass: one generate to make sure the ONNX session is hot
  //    (otherwise turn 1's timing is polluted by lazy compile/alloc).
  // ─────────────────────────────────────────────────────────────────────
  console.log("\n--- Warm-up ---");
  const warmStart = performance.now();
  await model.generate({
    ...encFullA,
    max_new_tokens: 3,
    do_sample: false,
  });
  console.log(`Warm-up took ${(performance.now() - warmStart).toFixed(0)}ms`);

  // ─────────────────────────────────────────────────────────────────────
  // 3. Baseline: run the full prompt end-to-end for fullB, measure
  //    first-token latency proxy (generate with max_new_tokens=1).
  // ─────────────────────────────────────────────────────────────────────
  console.log("\n--- Turn 1: full prefill baseline (fullB) ---");
  const t1start = performance.now();
  // Side-effect call: we only need the latency, not the generated tokens.
  await model.generate({
    ...encFullB,
    max_new_tokens: 1,
    do_sample: false,
  });
  const t1ms = performance.now() - t1start;
  console.log(`Full prefill + 1 token: ${t1ms.toFixed(0)}ms`);

  // ─────────────────────────────────────────────────────────────────────
  // 4. Build the prefix KV via a single forward pass on the prefix only.
  //    We reuse idsA's first `prefixLen` tokens.
  // ─────────────────────────────────────────────────────────────────────
  console.log("\n--- Building prefix KV ---");
  const { Tensor } = await import("@huggingface/transformers");

  const prefixIds = new Tensor("int64", idsA.slice(0, prefixLen), [1, prefixLen]);
  const prefixMask = new Tensor("int64", new BigInt64Array(prefixLen).fill(1n), [1, prefixLen]);
  const prefixStart = performance.now();
  const prefixOut = (await (model as any)({
    input_ids: prefixIds,
    attention_mask: prefixMask,
    use_cache: true,
  })) as any;
  const prefixMs = performance.now() - prefixStart;
  console.log(`Prefix forward (${prefixLen} tokens): ${prefixMs.toFixed(0)}ms`);
  console.log(`Output keys: ${Object.keys(prefixOut).join(", ")}`);

  // The raw model forward returns ONNX-native `present.N.{key,value}`
  // named tensors. transformers.js's generate pipeline transforms them
  // into a DynamicCache keyed on `past_key_values.N.{key,value}` (see
  // `modeling_utils.js:getPastKeyValues`). We do the same here so the
  // DynamicCache we pass back into generate uses the expected naming.
  const { DynamicCache } = await import("@huggingface/transformers");
  const pkvs: Record<string, any> = Object.create(null);
  for (const name in prefixOut) {
    if (name.startsWith("present.")) {
      const newName = name.replace("present", "past_key_values");
      pkvs[newName] = prefixOut[name];
    }
  }
  const prefixKV = new DynamicCache(pkvs);
  console.log(`prefixKV type: ${prefixKV.constructor?.name}`);
  if (typeof prefixKV.get_seq_length === "function") {
    console.log(`prefixKV seq_length: ${prefixKV.get_seq_length()}`);
  }
  console.log(`prefixKV layer count: ${Object.keys(pkvs).length / 2}`);

  // ─────────────────────────────────────────────────────────────────────
  // 5. KV-reuse pass: tokenize fullB's delta, pass past_key_values to
  //    generate. Measure first-token latency. Should be much faster.
  // ─────────────────────────────────────────────────────────────────────
  console.log("\n--- Turn 2: KV reuse for fullB ---");
  const deltaB = new Tensor("int64", idsB.slice(prefixLen), [1, fullBLen - prefixLen]);
  // attention_mask must cover the FULL context (prefix + delta).
  const fullMaskB = new Tensor("int64", new BigInt64Array(fullBLen).fill(1n), [1, fullBLen]);
  const t2start = performance.now();
  try {
    // Side-effect call: only latency matters.
    await model.generate({
      input_ids: deltaB,
      attention_mask: fullMaskB,
      past_key_values: prefixKV,
      max_new_tokens: 1,
      do_sample: false,
    } as any);
    const t2ms = performance.now() - t2start;
    console.log(
      `KV reuse prefill (${fullBLen - prefixLen} delta tokens) + 1 token: ${t2ms.toFixed(0)}ms`,
    );

    console.log("\n--- Summary ---");
    console.log(`Full prefill:    ${t1ms.toFixed(0)}ms  (over ${fullBLen} tokens)`);
    console.log(
      `KV reuse:        ${t2ms.toFixed(0)}ms  (prefix KV + ${fullBLen - prefixLen} delta)`,
    );
    console.log(`Speedup:         ${(t1ms / t2ms).toFixed(2)}×`);
    if (t2ms >= t1ms * 0.5) {
      console.log(
        "\nRESULT: KV reuse did NOT yield a material speedup. Document the reason and revisit.",
      );
      process.exit(1);
    }

    // ─────────────────────────────────────────────────────────────────────
    // 6. Reuse prefixKV again with a *different* user message. Confirms
    //    the cache is not consumed / mutated by the first generate call
    //    (on CPU ONNX; GPU dispose path is separate).
    // ─────────────────────────────────────────────────────────────────────
    console.log("\n--- Turn 3: KV reuse for fullA (second reuse of same prefixKV) ---");
    const deltaA = new Tensor("int64", idsA.slice(prefixLen), [1, fullALen - prefixLen]);
    const fullMaskA = new Tensor("int64", new BigInt64Array(fullALen).fill(1n), [1, fullALen]);
    const t3start = performance.now();
    await model.generate({
      input_ids: deltaA,
      attention_mask: fullMaskA,
      past_key_values: prefixKV,
      max_new_tokens: 1,
      do_sample: false,
    } as any);
    const t3ms = performance.now() - t3start;
    console.log(
      `KV reuse #2 (${fullALen - prefixLen} delta tokens) + 1 token: ${t3ms.toFixed(0)}ms`,
    );

    if (t3ms < t1ms * 0.5) {
      console.log(
        "\nRESULT: prefixKV survives across multiple generate() calls. Plan is viable end-to-end.",
      );
      process.exit(0);
    } else {
      console.log(
        "\nRESULT: prefixKV appears consumed/mutated by first generate. Would need per-call clone.",
      );
      process.exit(1);
    }
  } catch (err) {
    console.error(`KV reuse generate failed: ${err}`);
    console.error(
      "If this is a shape / position_ids / attention_mask error, the plan's 'Risks' section applies.",
    );
    process.exit(2);
  }
}

main().catch((err) => {
  console.error("Fatal:", err);
  process.exit(1);
});

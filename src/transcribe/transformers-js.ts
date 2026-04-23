/**
 * `@huggingface/transformers` + `onnxruntime-node` transcription provider.
 *
 * Reuses the same library `src/inference.ts` already depends on for the
 * 270M Gemma model — zero new runtime deps. Runs Xenova's legacy-tested
 * Whisper-base.en export at fp16 with graph optimizations disabled.
 *
 * See `~/.claude/plans/audio-input.md` §"Primary plan" for the design
 * rationale and `src/whisper.ts` for the façade that picks an active
 * provider from the registered set.
 */

import type { TranscribeOptions, TranscriptionProvider } from "./provider.ts";

// `Xenova/whisper-base` (multilingual) — same Xenova export family that
// avoids the QDQ / MatMulNBits fusion issues on `onnx-community`'s
// variants. The multilingual checkpoint supports both task="transcribe"
// (source language preserved) and task="translate" (any source → English),
// which `.en`-only checkpoints reject. Cost: ~60 MB larger download than
// the English-only variant, same inference latency on fp16.
const MODEL_ID = "Xenova/whisper-base";

type ASRPipeline = (
  audio: Float32Array,
  options?: Record<string, unknown>,
) => Promise<{ text: string } | Array<{ text: string }>>;

let asrPromise: Promise<ASRPipeline> | null = null;

function loadASR(): Promise<ASRPipeline> {
  if (!asrPromise) {
    const p = (async () => {
      console.error("[whisper:transformers-js] loading pipeline (first call)...");
      const t0 = performance.now();
      const { pipeline } = await import("@huggingface/transformers");

      // ──────────────────────────────────────────────────────────────
      // Pipeline config is load-bearing. Do not tweak without reading:
      //
      // `dtype: "fp16"` — smallest Xenova variant that avoids quant-
      //   related issues entirely. q8 / int8 use QDQ patterns that
      //   trip ORT's QDQ→MatMulNBits fusion when it's enabled
      //   (`weight_merged_0_scale` missing). fp32 works but costs ~2×
      //   the download (485 MB vs 250 MB) with no speed benefit —
      //   ORT-node up-casts fp16 to fp32 at load so the kernels are
      //   identical. Revisit q8 only if we later re-enable fusion.
      //
      // `graphOptimizationLevel: "disabled"` — this fp16 Whisper
      //   export trips an ORT graph-optimization bug identically in
      //   both ORT-web and ORT-node:
      //
      //     "Exception during initialization: ... GetIndexFromName ...
      //      Attempting to get index by a name which does not exist:
      //      InsertedPrecisionFreeCast_.../layer_norm/Constant_output_0
      //      for node: /layers.0/self_attn_layer_norm/Mul/
      //                SimplifiedLayerNormFusion/"
      //
      //   Root cause (upstream, not ours): ORT's "insert precision-free
      //   cast" pass renames intermediate Cast outputs, then the
      //   `SimplifiedLayerNormFusion` pass looks up the old names and
      //   blows up. Reported on onnxruntime across several fp16
      //   transformer exports; unfixed in 1.26.0-dev as of 2026-04.
      //
      //   `"basic"` also runs `SimplifiedLayerNormFusion`, so it
      //   fails identically. `"disabled"` is the minimum-impact
      //   workaround that skips the offending pass.
      //
      //   Cost: unfused inference issues more kernel launches per
      //   layer, but on ORT-node native CPU that's still well below
      //   our tolerable latency budget. If ORT fixes the fusion pass,
      //   drop `session_options` and expect further speedups.
      // ──────────────────────────────────────────────────────────────
      const asr = (await pipeline("automatic-speech-recognition", MODEL_ID, {
        dtype: "fp16",
        session_options: {
          graphOptimizationLevel: "disabled",
        },
      })) as unknown as ASRPipeline;

      console.error(
        `[whisper:transformers-js] pipeline ready in ${(performance.now() - t0).toFixed(0)}ms`,
      );
      return asr;
    })();
    p.catch(() => {
      if (asrPromise === p) asrPromise = null;
    });
    asrPromise = p;
  }
  return asrPromise;
}

export const transformersJsProvider: TranscriptionProvider = {
  name: "transformers-js",
  async transcribe(audio: Float32Array, options: TranscribeOptions = {}): Promise<string> {
    const asr = await loadASR();
    const task = options.task ?? "transcribe";
    const t0 = performance.now();
    // Pipeline options: `task` toggles translation; `language` left
    // undefined so Whisper auto-detects the source language each clip.
    const out = await asr(audio, { task });
    const ms = performance.now() - t0;
    const text = (Array.isArray(out) ? out[0]?.text : out.text)?.trim() ?? "";
    const seconds = audio.length / 16000;
    const perSec = ms / seconds;
    console.error(
      `[whisper:transformers-js] ${task}: audio=${seconds.toFixed(2)}s ` +
        `inference=${ms.toFixed(0)}ms (${perSec.toFixed(0)}ms/audio-sec) chars=${text.length}`,
    );
    return text;
  },
};

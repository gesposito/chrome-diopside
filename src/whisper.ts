/**
 * Server-side Whisper transcription.
 *
 * Uses `@huggingface/transformers`'s Node backend (`onnxruntime-node`) —
 * the same library `src/inference.ts` already depends on for the 270M
 * Gemma model, so no new runtime deps.
 *
 * Contract with the extension:
 *   - The extension decodes `MediaRecorder` output to `Float32Array`
 *     mono at 16 kHz before sending it here. We don't do audio format
 *     conversion server-side because (a) browsers own the Opus/WebM
 *     codec and (b) adding ffmpeg or similar as a server dep would
 *     undo the "zero new deps" property above.
 *   - Audio comes in base64-encoded raw f32 LE bytes in a
 *     `{type: "transcribe", id, audioBase64}` WS message.
 *   - Reply is `{type: "transcription", id, text}` on success or
 *     `{type: "transcription-error", id, message}` on failure.
 *   - See `src/server.ts` `handleTranscribe` for the wire plumbing.
 *
 * Why server-side rather than in-browser:
 *   Prototyping Whisper directly in the extension via ORT-web / WASM
 *   measured ~1600 ms per audio-second on M1 Max (Whisper-base.en,
 *   fp16, graph opts disabled to work around the fusion bug noted
 *   below). ORT-node has native CPU kernels with much lower per-op
 *   launch overhead than WASM, so "unfused" here is still materially
 *   faster than the WASM path. It also keeps the ~24 MB ORT wasm +
 *   250 MB first-run model download out of the extension, and leaves
 *   room to swap up to `small.en` or `distil-small.en` later.
 *
 * Plan: `~/.claude/plans/audio-input.md` §"Primary plan".
 */

// `Xenova/whisper-base.en`: legacy transformers.js Whisper export,
// years of production use, no known graph/structure bugs. The newer
// `onnx-community/whisper-base.en` ships `q4` / `int8` files whose QDQ
// patterns trip ORT's MatMulNBits fusion (`weight_merged_0_scale`
// missing) and a `decoder_model_merged` whose `If` subgraph returns
// an outer-scope value directly — both block session creation. Stay
// on Xenova until onnx-community's export is republished and validated
// against ORT >= 1.26.
const MODEL_ID = "Xenova/whisper-base.en";

type ASRPipeline = (
  audio: Float32Array,
  options?: Record<string, unknown>,
) => Promise<{ text: string } | Array<{ text: string }>>;

let asrPromise: Promise<ASRPipeline> | null = null;

/**
 * Lazy-load the Whisper pipeline on first use. If the load rejects
 * we clear the cached promise so the next call retries rather than
 * replaying the same rejection forever.
 */
export function loadASR(): Promise<ASRPipeline> {
  if (!asrPromise) {
    const p = (async () => {
      console.error("[whisper] loading pipeline (first call)...");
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
      console.error(`[whisper] pipeline ready in ${(performance.now() - t0).toFixed(0)}ms`);
      return asr;
    })();
    p.catch(() => {
      if (asrPromise === p) asrPromise = null;
    });
    asrPromise = p;
  }
  return asrPromise;
}

/**
 * Run Whisper on a mono 16 kHz Float32Array. Returns the transcribed
 * text, trimmed. Logs timing so we can compare against the browser-
 * side baseline (~1600 ms per audio-second on WASM).
 */
export async function transcribe(audio: Float32Array): Promise<string> {
  const asr = await loadASR();
  const t0 = performance.now();
  const out = await asr(audio);
  const ms = performance.now() - t0;
  const text = (Array.isArray(out) ? out[0]?.text : out.text)?.trim() ?? "";
  const seconds = audio.length / 16000;
  const perSec = ms / seconds;
  console.error(
    `[whisper] transcribe: audio=${seconds.toFixed(2)}s inference=${ms.toFixed(0)}ms ` +
      `(${perSec.toFixed(0)}ms/audio-sec) chars=${text.length}`,
  );
  return text;
}

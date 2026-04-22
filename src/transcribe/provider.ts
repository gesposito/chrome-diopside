/**
 * Transcription provider interface.
 *
 * Whisper runs via multiple backends (current: `@huggingface/transformers`
 * on `onnxruntime-node`; spike: `whisper.cpp` CLI). This interface pins
 * the contract so `src/whisper.ts` can pick one at runtime via the
 * `TRANSCRIBE_PROVIDER` env var without touching callers.
 *
 * Providers receive a mono 16 kHz `Float32Array` (what the extension
 * produces after decoding the `MediaRecorder` blob). Any format coercion
 * needed by the backend (WAV encoding, Int16 conversion) lives inside
 * the provider.
 *
 * See `~/.claude/plans/audio-input.md` §"Alternatives".
 */
export interface TranscriptionProvider {
  /** Stable identifier used in logs and env-var dispatch. */
  readonly name: string;

  /**
   * Transcribe a mono 16 kHz audio buffer. Returns the trimmed text
   * (possibly empty). Throws on unrecoverable errors — the server's WS
   * handler catches and relays via `transcription-error`.
   */
  transcribe(audio: Float32Array): Promise<string>;
}

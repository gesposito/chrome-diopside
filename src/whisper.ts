/**
 * Server-side transcription façade.
 *
 * Picks a `TranscriptionProvider` based on the `TRANSCRIBE_PROVIDER`
 * env var, re-exports its `transcribe(audio)` so callers (the WS
 * handler in `src/server.ts`, any future REST endpoint, eval tooling)
 * don't care which backend is running.
 *
 * Currently only `transformers-js` is live (default). The dispatch
 * structure is kept around as the extension point for swapping in or
 * comparing alternate backends — previous iterations had a
 * `whisper-cpp` CLI provider that was benchmarked and removed
 * (transformers-js + ORT-node won on short command-style clips; see
 * `~/.claude/plans/audio-input.md` §"Alternatives" for the options
 * still on the table).
 *
 * To add a new provider: drop an `<n>.ts` into `src/transcribe/`
 * that exports a `TranscriptionProvider`, register it in `PROVIDERS`
 * below, and select it with `TRANSCRIBE_PROVIDER=<name>`.
 */

import type { TranscribeOptions, TranscriptionProvider } from "./transcribe/provider.ts";
import { transformersJsProvider } from "./transcribe/transformers-js.ts";

export type { TranscribeOptions } from "./transcribe/provider.ts";

const PROVIDERS: Record<string, TranscriptionProvider> = {
  "transformers-js": transformersJsProvider,
};

function pickProvider(): TranscriptionProvider {
  const name = (process.env.TRANSCRIBE_PROVIDER ?? "transformers-js").trim();
  const provider = PROVIDERS[name];
  if (!provider) {
    const known = Object.keys(PROVIDERS).join(", ");
    throw new Error(`Unknown TRANSCRIBE_PROVIDER=${JSON.stringify(name)}. Known: ${known}`);
  }
  return provider;
}

/**
 * Cached at module load so we (a) fail fast with a bad env var rather
 * than on the first mic click and (b) log which provider is active
 * once, not per-request.
 */
const activeProvider = pickProvider();
console.error(`[whisper] provider: ${activeProvider.name}`);

export async function transcribe(
  audio: Float32Array,
  options?: TranscribeOptions,
): Promise<string> {
  return activeProvider.transcribe(audio, options);
}

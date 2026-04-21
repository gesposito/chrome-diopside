/**
 * Voice transcription via the server.
 *
 * Records are captured in the browser with `MediaRecorder` (which owns
 * the Opus/WebM codec), decoded locally to 16 kHz mono Float32, then
 * shipped over the existing background→server WebSocket as base64. The
 * server runs Whisper via `@huggingface/transformers` + ORT-node and
 * replies with the transcription.
 *
 * Plan: `~/.claude/plans/audio-input.md` §"Primary plan".
 */

import type { PanelConnection } from "./panel-connection.ts";

const TARGET_SAMPLE_RATE = 16000;

type TranscriptionResponse =
  | { type: "transcription"; id: string; text: string }
  | { type: "transcription-error"; id: string; message: string };

/**
 * Convert a `MediaRecorder` blob (typically `audio/webm;codecs=opus`
 * at 48 kHz stereo) into the `Float32Array` mono @ 16 kHz that the
 * Whisper pipeline expects. The browser decodes — the server can't
 * without adding an ffmpeg dep, and all browsers ship the WebM/Opus
 * decoder anyway.
 */
export async function blobToFloat32Mono16k(blob: Blob): Promise<Float32Array> {
  const ctx = new AudioContext({ sampleRate: TARGET_SAMPLE_RATE });
  try {
    const buffer = await ctx.decodeAudioData(await blob.arrayBuffer());
    const mono =
      buffer.numberOfChannels === 1 ? buffer.getChannelData(0) : mixdownToMono(buffer);
    return new Float32Array(mono);
  } finally {
    await ctx.close();
  }
}

function mixdownToMono(buffer: AudioBuffer): Float32Array {
  const len = buffer.length;
  const out = new Float32Array(len);
  for (let ch = 0; ch < buffer.numberOfChannels; ch++) {
    const data = buffer.getChannelData(ch);
    for (let i = 0; i < len; i++) out[i] += data[i];
  }
  for (let i = 0; i < len; i++) out[i] /= buffer.numberOfChannels;
  return out;
}

/**
 * Base64-encode a `Uint8Array` without tripping the
 * `String.fromCharCode(...)` argument-count limit on large buffers.
 * Chunked at 32 KB which is well under any interpreter's cap.
 */
function bytesToBase64(bytes: Uint8Array): string {
  let binary = "";
  const chunk = 0x8000;
  for (let i = 0; i < bytes.length; i += chunk) {
    binary += String.fromCharCode.apply(
      null,
      Array.from(bytes.subarray(i, i + chunk)),
    );
  }
  return btoa(binary);
}

/**
 * Request/response manager for voice transcription over the panel
 * connection. One instance per side panel; wire it up at mount and
 * tear it down on unmount via `dispose()`.
 */
export class VoiceTranscriber {
  private readonly pending = new Map<
    string,
    { resolve: (text: string) => void; reject: (err: Error) => void }
  >();
  private readonly offMessage: () => void;

  constructor(private readonly conn: PanelConnection) {
    this.offMessage = conn.onMessage((raw: unknown) => {
      const msg = raw as TranscriptionResponse;
      if (msg.type !== "transcription" && msg.type !== "transcription-error") return;
      if (typeof msg.id !== "string") return;
      const waiter = this.pending.get(msg.id);
      if (!waiter) return;
      this.pending.delete(msg.id);
      if (msg.type === "transcription") {
        waiter.resolve(msg.text);
      } else {
        waiter.reject(new Error(msg.message));
      }
    });
  }

  /**
   * Send a decoded audio clip to the server for transcription.
   * Resolves with the transcribed text (possibly empty), rejects if
   * the server returns an error or the connection drops.
   */
  transcribe(audio: Float32Array): Promise<string> {
    const id = crypto.randomUUID();
    const audioBase64 = bytesToBase64(
      new Uint8Array(audio.buffer, audio.byteOffset, audio.byteLength),
    );
    return new Promise<string>((resolve, reject) => {
      this.pending.set(id, { resolve, reject });
      try {
        this.conn.postMessage({
          kind: "transcribe",
          id,
          audioBase64,
        });
      } catch (err) {
        this.pending.delete(id);
        reject(err instanceof Error ? err : new Error(String(err)));
      }
    });
  }

  dispose(): void {
    this.offMessage();
    for (const { reject } of this.pending.values()) {
      reject(new Error("VoiceTranscriber disposed"));
    }
    this.pending.clear();
  }
}

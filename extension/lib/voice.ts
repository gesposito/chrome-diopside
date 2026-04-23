/**
 * Voice transcription via the server.
 *
 * Audio is captured by the VAD pipeline (`@ricky0123/vad-web`) which
 * already yields 16 kHz mono Float32, then shipped over the existing
 * background→server WebSocket as base64. The server runs Whisper via
 * `@huggingface/transformers` + ORT-node and replies with the transcription.
 *
 * Plan: `~/.claude/plans/audio-input.md` §"Primary plan".
 */

import type { PanelConnection } from "./panel-connection.ts";

type TranscriptionResponse =
  | { type: "transcription"; id: string; text: string }
  | { type: "transcription-error"; id: string; message: string };

/**
 * Base64-encode a `Uint8Array` without tripping the
 * `String.fromCharCode(...)` argument-count limit on large buffers.
 * Chunked at 32 KB which is well under any interpreter's cap.
 */
function bytesToBase64(bytes: Uint8Array): string {
  let binary = "";
  const chunk = 0x8000;
  for (let i = 0; i < bytes.length; i += chunk) {
    binary += String.fromCharCode.apply(null, Array.from(bytes.subarray(i, i + chunk)));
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
   * the server returns an error or the connection drops. `task` picks
   * Whisper's mode: `"transcribe"` keeps the source language;
   * `"translate"` forces English output.
   */
  transcribe(
    audio: Float32Array,
    options: { task?: "transcribe" | "translate" } = {},
  ): Promise<string> {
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
          task: options.task,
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

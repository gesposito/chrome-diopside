/**
 * Thin wrapper around `MediaRecorder` that opens a mic stream, records
 * chunks, and produces a Blob on stop. Single-shot (not streaming).
 *
 * Side panel calls are gated on the mic permission already being granted
 * via the full-tab `permission.html` flow — this class does NOT trigger
 * the native permission prompt. If permission is missing it will throw
 * `NotAllowedError` (handled by the caller to re-open `permission.html`).
 */

export interface Recorder {
  stop(): Promise<Blob>;
  cancel(): void;
  readonly startedAt: number;
}

export async function startRecording(): Promise<Recorder> {
  const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
  const rec = new MediaRecorder(stream);
  const chunks: Blob[] = [];
  rec.addEventListener("dataavailable", (e) => {
    if (e.data.size > 0) chunks.push(e.data);
  });
  rec.start();
  const startedAt = performance.now();

  const closeStream = () => stream.getTracks().forEach((t) => t.stop());

  return {
    startedAt,
    async stop(): Promise<Blob> {
      if (rec.state === "inactive") {
        closeStream();
        return new Blob(chunks, { type: rec.mimeType || "audio/webm" });
      }
      const blob = await new Promise<Blob>((resolve) => {
        rec.addEventListener(
          "stop",
          () => resolve(new Blob(chunks, { type: rec.mimeType || "audio/webm" })),
          { once: true },
        );
        rec.stop();
      });
      closeStream();
      return blob;
    },
    cancel() {
      if (rec.state !== "inactive") rec.stop();
      closeStream();
    },
  };
}

/**
 * Hands-free voice input via continuous Silero VAD.
 *
 * Mic stays open; `@ricky0123/vad-web` gates utterances client-side;
 * each detected speech segment goes through `VoiceTranscriber` (server-
 * side Whisper over the existing WS) and auto-submits via the caller's
 * `onSubmit` callback after a 1 s cancelable grace window.
 *
 * Plan: `~/.claude/plans/voice-always-on.md` §"Level 2", tuning from
 * `~/.claude/plans/voice-commands.md`.
 *
 * Lazy-loaded by design: `App.tsx` does `await import(…)` on first
 * voice-mode toggle-on, so the ~26 MB VAD asset chunk only pays for
 * itself when a user opts in.
 */

import { MicVAD } from "@ricky0123/vad-web";
import type { VoiceTranscriber } from "./voice.ts";

/**
 * Whisper hallucinations common enough to block unconditionally. We
 * keep the set small and high-precision — better to let a noisy edge
 * case through than to silently swallow real commands.
 */
const BLOCKLIST = new Set<string>([
  "",
  "you",
  "...",
  "the",
  "so",
  "thanks for watching",
  "thank you",
  "[music]",
  "(music)",
  "[music playing]",
  "please subscribe",
  "subscribe",
  "bye",
  "goodbye",
]);

function passesGuardrails(text: string): boolean {
  const t = text
    .trim()
    .toLowerCase()
    .replace(/[.!?]+$/, "");
  if (t.length < 3) return false;
  if (BLOCKLIST.has(t)) return false;
  return true;
}

export interface VoiceModeCallbacks {
  onListeningChange: (listening: boolean) => void;
  onNoise?: () => void;
  onTranscribingChange: (transcribing: boolean) => void;
  /**
   * Fires when a transcript is queued for auto-submit (start of 1 s grace).
   * Only emitted when `autoSubmit` is true.
   */
  onPendingSubmit: (text: string) => void;
  /**
   * Fires with the final transcript. When `autoSubmit` is true, this is the
   * post-grace "send it" signal; when false, it's the "here's your text"
   * signal fired immediately after transcription.
   */
  onSubmit: (text: string) => void;
  onError: (message: string) => void;
}

export interface VoiceModeOptions {
  /**
   * Persistent mode (default): mic stays open across utterances, VAD
   * re-arms after each one — the hands-free always-on experience.
   *
   * One-shot mode: after the first successful transcription the VAD is
   * torn down automatically. Used by tap-to-talk: user clicks mic, speaks,
   * VAD boundary-detects silence, transcript fills the input, done.
   */
  oneShot?: boolean;
  /**
   * When true (default), transcripts go through the 1 s grace window and
   * eventually call `onSubmit` — appropriate for hands-free use where the
   * user wants the message to send itself. When false, `onSubmit` fires
   * immediately with the transcript and the caller decides what to do
   * with it (typically: fill the input, let the user hit send manually).
   */
  autoSubmit?: boolean;
  /**
   * Whisper task. `"transcribe"` (default) keeps the source language;
   * `"translate"` forces English output — handy when the user speaks a
   * non-English language but the downstream fine-tune is English-only.
   */
  task?: "transcribe" | "translate";
}

const PENDING_SUBMIT_MS = 1000;

export class VoiceMode {
  private vad: Awaited<ReturnType<typeof MicVAD.new>> | null = null;
  /** Paused when the assistant is streaming or the user is typing. */
  private armed = true;
  private pendingTimer: ReturnType<typeof setTimeout> | null = null;
  private destroyed = false;
  private readonly oneShot: boolean;
  private readonly autoSubmit: boolean;
  private readonly task: "transcribe" | "translate";

  constructor(
    private readonly voice: VoiceTranscriber,
    private readonly cb: VoiceModeCallbacks,
    options: VoiceModeOptions = {},
  ) {
    this.oneShot = options.oneShot ?? false;
    this.autoSubmit = options.autoSubmit ?? true;
    this.task = options.task ?? "transcribe";
  }

  async start(assetBaseUrl: string): Promise<void> {
    if (this.vad || this.destroyed) return;

    // Tuning biased toward false-negatives: a missed command → user
    // repeats; a false-positive command → rogue browser action. See
    // `~/.claude/plans/voice-commands.md` §2. (The plan doc references
    // the older `*Frames` option names; @ricky0123/vad-web 0.0.30
    // renamed these to `*Ms` — functionally equivalent, translated
    // here for the 512-samples/frame @ 16 kHz v5 model.)
    this.vad = await MicVAD.new({
      model: "v5",
      positiveSpeechThreshold: 0.6,
      negativeSpeechThreshold: 0.4,
      minSpeechMs: 300, // ~9 frames: reject coughs / keystrokes
      redemptionMs: 750, // ~24 frames: wait long enough to not cut trailing words
      preSpeechPadMs: 160, // ~5 frames: pre-speech context for Whisper
      baseAssetPath: assetBaseUrl,
      onnxWASMBasePath: assetBaseUrl,
      onSpeechStart: () => {
        if (!this.armed) return;
        this.cb.onListeningChange(true);
      },
      onSpeechEnd: (audio) => {
        this.cb.onListeningChange(false);
        if (!this.armed) return;
        void this.handleSpeechEnd(audio);
      },
      onVADMisfire: () => {
        this.cb.onListeningChange(false);
        this.cb.onNoise?.();
      },
    });
    if (this.destroyed) {
      this.vad.destroy();
      this.vad = null;
      return;
    }
    this.vad.start();
  }

  private async handleSpeechEnd(audio: Float32Array): Promise<void> {
    this.cb.onTranscribingChange(true);
    let text: string;
    try {
      text = await this.voice.transcribe(audio, { task: this.task });
    } catch (err) {
      this.cb.onTranscribingChange(false);
      this.cb.onError(err instanceof Error ? err.message : String(err));
      return;
    }
    this.cb.onTranscribingChange(false);
    if (!passesGuardrails(text)) {
      this.cb.onNoise?.();
      // Noise in one-shot mode still tears down — the tap-to-talk user
      // meant a single utterance; feeding them a stuck listening session
      // is worse than letting them tap again.
      if (this.oneShot) void this.destroy();
      return;
    }

    this.clearPending();
    if (this.autoSubmit) {
      this.cb.onPendingSubmit(text);
      this.pendingTimer = setTimeout(() => {
        this.pendingTimer = null;
        if (this.destroyed) return;
        this.cb.onSubmit(text);
        if (this.oneShot) void this.destroy();
      }, PENDING_SUBMIT_MS);
    } else {
      this.cb.onSubmit(text);
      if (this.oneShot) void this.destroy();
    }
  }

  /**
   * Cancel a pending auto-submit (called when the user taps the
   * voice-mode toggle during the 1 s grace window, or when voice
   * mode is turned off entirely).
   */
  cancelPendingSubmit(): boolean {
    if (!this.pendingTimer) return false;
    this.clearPending();
    return true;
  }

  private clearPending(): void {
    if (this.pendingTimer) {
      clearTimeout(this.pendingTimer);
      this.pendingTimer = null;
    }
  }

  /** Pause listening (assistant streaming / typing) without destroying the VAD. */
  pause(): void {
    this.armed = false;
    this.vad?.pause();
    this.clearPending();
    this.cb.onListeningChange(false);
  }

  /** Resume listening after a pause. */
  resume(): void {
    if (this.destroyed) return;
    this.armed = true;
    this.vad?.start();
  }

  async destroy(): Promise<void> {
    this.destroyed = true;
    this.clearPending();
    if (this.vad) {
      this.vad.destroy();
      this.vad = null;
    }
    this.cb.onListeningChange(false);
    this.cb.onTranscribingChange(false);
  }
}

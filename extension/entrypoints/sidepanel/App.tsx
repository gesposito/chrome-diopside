import { useChat } from "@ai-sdk/react";
import { useEffect, useRef, useState } from "react";

import { PanelConnection } from "../../lib/panel-connection.ts";
import { WsChatTransport } from "../../lib/ws-transport.ts";
import { startRecording, type Recorder } from "../../lib/mic-recorder.ts";
import { VoiceTranscriber, blobToFloat32Mono16k } from "../../lib/voice.ts";
// Type-only import — the runtime module (and its ~26 MB of VAD + ORT
// assets) is code-split via dynamic `import()` on first toggle-on, so
// users who never enable voice mode pay zero bundle cost.
import type { VoiceMode } from "../../lib/voice-mode.ts";
import type {
  ChromeDiopsideUIMessage,
  ExecutionData,
  GroundingData,
  PredictionData,
} from "../../lib/types.ts";

/**
 * Side panel UI.
 *
 * The transport-level AI SDK integration lives in `lib/ws-transport.ts`; this
 * file stays framework-agnostic in spirit — we just use `useChat` for chat
 * state and render pipeline trace parts as typed data-* entries.
 *
 * Connection lifecycle is still managed here because attaching
 * `chrome.debugger` is orthogonal to chat: the user clicks "connect" once
 * per session, which posts a control message to background; once background
 * confirms `ready` we allow `sendMessage` to run.
 */

type Status = "idle" | "connecting" | "ready" | "error";

/**
 * Where the CDP session runs.
 *   - "local":  chrome.debugger attached to the user's active tab.
 *   - "kernel": remote browser spun up on kernel.sh by the server; no local
 *               debugger attachment. See ~/.claude/plans/kernel-integration.md.
 */
type Backend = "local" | "kernel";

/** Persisted preference key in browser.storage.local. */
const BACKEND_STORAGE_KEY = "chromeDiopside.backend";

type ControlMessage = {
  type: string;
  msgId?: string;
  message?: string;
  target?: string;
  /** Populated on kernel `ready` replies. */
  liveViewUrl?: string | null;
  sessionId?: string | null;
  [key: string]: unknown;
};

function App() {
  const [text, setText] = useState("");
  const [status, setStatus] = useState<Status>("idle");
  const [attachError, setAttachError] = useState<string | null>(null);
  const [backend, setBackend] = useState<Backend>("local");
  const [liveViewUrl, setLiveViewUrl] = useState<string | null>(null);
  // Tab we previously opened for the *current* `liveViewUrl`. Cleared on URL
  // change so a fresh kernel session always opens a new tab (the old URL's
  // JWT is dead anyway — reusing the tab would just show an error page).
  const [liveViewTabId, setLiveViewTabId] = useState<number | null>(null);
  const logRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    setLiveViewTabId(null);
  }, [liveViewUrl]);

  const openLiveView = async () => {
    if (!liveViewUrl) return;
    // Reuse the previously-opened tab if the user hasn't closed it;
    // falling back to a new tab when `tabs.update` throws (tab gone).
    if (liveViewTabId !== null) {
      try {
        await browser.tabs.update(liveViewTabId, { active: true });
        return;
      } catch {
        // Tab was closed — open a fresh one below.
      }
    }
    const tab = await browser.tabs.create({ url: liveViewUrl, active: true });
    if (tab.id !== undefined) setLiveViewTabId(tab.id);
  };

  // Load the last-used backend so the selector remembers across panel reloads.
  // MV3 panels can unmount at any time; persisting to storage keeps the
  // toggle coherent with the server's actual session state on reopen.
  useEffect(() => {
    void browser.storage.local.get(BACKEND_STORAGE_KEY).then((result) => {
      const v = (result as Record<string, unknown>)[BACKEND_STORAGE_KEY];
      if (v === "kernel" || v === "local") setBackend(v);
    });
  }, []);

  const chooseBackend = (b: Backend) => {
    setBackend(b);
    void browser.storage.local.set({ [BACKEND_STORAGE_KEY]: b });
  };

  // Connection + transport are stable across renders. The connection
  // survives MV3 worker recycles — `reconnect()` swaps the underlying Port
  // and existing subscribers stay wired.
  const [conn] = useState(() => new PanelConnection("cdp-diopside"));
  const [transport] = useState(() => new WsChatTransport(conn));
  const [voice] = useState(() => new VoiceTranscriber(conn));

  const {
    messages,
    sendMessage,
    status: chatStatus,
    error,
  } = useChat<ChromeDiopsideUIMessage>({ transport });

  // ── Voice input ──────────────────────────────────────────────────────
  // Click-to-toggle: first click opens mic → records; second click stops
  // → decodes locally to 16 kHz Float32 mono → ships to server-side
  // Whisper over the existing WS → populates the text input. Mic
  // permission is gated by `permission.html` (opened as a full tab) on
  // first use because side-panel contexts can't surface the native
  // permission UI themselves.
  type MicState = "idle" | "recording" | "transcribing" | "error";
  const [micState, setMicState] = useState<MicState>("idle");
  const [micError, setMicError] = useState<string | null>(null);
  const recorderRef = useRef<Recorder | null>(null);
  const MAX_RECORD_MS = 30_000;

  const openPermissionTab = () => {
    void browser.tabs.create({
      url: browser.runtime.getURL("/permission.html"),
    });
  };

  const startMic = async () => {
    setMicError(null);
    try {
      const rec = await startRecording();
      recorderRef.current = rec;
      setMicState("recording");
      // Safety cap — auto-stop at 30s to avoid runaway recordings.
      setTimeout(() => {
        if (recorderRef.current === rec && micState !== "transcribing") {
          void stopMic();
        }
      }, MAX_RECORD_MS);
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      // The NotAllowedError here means the extension origin doesn't yet
      // have mic permission — send the user through the full-tab flow.
      if (err instanceof DOMException && err.name === "NotAllowedError") {
        setMicState("error");
        setMicError("Microphone permission needed. Opening permission page…");
        openPermissionTab();
      } else {
        setMicState("error");
        setMicError(`Could not start microphone: ${msg}`);
      }
    }
  };

  const stopMic = async () => {
    const rec = recorderRef.current;
    if (!rec) return;
    recorderRef.current = null;
    setMicState("transcribing");
    try {
      const blob = await rec.stop();
      const audio = await blobToFloat32Mono16k(blob);
      const transcribed = await voice.transcribe(audio);
      if (transcribed) {
        setText((prev) => (prev ? `${prev} ${transcribed}` : transcribed));
      }
      setMicState("idle");
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      setMicState("error");
      setMicError(`Transcription failed: ${msg}`);
    }
  };

  const toggleMic = () => {
    if (micState === "recording") void stopMic();
    else if (micState === "idle" || micState === "error") void startMic();
    // transcribing state: ignore clicks until done.
  };

  // ── Voice mode (always-on, VAD-gated) ────────────────────────────────
  // Separate workflow from click-to-record above. User toggles on,
  // Silero VAD (`@ricky0123/vad-web`, lazy-loaded) gates each utterance,
  // server-side Whisper transcribes, a 1 s grace window lets the user
  // cancel a misfire by tapping the toggle again. See
  // `~/.claude/plans/voice-always-on.md` and `voice-commands.md`.
  type VMState =
    | "off"
    | "idle" // armed, waiting for speech
    | "hearing" // speech in progress
    | "transcribing" // audio submitted to server
    | "pending" // transcription back, 1 s grace before send
    | "paused"; // armed but muted (chat streaming or user typing)
  const [vmState, setVmState] = useState<VMState>("off");
  const [vmError, setVmError] = useState<string | null>(null);
  const vmRef = useRef<VoiceMode | null>(null);
  // Raw sub-states (what the VoiceMode itself emits) — combined with the
  // pause-derived state below to produce the user-visible `vmState`.
  const [vmListening, setVmListening] = useState(false);
  const [vmTranscribing, setVmTranscribing] = useState(false);
  const [vmPending, setVmPending] = useState(false);

  const startVoiceMode = async () => {
    if (vmRef.current) return;
    setVmError(null);
    setVmState("idle");
    try {
      const { VoiceMode: VoiceModeCtor } = await import("../../lib/voice-mode.ts");
      if (vmRef.current) return; // concurrent toggle
      const vm = new VoiceModeCtor(voice, {
        onListeningChange: setVmListening,
        onTranscribingChange: setVmTranscribing,
        onPendingSubmit: () => setVmPending(true),
        onSubmit: (txt) => {
          setVmPending(false);
          void sendMessage({ text: txt });
        },
        onError: (msg) => {
          setVmError(msg);
          void stopVoiceMode();
        },
      });
      vmRef.current = vm;
      const assetBase = browser.runtime.getURL(
        "/vad/" as unknown as Parameters<typeof browser.runtime.getURL>[0],
      );
      await vm.start(assetBase);
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      if (err instanceof DOMException && err.name === "NotAllowedError") {
        setVmError("Microphone permission needed. Opening permission page…");
        openPermissionTab();
      } else {
        setVmError(`Voice mode failed: ${msg}`);
      }
      const existing = vmRef.current;
      vmRef.current = null;
      void existing?.destroy();
      setVmState("off");
    }
  };

  const stopVoiceMode = async () => {
    const vm = vmRef.current;
    if (!vm) return;
    vmRef.current = null;
    await vm.destroy();
    setVmListening(false);
    setVmTranscribing(false);
    setVmPending(false);
    setVmState("off");
  };

  const toggleVoiceMode = () => {
    // Tap during the 1 s grace → cancel pending submit but stay on.
    if (vmPending && vmRef.current) {
      vmRef.current.cancelPendingSubmit();
      setVmPending(false);
      return;
    }
    if (vmState === "off") void startVoiceMode();
    else void stopVoiceMode();
  };

  useEffect(() => {
    const offMsg = conn.onMessage((raw: unknown) => {
      const m = raw as ControlMessage;
      // Out-of-band control messages (no msgId): connection lifecycle.
      // Per-turn messages (msgId present) are the transport's concern.
      if (m.msgId) return;
      if (m.type === "ready") {
        setStatus("ready");
        setAttachError(null);
        // Kernel-mode ready replies carry the live-view URL (null when the
        // browser is headless) and the kernel session id (surfaced in the
        // status line). Local-mode replies don't include these.
        setLiveViewUrl(typeof m.liveViewUrl === "string" ? m.liveViewUrl : null);
      } else if (m.type === "error") {
        setStatus("error");
        setAttachError(typeof m.message === "string" ? m.message : "unknown error");
        setLiveViewUrl(null);
      }
    });
    const offDisc = conn.onDisconnect(() => {
      // MV3 killed the background worker. Surface it so the reconnect
      // button appears instead of silently leaving the UI on "ready".
      setStatus("error");
      setAttachError(
        "background disconnected (the service worker likely went idle). Click reconnect.",
      );
    });
    return () => {
      offMsg();
      offDisc();
      voice.dispose();
      conn.dispose();
    };
  }, [conn, voice]);

  useEffect(() => {
    logRef.current?.scrollTo({ top: logRef.current.scrollHeight });
  }, [messages, chatStatus]);

  // Pause voice mode while the assistant is streaming or the user is
  // typing. Matches the `voice-always-on.md` §"UX questions" defaults:
  // one input method at a time, no interruption semantics.
  const vmInFlight = chatStatus === "submitted" || chatStatus === "streaming";
  const vmShouldPause = vmInFlight || text.length > 0;
  useEffect(() => {
    const vm = vmRef.current;
    if (!vm) return;
    if (vmShouldPause) vm.pause();
    else vm.resume();
  }, [vmShouldPause]);

  // Derive the user-visible state from the VoiceMode sub-signals.
  useEffect(() => {
    if (!vmRef.current) {
      setVmState("off");
      return;
    }
    if (vmShouldPause) setVmState("paused");
    else if (vmPending) setVmState("pending");
    else if (vmTranscribing) setVmState("transcribing");
    else if (vmListening) setVmState("hearing");
    else setVmState("idle");
  }, [vmShouldPause, vmPending, vmTranscribing, vmListening]);

  // Cleanup on unmount.
  useEffect(() => {
    return () => {
      const vm = vmRef.current;
      vmRef.current = null;
      void vm?.destroy();
    };
  }, []);

  const connect = () => {
    if (status === "connecting" || status === "ready") return;
    // If the Port died (MV3 recycle, bg crash, or a previous error), open
    // a fresh one. A new Port spins up a new Session in background.ts,
    // which redoes the debugger-attach + WS-init flow.
    if (conn.isDisconnected) conn.reconnect();
    setStatus("connecting");
    setAttachError(null);
    setLiveViewUrl(null);
    try {
      conn.postMessage({
        kind: "connect",
        backend,
        // Kernel idle timeout bumped to 10 min; the default 60s kills
        // sessions between prompts when the user is thinking.
        kernelOptions: backend === "kernel" ? { timeoutSeconds: 600, stealth: true } : undefined,
      });
    } catch (err) {
      setStatus("error");
      setAttachError(
        `could not reach background: ${err instanceof Error ? err.message : String(err)}`,
      );
    }
  };

  /**
   * Tear down the current session. We drop the panel Port which triggers
   * `session.dispose()` in background.ts — that detaches any debugger,
   * closes the server WS, and the server's `cleanupSession` DELETEs the
   * kernel browser (if any). A fresh Port is opened immediately so the
   * next connect doesn't have to wait.
   */
  const disconnect = () => {
    conn.reconnect();
    setStatus("idle");
    setAttachError(null);
    setLiveViewUrl(null);
  };

  const onSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    const t = text.trim();
    if (!t || status !== "ready" || chatStatus === "streaming" || chatStatus === "submitted")
      return;
    void sendMessage({ text: t });
    setText("");
  };

  const canConnect = status === "idle" || status === "error";
  const canDisconnect = status === "ready" || status === "connecting";
  const inFlight = chatStatus === "submitted" || chatStatus === "streaming";
  const sendDisabled = status !== "ready" || !text.trim() || inFlight;

  return (
    <div className="root">
      <header>
        <h1>Chrome Diopside</h1>
        <div className="header-right">
          <select
            className="backend"
            value={backend}
            onChange={(e) => chooseBackend(e.target.value as Backend)}
            disabled={!canConnect}
            title={canConnect ? "Where to run CDP commands" : "Disconnect to change target"}
          >
            <option value="local">local tab</option>
            <option value="kernel">kernel.sh</option>
          </select>
          <button
            type="button"
            className={`voice-mode voice-mode-${vmState}`}
            onClick={toggleVoiceMode}
            disabled={status !== "ready"}
            aria-label={vmToggleLabel(vmState)}
            title={vmToggleLabel(vmState)}
          >
            {vmToggleIcon(vmState)}
          </button>
          <span className={`status status-${status}`}>{statusLabel(status, chatStatus)}</span>
          {canConnect && (
            <button type="button" className="connect" onClick={connect}>
              {status === "error" ? "reconnect" : "connect"}
            </button>
          )}
          {canDisconnect && (
            <button type="button" className="connect" onClick={disconnect}>
              disconnect
            </button>
          )}
        </div>
      </header>

      {liveViewUrl && (
        <div className="live-view-bar">
          <span>kernel.sh live view ready</span>
          <button type="button" className="connect" onClick={() => void openLiveView()}>
            open in new tab →
          </button>
        </div>
      )}

      <div ref={logRef} className="log">
        {messages.length === 0 && !attachError && (
          <div className="empty">
            {status === "idle"
              ? backend === "kernel"
                ? "Click connect to spin up a remote kernel.sh browser."
                : "Click connect to attach the debugger to the active tab."
              : status === "connecting"
                ? backend === "kernel"
                  ? "Creating kernel.sh session…"
                  : "Connecting…"
                : backend === "kernel"
                  ? "Type an instruction below to try it on the remote browser."
                  : "Type an instruction below to try it on the current tab."}
          </div>
        )}
        {messages.map((m) => (
          <MessageBlock key={m.id} message={m} />
        ))}
        {inFlight && (
          <div className="entry entry-pending">
            <div className="entry-label">working…</div>
          </div>
        )}
        {attachError && (
          <div className="entry entry-error">
            <div className="entry-label">error</div>
            <div className="entry-body">{attachError}</div>
          </div>
        )}
        {error && (
          <div className="entry entry-error">
            <div className="entry-label">error</div>
            <div className="entry-body">{error.message}</div>
          </div>
        )}
      </div>

      {micError && (
        <div className="entry entry-error" style={{ margin: "0 12px 8px" }}>
          <div className="entry-label">mic</div>
          <div className="entry-body">{micError}</div>
        </div>
      )}
      {vmError && (
        <div className="entry entry-error" style={{ margin: "0 12px 8px" }}>
          <div className="entry-label">voice mode</div>
          <div className="entry-body">{vmError}</div>
        </div>
      )}

      <form onSubmit={onSubmit} className="input">
        <button
          type="button"
          className={`mic mic-${micState}`}
          onClick={toggleMic}
          disabled={status !== "ready" || micState === "transcribing" || vmState !== "off"}
          aria-label={
            vmState !== "off"
              ? "Disabled — voice mode is active"
              : micState === "recording"
                ? "Stop recording"
                : micState === "transcribing"
                  ? "Transcribing…"
                  : "Start voice input"
          }
          title={
            vmState !== "off"
              ? "Click-to-record disabled while voice mode is active"
              : micState === "recording"
                ? "Stop"
                : micState === "transcribing"
                  ? "Transcribing…"
                  : "Voice input"
          }
        >
          {micState === "recording" ? "■" : micState === "transcribing" ? "…" : "🎤"}
        </button>
        <input
          value={text}
          onChange={(e) => setText(e.target.value)}
          placeholder="e.g. click the login button"
          disabled={status !== "ready"}
          autoFocus
        />
        <button type="submit" disabled={sendDisabled}>
          {inFlight ? "…" : "send"}
        </button>
      </form>
    </div>
  );
}

function MessageBlock({ message }: { message: ChromeDiopsideUIMessage }) {
  if (message.role === "user") {
    const text = message.parts
      .filter((p): p is { type: "text"; text: string } => p.type === "text")
      .map((p) => p.text)
      .join("");
    return (
      <div className="entry entry-user">
        <div className="entry-label">you</div>
        <div className="entry-body">{text}</div>
      </div>
    );
  }
  return (
    <>
      {message.parts.map((part, i) => {
        switch (part.type) {
          case "data-prediction":
            return <PredictionEntry key={`${message.id}-${i}`} data={part.data} />;
          case "data-grounding":
            return <GroundingEntry key={`${message.id}-${i}`} data={part.data} />;
          case "data-execution":
            return <ExecutionEntry key={`${message.id}-${i}`} data={part.data} />;
          default:
            return null;
        }
      })}
    </>
  );
}

function PredictionEntry({ data }: { data: PredictionData }) {
  return (
    <div className="entry entry-prediction">
      <CollapsibleEntry
        label="prediction"
        summary={summarizeCall(data.tool, data.arguments)}
        meta={`${data.latencyMs}ms`}
        payload={{ tool: data.tool, arguments: data.arguments }}
      />
    </div>
  );
}

function GroundingEntry({ data }: { data: GroundingData }) {
  if (!data.grounded) {
    // Passthrough — args are identical to the prediction above; no point
    // re-rendering them.
    return (
      <div className="entry entry-grounding entry-passthrough">
        <div className="entry-label">
          grounding
          <span className="entry-meta">passthrough — {data.reason ?? "n/a"}</span>
        </div>
      </div>
    );
  }
  return (
    <div className="entry entry-grounding">
      <CollapsibleEntry
        label="grounding"
        summary={summarizeCall(data.tool, data.arguments)}
        meta="rewritten"
        payload={{ tool: data.tool, arguments: data.arguments }}
      />
    </div>
  );
}

function ExecutionEntry({ data }: { data: ExecutionData }) {
  return (
    <div className={`entry entry-execution${data.ok ? "" : " entry-error"}`}>
      <CollapsibleEntry
        label="execution"
        summary={data.ok ? summarizeResult(data.result) : (data.error ?? "failed")}
        meta={`${data.ok ? "ok" : "failed"} · ${data.latencyMs}ms`}
        payload={data.ok ? { result: data.result } : { error: data.error }}
      />
    </div>
  );
}

function CollapsibleEntry({
  label,
  summary,
  meta,
  payload,
}: {
  label: string;
  summary: string;
  meta?: string;
  payload: unknown;
}) {
  const [open, setOpen] = useState(false);
  return (
    <>
      <button type="button" className="entry-head" onClick={() => setOpen((o) => !o)}>
        <span className="entry-label">
          {label}
          {meta && <span className="entry-meta">{meta}</span>}
        </span>
        <span className="entry-summary">{summary}</span>
        <span className="entry-caret">{open ? "▾" : "▸"}</span>
      </button>
      {open && <pre className="entry-body">{JSON.stringify(payload, null, 2)}</pre>}
    </>
  );
}

/** Tool-specific one-liners. Falls back to single-line JSON for unknown tools. */
function summarizeCall(tool: string | null, args: unknown): string {
  if (!tool) return "(no tool)";
  const a = (args ?? {}) as Record<string, unknown>;
  switch (tool) {
    case "Page.navigate":
      return `${tool} → ${asStr(a.url) ?? "?"}`;
    case "Input.dispatchMouseEvent":
      return `${tool} → ${asStr(a.type) ?? "?"} · ${asStr(a.button) ?? "?"} · (${a.x ?? "?"}, ${a.y ?? "?"})`;
    case "Input.dispatchKeyEvent":
      return `${tool} → ${asStr(a.type) ?? "?"} · ${asStr(a.key) ?? asStr(a.code) ?? "?"}`;
    case "Input.insertText":
      return `${tool} → ${JSON.stringify(a.text ?? "")}`;
    case "Page.navigateToHistoryEntry":
      return `${tool} → entryId=${a.entryId ?? "?"}`;
    case "DOM.scrollIntoViewIfNeeded":
    case "DOM.setFileInputFiles":
      return tool;
    case "Page.reload":
      return tool;
    default: {
      const s = JSON.stringify(args ?? {});
      return `${tool} ${s.length > 60 ? s.slice(0, 57) + "…" : s}`;
    }
  }
}

function summarizeResult(result: unknown): string {
  if (result === undefined || result === null) return "ok";
  const s = JSON.stringify(result);
  if (s === "{}") return "ok";
  return s.length > 60 ? s.slice(0, 57) + "…" : s;
}

function asStr(v: unknown): string | undefined {
  return typeof v === "string" ? v : undefined;
}

type VoiceModeUIState = "off" | "idle" | "hearing" | "transcribing" | "pending" | "paused";

function vmToggleLabel(s: VoiceModeUIState): string {
  switch (s) {
    case "off":
      return "Enable always-on voice mode";
    case "idle":
      return "Voice mode on — listening";
    case "hearing":
      return "Voice mode on — speech detected";
    case "transcribing":
      return "Voice mode on — transcribing";
    case "pending":
      return "Tap to cancel auto-send";
    case "paused":
      return "Voice mode paused (finish typing / wait for reply)";
  }
}

function vmToggleIcon(s: VoiceModeUIState): string {
  switch (s) {
    case "off":
      return "voice";
    case "idle":
      return "● voice";
    case "hearing":
      return "◉ listening";
    case "transcribing":
      return "… decoding";
    case "pending":
      return "↩ cancel 1s";
    case "paused":
      return "◯ paused";
  }
}

function statusLabel(s: Status, chat: string): string {
  if (s === "ready" && (chat === "submitted" || chat === "streaming")) return "working…";
  switch (s) {
    case "connecting":
      return "connecting…";
    case "ready":
      return "ready";
    case "error":
      return "error";
    default:
      return "idle";
  }
}

export default App;

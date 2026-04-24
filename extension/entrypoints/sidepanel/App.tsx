import { useChat } from "@ai-sdk/react";
import { useEffect, useRef, useState } from "react";
import { ChevronDown, ChevronRight, ExternalLink, Loader2, Lock, Mic, Send } from "lucide-react";

import { PanelConnection } from "../../lib/panel-connection.ts";
import { WsChatTransport } from "../../lib/ws-transport.ts";
import { VoiceTranscriber } from "../../lib/voice.ts";
// Type-only import — the runtime module (and its ~26 MB of VAD + ORT
// assets) is code-split via dynamic `import()` on first mic tap, so users
// who never record pay zero bundle cost.
import type { VoiceMode } from "../../lib/voice-mode.ts";
import type { ChromeDiopsideUIMessage, ExecutionData, GroundingData } from "../../lib/types.ts";

import { cn } from "@/lib/utils";
import { Alert, AlertDescription, AlertTitle } from "@/components/ui/alert";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Collapsible, CollapsibleContent, CollapsibleTrigger } from "@/components/ui/collapsible";
import { Input } from "@/components/ui/input";
import {
  DropdownMenu,
  DropdownMenuCheckboxItem,
  DropdownMenuContent,
  DropdownMenuLabel,
  DropdownMenuSeparator,
  DropdownMenuTrigger,
} from "@/components/ui/dropdown-menu";
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select";
import { Tooltip, TooltipContent, TooltipProvider, TooltipTrigger } from "@/components/ui/tooltip";

/**
 * Side panel UI. Built on shadcn/ui primitives over Tailwind v4; the
 * transport-level AI SDK integration lives in `lib/ws-transport.ts` so this
 * file stays framework-agnostic in spirit.
 *
 * Connection lifecycle is managed here because attaching `chrome.debugger`
 * is orthogonal to chat: the user clicks "connect" once per session, which
 * posts a control message to background; once background confirms `ready`
 * we allow `sendMessage` to run.
 */

type Status = "idle" | "connecting" | "ready" | "error";

/**
 * Where the CDP session runs.
 *   - "local":  chrome.debugger attached to the user's active tab.
 *   - "kernel": remote browser spun up on kernel.sh by the server.
 */
type Backend = "local" | "kernel";

type MicUIState =
  | "off"
  | "starting" // clicked, waiting for the VAD module/model to warm up (first tap is ~1 s)
  | "idle"
  | "hearing"
  | "transcribing"
  | "pending"
  | "paused";

const BACKEND_STORAGE_KEY = "chromeDiopside.backend";
const LOCK_STORAGE_KEY = "chromeDiopside.voiceLock";
const TRANSLATE_STORAGE_KEY = "chromeDiopside.voiceTranslate";

type ControlMessage = {
  type: string;
  msgId?: string;
  message?: string;
  target?: string;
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
    if (liveViewTabId !== null) {
      try {
        await browser.tabs.update(liveViewTabId, { active: true });
        return;
      } catch {
        // Tab closed — fall through to a fresh tab below.
      }
    }
    const tab = await browser.tabs.create({ url: liveViewUrl, active: true });
    if (tab.id !== undefined) setLiveViewTabId(tab.id);
  };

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

  /**
   * Paint a voice-transcription caption on the user's active local tab via
   * the background's `chrome.scripting.executeScript` injector. Unified for
   * both backends — kernel automation doesn't touch local tabs, but the
   * caption still surfaces where the user is looking.
   */
  const flashCaption = (text: string) => {
    if (!text) return;
    try {
      conn.postMessage({ kind: "caption", text });
    } catch {
      // Port disconnected — cosmetic, ignore.
    }
  };

  const {
    messages,
    sendMessage,
    status: chatStatus,
    error,
  } = useChat<ChromeDiopsideUIMessage>({ transport });

  // ── Mic (unified, VAD-gated) ─────────────────────────────────────────
  // One button. Two modes, both gated by Silero VAD (lazy-loaded so
  // non-mic users pay zero bundle cost):
  //
  //   Unlocked (tap-to-talk): VAD boundary-detects silence after the
  //     first utterance, transcribes, fills the input, tears down the
  //     VAD. User edits / hits send manually.
  //
  //   Locked (always-on): VAD stays open across utterances, each one
  //     transcribes, a 1 s cancelable grace window auto-submits. Pauses
  //     while the assistant streams or while the user is typing.
  //
  // Lock state persists across panel reloads via `browser.storage.local`.
  const [micState, setMicState] = useState<MicUIState>("off");
  const [micError, setMicError] = useState<string | null>(null);
  const [locked, setLocked] = useState(false);
  // When true, Whisper runs with task="translate": any source language
  // collapses to English on the wire. Lets non-English speakers drive the
  // English-only fine-tune. Applies to the NEXT mic session — toggling
  // mid-session doesn't rebuild the active VoiceMode.
  const [translate, setTranslate] = useState(false);
  const vmRef = useRef<VoiceMode | null>(null);
  const [vmListening, setVmListening] = useState(false);
  const [vmTranscribing, setVmTranscribing] = useState(false);
  const [vmPending, setVmPending] = useState(false);
  // True between the click and the moment the VAD is running. First-tap
  // warm-up can take ~1 s (dynamic import + Silero + audio worklet); without
  // this flag the button looks unresponsive and users double-tap.
  const [micStarting, setMicStarting] = useState(false);

  useEffect(() => {
    void browser.storage.local.get(LOCK_STORAGE_KEY).then((r) => {
      const v = (r as Record<string, unknown>)[LOCK_STORAGE_KEY];
      if (typeof v === "boolean") setLocked(v);
    });
    void browser.storage.local.get(TRANSLATE_STORAGE_KEY).then((r) => {
      const v = (r as Record<string, unknown>)[TRANSLATE_STORAGE_KEY];
      if (typeof v === "boolean") setTranslate(v);
    });
  }, []);

  const _toggleTranslate = () => {
    setTranslate((prev) => {
      const next = !prev;
      void browser.storage.local.set({ [TRANSLATE_STORAGE_KEY]: next });
      return next;
    });
  };

  /**
   * Toggle always-on voice mode. Flipping the lock IS the activation —
   * turning it on starts the persistent VAD session immediately, turning
   * it off tears down whatever session (persistent or one-shot) is
   * running. Expectation: if the lock looks on, voice mode IS on.
   */
  const toggleLock = async () => {
    const next = !locked;
    setLocked(next);
    void browser.storage.local.set({ [LOCK_STORAGE_KEY]: next });
    if (vmRef.current) await stopMic();
    if (next) void startMic(true);
  };

  const openPermissionTab = () => {
    void browser.tabs.create({ url: browser.runtime.getURL("/permission.html") });
  };

  const startMic = async (persistent: boolean = locked) => {
    if (vmRef.current || micStarting) return;
    setMicError(null);
    setMicStarting(true);
    try {
      const { VoiceMode: VoiceModeCtor } = await import("../../lib/voice-mode.ts");
      if (vmRef.current) {
        setMicStarting(false);
        return;
      }
      const vm = new VoiceModeCtor(
        voice,
        {
          onListeningChange: setVmListening,
          onTranscribingChange: setVmTranscribing,
          onPendingSubmit: (txt) => {
            setVmPending(true);
            // Locked mode: flash the transcript on the user's active tab
            // during the 1 s grace so they can see what was heard and tap
            // to cancel before auto-submit fires.
            flashCaption(txt);
          },
          onSubmit: (txt) => {
            setVmPending(false);
            if (persistent) {
              void sendMessage({ text: txt });
            } else {
              // One-shot: onPendingSubmit doesn't fire (autoSubmit=false),
              // so this is the first time we see the transcript — paint it.
              flashCaption(txt);
              setText((prev) => (prev ? `${prev} ${txt}` : txt));
              vmRef.current = null;
              setVmListening(false);
              setVmTranscribing(false);
            }
          },
          onError: (msg) => {
            setMicError(msg);
            void stopMic();
          },
        },
        {
          oneShot: !persistent,
          autoSubmit: persistent,
          task: translate ? "translate" : "transcribe",
        },
      );
      vmRef.current = vm;
      const assetBase = browser.runtime.getURL(
        "/vad/" as unknown as Parameters<typeof browser.runtime.getURL>[0],
      );
      await vm.start(assetBase);
      setMicStarting(false);
    } catch (err) {
      if (err instanceof DOMException && err.name === "NotAllowedError") {
        setMicError("Microphone permission needed. Opening permission page…");
        openPermissionTab();
      } else {
        setMicError(`Mic failed: ${err instanceof Error ? err.message : String(err)}`);
      }
      const existing = vmRef.current;
      vmRef.current = null;
      void existing?.destroy();
      setMicStarting(false);
    }
  };

  const stopMic = async () => {
    const vm = vmRef.current;
    if (!vm) return;
    vmRef.current = null;
    await vm.destroy();
    setVmListening(false);
    setVmTranscribing(false);
    setVmPending(false);
  };

  const toggleMic = () => {
    // Locked mode: tap during 1 s grace cancels pending submit without
    // tearing down the VAD. One-shot has no grace.
    if (vmPending && vmRef.current) {
      vmRef.current.cancelPendingSubmit();
      setVmPending(false);
      return;
    }
    if (!vmRef.current) void startMic();
    else void stopMic();
  };

  useEffect(() => {
    const offMsg = conn.onMessage((raw: unknown) => {
      const m = raw as ControlMessage;
      // Out-of-band control messages (no msgId): connection lifecycle.
      if (m.msgId) return;
      if (m.type === "ready") {
        setStatus("ready");
        setAttachError(null);
        setLiveViewUrl(typeof m.liveViewUrl === "string" ? m.liveViewUrl : null);
      } else if (m.type === "error") {
        setStatus("error");
        setAttachError(typeof m.message === "string" ? m.message : "unknown error");
        setLiveViewUrl(null);
      }
    });
    const offDisc = conn.onDisconnect(() => {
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

  // Pause locked voice mode while the assistant is streaming or the user
  // is typing. One-shot doesn't pause — it's user-initiated and short.
  const vmInFlight = chatStatus === "submitted" || chatStatus === "streaming";
  const vmShouldPause = locked && (vmInFlight || text.length > 0);
  useEffect(() => {
    const vm = vmRef.current;
    if (!vm) return;
    if (vmShouldPause) vm.pause();
    else vm.resume();
  }, [vmShouldPause]);

  useEffect(() => {
    if (micStarting && !vmRef.current) {
      setMicState("starting");
      return;
    }
    if (!vmRef.current) {
      setMicState("off");
      return;
    }
    if (vmShouldPause) setMicState("paused");
    else if (vmPending) setMicState("pending");
    else if (vmTranscribing) setMicState("transcribing");
    else if (vmListening) setMicState("hearing");
    else setMicState("idle");
  }, [micStarting, vmShouldPause, vmPending, vmTranscribing, vmListening]);

  useEffect(() => {
    return () => {
      const vm = vmRef.current;
      vmRef.current = null;
      void vm?.destroy();
    };
  }, []);

  const connect = () => {
    if (status === "connecting" || status === "ready") return;
    if (conn.isDisconnected) conn.reconnect();
    setStatus("connecting");
    setAttachError(null);
    setLiveViewUrl(null);
    try {
      conn.postMessage({
        kind: "connect",
        backend,
        kernelOptions: backend === "kernel" ? { timeoutSeconds: 600, stealth: true } : undefined,
      });
    } catch (err) {
      setStatus("error");
      setAttachError(
        `could not reach background: ${err instanceof Error ? err.message : String(err)}`,
      );
    }
  };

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
    <TooltipProvider delayDuration={250}>
      <div className="flex h-full flex-col bg-background text-foreground">
        <header className="flex items-center justify-end gap-2 border-b border-border px-3 py-2">
          {canConnect && (
            <Select value={backend} onValueChange={(v) => chooseBackend(v as Backend)}>
              <SelectTrigger size="sm" className="h-7 text-xs">
                <SelectValue />
              </SelectTrigger>
              <SelectContent>
                <SelectItem value="local">local tab</SelectItem>
                <SelectItem value="kernel">kernel.sh</SelectItem>
              </SelectContent>
            </Select>
          )}
          <StatusBadge status={status} chat={chatStatus} />
          {canConnect && (
            <Button type="button" size="sm" onClick={connect}>
              {status === "error" ? "reconnect" : "connect"}
            </Button>
          )}
          {canDisconnect && (
            <Button type="button" size="sm" variant="outline" onClick={disconnect}>
              disconnect
            </Button>
          )}
        </header>

        {liveViewUrl && (
          <div className="flex items-center justify-between gap-2 border-b border-border bg-muted/30 px-3 py-1.5 text-xs text-muted-foreground">
            <span>kernel.sh live view ready</span>
            <Button type="button" size="xs" variant="outline" onClick={() => void openLiveView()}>
              <ExternalLink /> open
            </Button>
          </div>
        )}

        <div ref={logRef} className="flex-1 space-y-2 overflow-y-auto px-3 py-3">
          {messages.length === 0 && !attachError && (
            <div className="py-12 text-center text-sm italic text-muted-foreground">
              {emptyHint(status, backend)}
            </div>
          )}
          {messages.map((m) => (
            <MessageBlock key={m.id} message={m} />
          ))}
          {inFlight && (
            <div className="flex items-center gap-2 text-xs text-muted-foreground">
              <span className="inline-block size-1.5 animate-pulse rounded-full bg-muted-foreground" />
              working…
            </div>
          )}
          {attachError && (
            <Alert variant="destructive">
              <AlertTitle>connection error</AlertTitle>
              <AlertDescription>{attachError}</AlertDescription>
            </Alert>
          )}
          {error && (
            <Alert variant="destructive">
              <AlertTitle>error</AlertTitle>
              <AlertDescription>{error.message}</AlertDescription>
            </Alert>
          )}
        </div>

        {micError && (
          <div className="px-3 pb-2">
            <Alert variant="destructive">
              <AlertTitle>mic</AlertTitle>
              <AlertDescription>{micError}</AlertDescription>
            </Alert>
          </div>
        )}

        <form
          onSubmit={onSubmit}
          className="flex items-center gap-2 border-t border-border px-3 py-2"
        >
          <div className="flex items-stretch">
            <Tooltip>
              <TooltipTrigger asChild>
                <Button
                  type="button"
                  size="icon-sm"
                  variant="outline"
                  onClick={toggleMic}
                  disabled={
                    status !== "ready" || micState === "transcribing" || micState === "starting"
                  }
                  className={cn("rounded-r-none border-r-0", micStateClass(micState))}
                  aria-label={micButtonLabel(micState, locked)}
                >
                  {micStateIcon(micState)}
                </Button>
              </TooltipTrigger>
              <TooltipContent side="top">{micButtonLabel(micState, locked)}</TooltipContent>
            </Tooltip>
            <DropdownMenu>
              <DropdownMenuTrigger asChild>
                <Button
                  type="button"
                  size="icon-xs"
                  variant="outline"
                  disabled={status !== "ready"}
                  className="h-8 rounded-l-none px-1"
                  aria-label="Voice input settings"
                >
                  <ChevronDown />
                </Button>
              </DropdownMenuTrigger>
              <DropdownMenuContent align="start" side="top" className="w-56">
                <DropdownMenuLabel>Voice input</DropdownMenuLabel>
                <DropdownMenuSeparator />
                <DropdownMenuCheckboxItem
                  checked={locked}
                  onCheckedChange={toggleLock}
                  onSelect={(e) => e.preventDefault()}
                >
                  <Lock />
                  Always-on (auto-submit)
                </DropdownMenuCheckboxItem>
                {/*
                 * Translate-to-English checkbox is hidden while we decide
                 * whether to expose the multilingual workflow. State +
                 * plumbing (VoiceMode task, server route, storage key)
                 * still live so re-enabling is purely a JSX change.
                 */}
              </DropdownMenuContent>
            </DropdownMenu>
          </div>
          <Input
            value={text}
            onChange={(e) => setText(e.target.value)}
            placeholder="e.g. click the login button"
            disabled={status !== "ready"}
            autoFocus
            className="h-9"
          />
          <Button type="submit" size="sm" disabled={sendDisabled}>
            {inFlight ? "…" : <Send />}
          </Button>
        </form>
      </div>
    </TooltipProvider>
  );
}

// ── Message block ───────────────────────────────────────────────────────

function MessageBlock({ message }: { message: ChromeDiopsideUIMessage }) {
  if (message.role === "user") {
    const text = message.parts
      .filter((p): p is { type: "text"; text: string } => p.type === "text")
      .map((p) => p.text)
      .join("");
    return (
      <div className="border-l-2 border-[var(--accent-user)] pl-2 text-sm">
        <div className="mb-0.5 text-[10px] font-medium uppercase tracking-wider text-muted-foreground">
          you
        </div>
        <div className="whitespace-pre-wrap break-words">{text}</div>
      </div>
    );
  }
  return (
    <>
      {message.parts.map((part, i) => {
        switch (part.type) {
          case "data-prediction":
            return (
              <TraceEntry
                key={`${message.id}-${i}`}
                label="prediction"
                accent="var(--accent-prediction)"
                summary={summarizeCall(part.data.tool, part.data.arguments)}
                meta={`${part.data.latencyMs}ms`}
                payload={{ tool: part.data.tool, arguments: part.data.arguments }}
              />
            );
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

function GroundingEntry({ data }: { data: GroundingData }) {
  if (!data.grounded) {
    return (
      <div className="border-l-2 border-[var(--accent-grounding)] pl-2 opacity-70">
        <div className="text-[10px] font-medium uppercase tracking-wider text-muted-foreground">
          grounding{" "}
          <span className="font-normal normal-case tracking-normal text-muted-foreground/75">
            passthrough — {data.reason ?? "n/a"}
          </span>
        </div>
      </div>
    );
  }
  return (
    <TraceEntry
      label="grounding"
      accent="var(--accent-grounding)"
      summary={summarizeCall(data.tool, data.arguments)}
      meta="rewritten"
      payload={{ tool: data.tool, arguments: data.arguments }}
    />
  );
}

function ExecutionEntry({ data }: { data: ExecutionData }) {
  const accent = data.ok ? "var(--accent-execution)" : "var(--destructive)";
  return (
    <TraceEntry
      label="execution"
      accent={accent}
      summary={data.ok ? summarizeResult(data.result) : (data.error ?? "failed")}
      meta={`${data.ok ? "ok" : "failed"} · ${data.latencyMs}ms`}
      payload={data.ok ? { result: data.result } : { error: data.error }}
    />
  );
}

function TraceEntry({
  label,
  accent,
  summary,
  meta,
  payload,
}: {
  label: string;
  accent: string;
  summary: string;
  meta?: string;
  payload: unknown;
}) {
  const [open, setOpen] = useState(false);
  return (
    <Collapsible open={open} onOpenChange={setOpen}>
      <div className="border-l-2 pl-2" style={{ borderColor: accent }}>
        <CollapsibleTrigger className="flex w-full items-baseline gap-2 text-left">
          <span className="flex shrink-0 items-baseline gap-1.5 text-[10px] font-medium uppercase tracking-wider text-muted-foreground">
            {label}
            {meta && (
              <span className="font-normal normal-case tracking-normal text-muted-foreground/75">
                {meta}
              </span>
            )}
          </span>
          <span className="flex-1 truncate font-mono text-xs text-muted-foreground">{summary}</span>
          <ChevronRight
            className={cn(
              "size-3 shrink-0 text-muted-foreground transition-transform",
              open && "rotate-90",
            )}
          />
        </CollapsibleTrigger>
        <CollapsibleContent>
          <pre className="mt-1 whitespace-pre-wrap break-words font-mono text-xs text-foreground/80">
            {JSON.stringify(payload, null, 2)}
          </pre>
        </CollapsibleContent>
      </div>
    </Collapsible>
  );
}

// ── Status / helpers ────────────────────────────────────────────────────

function StatusBadge({ status, chat }: { status: Status; chat: string }) {
  const label = statusLabel(status, chat);
  const variant: "default" | "secondary" | "outline" | "destructive" =
    status === "error" ? "destructive" : status === "ready" ? "default" : "secondary";
  return (
    <Badge variant={variant} className="h-6 text-[10px] font-medium uppercase tracking-wider">
      {label}
    </Badge>
  );
}

function statusLabel(s: Status, chat: string): string {
  if (s === "ready" && (chat === "submitted" || chat === "streaming")) return "working";
  switch (s) {
    case "connecting":
      return "connecting";
    case "ready":
      return "ready";
    case "error":
      return "error";
    default:
      return "idle";
  }
}

function emptyHint(status: Status, backend: Backend): string {
  if (status === "idle")
    return backend === "kernel"
      ? "Click connect to spin up a remote kernel.sh browser."
      : "Click connect to attach the debugger to the active tab.";
  if (status === "connecting")
    return backend === "kernel" ? "Creating kernel.sh session…" : "Connecting…";
  return backend === "kernel"
    ? "Type an instruction below to try it on the remote browser."
    : "Type an instruction below to try it on the current tab.";
}

function micButtonLabel(s: MicUIState, locked: boolean): string {
  switch (s) {
    case "off":
      return locked ? "Start voice mode (auto-submits)" : "Tap to talk";
    case "starting":
      return "Warming up mic…";
    case "idle":
      return locked ? "Listening — speak to dictate" : "Listening — speak, then pause";
    case "hearing":
      return "Hearing speech…";
    case "transcribing":
      return "Transcribing…";
    case "pending":
      return "Tap to cancel auto-send";
    case "paused":
      return "Paused (finish typing / wait for reply)";
  }
}

function micStateClass(s: MicUIState): string {
  switch (s) {
    case "starting":
      return "text-muted-foreground";
    case "idle":
      return "border-emerald-500/60 text-emerald-500 animate-pulse";
    case "hearing":
      return "border-red-500/60 bg-red-500/10 text-red-500 animate-pulse";
    case "transcribing":
      return "text-muted-foreground";
    case "pending":
      return "border-amber-500/60 bg-amber-500/10 text-amber-500 animate-pulse";
    case "paused":
      return "opacity-50";
    default:
      return "";
  }
}

function micStateIcon(s: MicUIState) {
  if (s === "starting") return <Loader2 className="animate-spin" />;
  if (s === "transcribing") return <span className="text-xs">…</span>;
  if (s === "pending") return <span className="text-xs">↩</span>;
  return <Mic />;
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

export default App;

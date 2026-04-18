import { useChat } from "@ai-sdk/react";
import { useEffect, useRef, useState } from "react";
import type { Browser } from "wxt/browser";

import { WsChatTransport } from "../../lib/ws-transport.ts";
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

type ControlMessage = {
  type: string;
  msgId?: string;
  message?: string;
  [key: string]: unknown;
};

function App() {
  const [text, setText] = useState("");
  const [status, setStatus] = useState<Status>("idle");
  const [attachError, setAttachError] = useState<string | null>(null);
  const logRef = useRef<HTMLDivElement | null>(null);

  // Port + transport are created once and stable across renders.
  const [port] = useState<Browser.runtime.Port>(() =>
    browser.runtime.connect({ name: "cdp-diopside" }),
  );
  const [transport] = useState(() => new WsChatTransport(port));

  const {
    messages,
    sendMessage,
    status: chatStatus,
    error,
  } = useChat<ChromeDiopsideUIMessage>({ transport });

  useEffect(() => {
    const onControl = (raw: unknown) => {
      const m = raw as ControlMessage;
      // Out-of-band control messages (no msgId): connection lifecycle.
      // Per-turn messages (msgId present) are the transport's concern.
      if (m.msgId) return;
      if (m.type === "ready") {
        setStatus("ready");
        setAttachError(null);
      } else if (m.type === "error") {
        setStatus("error");
        setAttachError(
          typeof m.message === "string" ? m.message : "unknown error",
        );
      }
    };
    port.onMessage.addListener(onControl);
    return () => {
      port.onMessage.removeListener(onControl);
      port.disconnect();
    };
  }, [port]);

  useEffect(() => {
    logRef.current?.scrollTo({ top: logRef.current.scrollHeight });
  }, [messages, chatStatus]);

  const connect = () => {
    if (status === "connecting" || status === "ready") return;
    setStatus("connecting");
    setAttachError(null);
    port.postMessage({ kind: "connect" });
  };

  const onSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    const t = text.trim();
    if (
      !t ||
      status !== "ready" ||
      chatStatus === "streaming" ||
      chatStatus === "submitted"
    )
      return;
    void sendMessage({ text: t });
    setText("");
  };

  const canConnect = status === "idle" || status === "error";
  const inFlight = chatStatus === "submitted" || chatStatus === "streaming";
  const sendDisabled = status !== "ready" || !text.trim() || inFlight;

  return (
    <div className="root">
      <header>
        <h1>Chrome Diopside</h1>
        <div className="header-right">
          <span className={`status status-${status}`}>
            {statusLabel(status, chatStatus)}
          </span>
          {canConnect && (
            <button type="button" className="connect" onClick={connect}>
              {status === "error" ? "reconnect" : "connect"}
            </button>
          )}
        </div>
      </header>

      <div ref={logRef} className="log">
        {messages.length === 0 && !attachError && (
          <div className="empty">
            {status === "idle"
              ? "Click connect to attach the debugger to the active tab."
              : status === "connecting"
                ? "Connecting…"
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

      <form onSubmit={onSubmit} className="input">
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
            return (
              <PredictionEntry key={`${message.id}-${i}`} data={part.data} />
            );
          case "data-grounding":
            return (
              <GroundingEntry key={`${message.id}-${i}`} data={part.data} />
            );
          case "data-execution":
            return (
              <ExecutionEntry key={`${message.id}-${i}`} data={part.data} />
            );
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
      <div className="entry-label">
        prediction <span className="entry-meta">{data.latencyMs}ms</span>
      </div>
      <pre className="entry-body">
        {JSON.stringify(
          { tool: data.tool, arguments: data.arguments },
          null,
          2,
        )}
      </pre>
    </div>
  );
}

function GroundingEntry({ data }: { data: GroundingData }) {
  return (
    <div className="entry entry-grounding">
      <div className="entry-label">
        grounding{" "}
        <span className="entry-meta">
          {data.grounded
            ? "rewritten"
            : `passthrough — ${data.reason ?? "n/a"}`}
        </span>
      </div>
      <pre className="entry-body">
        {JSON.stringify(
          { tool: data.tool, arguments: data.arguments },
          null,
          2,
        )}
      </pre>
    </div>
  );
}

function ExecutionEntry({ data }: { data: ExecutionData }) {
  return (
    <div className={`entry entry-execution${data.ok ? "" : " entry-error"}`}>
      <div className="entry-label">
        execution{" "}
        <span className="entry-meta">
          {data.ok ? "ok" : "failed"} · {data.latencyMs}ms
        </span>
      </div>
      <pre className="entry-body">
        {JSON.stringify(data.ok ? data.result : { error: data.error }, null, 2)}
      </pre>
    </div>
  );
}

function statusLabel(s: Status, chat: string): string {
  if (s === "ready" && (chat === "submitted" || chat === "streaming"))
    return "working…";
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

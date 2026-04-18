import { useEffect, useRef, useState } from "react";
import type { Browser } from "wxt/browser";

/**
 * Side panel UI. User types a natural-language instruction; server returns
 * streamed prediction/grounding/execution messages over a chrome.runtime
 * port (forwarded by the background script). Plain React state — this
 * message shape doesn't fit useChat's conversation model cleanly.
 *
 * Connecting to the browser is an explicit user action (the "Connect" button)
 * rather than an auto-connect on mount. Attaching `chrome.debugger` shows
 * Chrome's "started debugging this browser" banner, so we want it tied to an
 * explicit click, not a side panel open.
 */

type LogEntry =
  | { kind: "user"; text: string }
  | { kind: "server"; msg: ServerMessage };

type ServerMessage = {
  type: string;
  [key: string]: unknown;
};

type Status = "idle" | "connecting" | "ready" | "error";

function App() {
  const [text, setText] = useState("");
  const [log, setLog] = useState<LogEntry[]>([]);
  const [status, setStatus] = useState<Status>("idle");
  const portRef = useRef<Browser.runtime.Port | null>(null);
  const logRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    const port = browser.runtime.connect({ name: "cdp-diopside" });
    portRef.current = port;

    port.onMessage.addListener((msg: ServerMessage) => {
      setLog((prev) => [...prev, { kind: "server", msg }]);
      if (msg.type === "ready") setStatus("ready");
      if (msg.type === "error") setStatus("error");
    });

    return () => port.disconnect();
  }, []);

  useEffect(() => {
    logRef.current?.scrollTo({ top: logRef.current.scrollHeight });
  }, [log]);

  const connect = () => {
    if (status === "connecting" || status === "ready") return;
    setStatus("connecting");
    portRef.current?.postMessage({ kind: "connect" });
  };

  const send = (e: React.FormEvent) => {
    e.preventDefault();
    const t = text.trim();
    if (!t || status !== "ready") return;
    setLog((prev) => [...prev, { kind: "user", text: t }]);
    portRef.current?.postMessage({ kind: "user-text", text: t });
    setText("");
  };

  const canConnect = status === "idle" || status === "error";

  return (
    <div className="root">
      <header>
        <h1>Chrome Diopside</h1>
        <div className="header-right">
          <span className={`status status-${status}`}>
            {statusLabel(status)}
          </span>
          {canConnect && (
            <button type="button" className="connect" onClick={connect}>
              {status === "error" ? "reconnect" : "connect"}
            </button>
          )}
        </div>
      </header>

      <div ref={logRef} className="log">
        {log.length === 0 && (
          <div className="empty">
            {status === "idle"
              ? "Click connect to attach the debugger to the active tab."
              : status === "connecting"
                ? "Connecting…"
                : "Type an instruction below to try it on the current tab."}
          </div>
        )}
        {log.map((entry, i) => (
          <Entry key={i} entry={entry} />
        ))}
      </div>

      <form onSubmit={send} className="input">
        <input
          value={text}
          onChange={(e) => setText(e.target.value)}
          placeholder="e.g. click the login button"
          disabled={status !== "ready"}
          autoFocus
        />
        <button type="submit" disabled={status !== "ready" || !text.trim()}>
          send
        </button>
      </form>
    </div>
  );
}

function Entry({ entry }: { entry: LogEntry }) {
  if (entry.kind === "user") {
    return (
      <div className="entry entry-user">
        <div className="entry-label">you</div>
        <div className="entry-body">{entry.text}</div>
      </div>
    );
  }
  const { type } = entry.msg;
  return (
    <div className={`entry entry-server entry-${type}`}>
      <div className="entry-label">{type}</div>
      <pre className="entry-body">{JSON.stringify(entry.msg, null, 2)}</pre>
    </div>
  );
}

function statusLabel(s: Status): string {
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

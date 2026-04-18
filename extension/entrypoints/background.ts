/**
 * Background service worker: WS ↔ browser.debugger bridge.
 *
 * Responsibilities:
 *   1. Open the side panel when the user clicks the extension action.
 *   2. Accept a long-lived `browser.runtime.Port` from the side panel; use it
 *      for control messages and to forward server messages back to the UI.
 *   3. On "connect" from side panel (user-initiated button click):
 *        - attach browser.debugger to the active tab (CDP 1.3)
 *        - open WS to the server, send {type: "init", target: "proxy"}
 *   4. On incoming WS messages:
 *        - type "cdp-call": invoke browser.debugger.sendCommand, send back
 *          {type: "cdp-response", id, result|error}
 *        - everything else (ready / prediction / grounding / execution /
 *          error): forward verbatim to the side panel over the port
 *   5. On "user-text" from side panel: forward to server over WS.
 *   6. On port disconnect: detach debugger, close WS. All state is per-port.
 *
 * The side panel doesn't auto-connect on mount — it waits for an explicit
 * button click. That keeps the `chrome.debugger` "started debugging this
 * browser" banner tied to explicit user consent, and also avoids the
 * StrictMode / reload double-mount race onto the same tab.
 */

import type { Browser } from "wxt/browser";

const SERVER_URL = "ws://localhost:3765/ws";
const CDP_VERSION = "1.3";

/**
 * URL schemes that `chrome.debugger.attach` refuses. When the active tab
 * points at one of these, we open `start.html` in a new tab and attach there
 * instead. (`chrome-extension://` — used for start.html itself — is allowed.)
 */
const RESTRICTED_URL_PREFIXES = [
  "chrome://",
  "chrome-untrusted://",
  "chromewebdata:",
  "devtools://",
  "view-source:chrome://",
  "edge://",
];

function isRestrictedUrl(url: string | undefined): boolean {
  if (!url) return true;
  return RESTRICTED_URL_PREFIXES.some((p) => url.startsWith(p));
}

export default defineBackground(() => {
  browser.sidePanel
    .setPanelBehavior({ openPanelOnActionClick: true })
    .catch((err: unknown) => console.error("setPanelBehavior failed:", err));

  browser.runtime.onConnect.addListener((port) => {
    if (port.name !== "cdp-diopside") return;
    const session = new Session(port);
    port.onDisconnect.addListener(() => session.dispose());
    port.onMessage.addListener((msg) => session.handlePanelMessage(msg as PanelMessage));
  });
});

interface PanelMessage {
  kind: "connect" | "user-text";
  text?: string;
  msgId?: string;
}

interface ServerMessage {
  type: string;
  id?: number;
  method?: string;
  params?: Record<string, unknown>;
  [key: string]: unknown;
}

class Session {
  private ws: WebSocket | null = null;
  private debuggerTabId: number | null = null;
  private attached = false;
  private disposed = false;

  constructor(private readonly port: Browser.runtime.Port) {}

  handlePanelMessage(msg: PanelMessage): void {
    if (msg.kind === "connect") {
      void this.connect();
    } else if (msg.kind === "user-text" && msg.text) {
      this.ws?.send(JSON.stringify({ type: "user-text", text: msg.text, msgId: msg.msgId }));
    }
  }

  private async connect(): Promise<void> {
    if (this.ws || this.disposed) return;

    const [active] = await browser.tabs.query({
      active: true,
      currentWindow: true,
    });
    if (this.disposed) return;
    if (!active?.id) {
      this.postToPanel({ type: "error", message: "no active tab" });
      return;
    }

    let tabId = active.id;
    if (isRestrictedUrl(active.url)) {
      try {
        const fallback = await browser.tabs.create({
          url: browser.runtime.getURL("/start.html"),
          active: true,
        });
        if (this.disposed) return;
        if (!fallback.id) throw new Error("new tab has no id");
        tabId = fallback.id;
      } catch (err) {
        this.postToPanel({
          type: "error",
          message: `current tab (${active.url ?? "unknown"}) is not debuggable, and opening a fallback tab failed: ${errMsg(err)}`,
        });
        return;
      }
    }

    this.debuggerTabId = tabId;

    try {
      await browser.debugger.attach({ tabId }, CDP_VERSION);
      this.attached = true;
    } catch (err) {
      this.postToPanel({
        type: "error",
        message: `debugger attach failed: ${errMsg(err)}`,
      });
      return;
    }

    if (this.disposed) {
      // dispose() fired while attach was in flight — tear down now.
      this.detachIfAttached();
      return;
    }

    try {
      this.ws = new WebSocket(SERVER_URL);
    } catch (err) {
      this.postToPanel({
        type: "error",
        message: `WebSocket init failed: ${errMsg(err)}`,
      });
      this.detachIfAttached();
      return;
    }

    this.ws.addEventListener("open", () => {
      this.ws?.send(JSON.stringify({ type: "init", target: "proxy" }));
    });
    this.ws.addEventListener("message", (ev) => {
      void this.handleServerMessage(ev);
    });
    this.ws.addEventListener("close", () => {
      this.postToPanel({ type: "error", message: "server connection closed" });
      this.ws = null;
    });
    this.ws.addEventListener("error", () => {
      this.postToPanel({
        type: "error",
        message: `cannot connect to ${SERVER_URL} — is \`bun run serve\` running?`,
      });
    });
  }

  private async handleServerMessage(ev: MessageEvent): Promise<void> {
    let msg: ServerMessage;
    try {
      msg = JSON.parse(String(ev.data)) as ServerMessage;
    } catch {
      return;
    }

    if (msg.type === "cdp-call" && typeof msg.id === "number" && msg.method) {
      try {
        const result = await this.runCdp(msg.method, msg.params ?? {});
        this.ws?.send(JSON.stringify({ type: "cdp-response", id: msg.id, result }));
      } catch (err) {
        this.ws?.send(
          JSON.stringify({
            type: "cdp-response",
            id: msg.id,
            error: errMsg(err),
          }),
        );
      }
      return;
    }

    // Not a cdp-call — forward verbatim to the side panel UI.
    this.postToPanel(msg);
  }

  private async runCdp(method: string, params: Record<string, unknown>): Promise<unknown> {
    const tabId = this.debuggerTabId;
    if (tabId === null) throw new Error("debugger not attached");
    return browser.debugger.sendCommand({ tabId }, method, params);
  }

  private postToPanel(msg: Record<string, unknown>): void {
    try {
      this.port.postMessage(msg);
    } catch {
      // Port disconnected — dispose will clean up.
    }
  }

  dispose(): void {
    if (this.disposed) return;
    this.disposed = true;
    if (this.ws) {
      this.ws.close();
      this.ws = null;
    }
    this.detachIfAttached();
  }

  private detachIfAttached(): void {
    const tabId = this.debuggerTabId;
    this.debuggerTabId = null;
    if (!this.attached || tabId === null) return;
    this.attached = false;
    browser.debugger.detach({ tabId }).catch(() => {});
  }
}

function errMsg(err: unknown): string {
  return err instanceof Error ? err.message : String(err);
}

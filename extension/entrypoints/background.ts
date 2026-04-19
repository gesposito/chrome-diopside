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
 *   5. On "user-text" from side panel: resolve the currently active tab
 *      (attach if we haven't already), pin it as the turn's target tab,
 *      then forward the user-text to the server. Every CDP call that
 *      follows until the next user-text goes to that pinned tab. This lets
 *      the user switch tabs between prompts without the side panel
 *      operating on a stale tab, while keeping a single turn consistent
 *      (AX tree fetch + click dispatch both land on the same tab).
 *   6. On port disconnect: detach from every tab we attached to, close WS.
 *   7. On external `chrome.debugger.onDetach` (tab closed, user dismissed
 *      the debugger banner, or Chrome timed out): drop the tab from our
 *      attached set and surface an error to the side panel when the
 *      detached tab was the current turn target.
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
  private readonly attachedTabs = new Set<number>();
  /**
   * Pinned target for the current turn. Set at the start of each
   * `user-text` turn so every subsequent CDP call (AX tree, getBoxModel,
   * dispatchMouseEvent) operates on the same tab even if the user switches
   * mid-turn. Cleared on dispose.
   */
  private currentTabId: number | null = null;
  private disposed = false;
  private readonly onDetachListener: (source: { tabId?: number }, reason: string) => void;

  constructor(private readonly port: Browser.runtime.Port) {
    this.onDetachListener = (source, reason) => this.onExternalDetach(source, reason);
    browser.debugger.onDetach.addListener(this.onDetachListener);
  }

  handlePanelMessage(msg: PanelMessage): void {
    if (msg.kind === "connect") {
      void this.connect();
    } else if (msg.kind === "user-text" && msg.text) {
      void this.handleUserText(msg.text, msg.msgId);
    }
  }

  // ── Lifecycle ────────────────────────────────────────────────────────────

  private async connect(): Promise<void> {
    if (this.ws || this.disposed) return;

    const tabId = await this.resolveAndAttachActiveTab();
    if (tabId === null || this.disposed) return;
    this.currentTabId = tabId;

    try {
      this.ws = new WebSocket(SERVER_URL);
    } catch (err) {
      this.postToPanel({
        type: "error",
        message: `WebSocket init failed: ${errMsg(err)}`,
      });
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

  /**
   * Start-of-turn handler. Re-resolves the current active tab (so the user
   * can switch tabs between prompts), attaches debugger if needed, pins the
   * tab for the turn, then forwards user-text to the server.
   */
  private async handleUserText(text: string, msgId: string | undefined): Promise<void> {
    if (!this.ws) {
      this.postToPanel({
        type: "error",
        message: "not connected — click connect first",
      });
      return;
    }

    const tabId = await this.resolveAndAttachActiveTab();
    if (tabId === null || this.disposed) return;
    this.currentTabId = tabId;

    this.ws.send(JSON.stringify({ type: "user-text", text, msgId }));
  }

  /**
   * Find the active tab, fall back to `start.html` if it's a restricted
   * scheme (unless we already have some debuggable tab from a prior turn —
   * in that case we prefer to keep operating on the last-known tab over
   * silently opening a new one). Attaches if not already in `attachedTabs`.
   *
   * Returns the tabId to use for this turn, or `null` after posting an
   * error if nothing is reachable.
   */
  private async resolveAndAttachActiveTab(): Promise<number | null> {
    const [active] = await browser.tabs.query({
      active: true,
      currentWindow: true,
    });
    if (this.disposed) return null;
    if (!active?.id) {
      this.postToPanel({ type: "error", message: "no active tab" });
      return null;
    }

    let tabId = active.id;
    if (isRestrictedUrl(active.url)) {
      if (this.currentTabId !== null && this.attachedTabs.has(this.currentTabId)) {
        // The user switched to a chrome:// tab but we still have the
        // previously-attached tab to operate on. Stay on it and warn
        // rather than silently opening start.html.
        this.postToPanel({
          type: "error",
          message: `active tab (${active.url ?? "unknown"}) isn't debuggable — continuing on the previously attached tab`,
        });
        return this.currentTabId;
      }
      try {
        const fallback = await browser.tabs.create({
          url: browser.runtime.getURL("/start.html"),
          active: true,
        });
        if (this.disposed) return null;
        if (!fallback.id) throw new Error("new tab has no id");
        tabId = fallback.id;
      } catch (err) {
        this.postToPanel({
          type: "error",
          message: `active tab (${active.url ?? "unknown"}) is not debuggable, and opening a fallback tab failed: ${errMsg(err)}`,
        });
        return null;
      }
    }

    if (!this.attachedTabs.has(tabId)) {
      try {
        await browser.debugger.attach({ tabId }, CDP_VERSION);
        if (this.disposed) {
          // Dispose raced attach — immediately detach so we don't leave a
          // dangling attachment.
          browser.debugger.detach({ tabId }).catch(() => {});
          return null;
        }
        this.attachedTabs.add(tabId);
      } catch (err) {
        this.postToPanel({
          type: "error",
          message: `debugger attach failed on tab ${tabId}: ${errMsg(err)}`,
        });
        return null;
      }
    }
    return tabId;
  }

  // ── Server round-trip ────────────────────────────────────────────────────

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
    const tabId = this.currentTabId;
    if (tabId === null) throw new Error("no current tab — send user-text first");
    if (!this.attachedTabs.has(tabId)) {
      throw new Error(`tab ${tabId} was detached (closed or banner dismissed)`);
    }
    return browser.debugger.sendCommand({ tabId }, method, params);
  }

  // ── External detach (tab close, banner dismissed, Chrome timeout) ────────

  private onExternalDetach(source: { tabId?: number }, reason: string): void {
    const tabId = source.tabId;
    if (tabId === undefined) return;
    if (!this.attachedTabs.has(tabId)) return;
    this.attachedTabs.delete(tabId);
    if (tabId === this.currentTabId) {
      this.currentTabId = null;
      this.postToPanel({
        type: "error",
        message: `debugger detached from current tab (${reason})`,
      });
    }
  }

  // ── Panel plumbing + teardown ────────────────────────────────────────────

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
    browser.debugger.onDetach.removeListener(this.onDetachListener);
    if (this.ws) {
      this.ws.close();
      this.ws = null;
    }
    for (const tabId of this.attachedTabs) {
      browser.debugger.detach({ tabId }).catch(() => {});
    }
    this.attachedTabs.clear();
    this.currentTabId = null;
  }
}

function errMsg(err: unknown): string {
  return err instanceof Error ? err.message : String(err);
}

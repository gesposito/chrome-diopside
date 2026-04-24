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

/**
 * Which backend drives the CDP session for this connect. Defaults to "local"
 * for back-compat.
 *   - "local": attach chrome.debugger to the user's active tab (proxy flow).
 *   - "kernel": server mints a remote browser via kernel.sh and drives it
 *     directly over CDP; no local debugger attachment happens.
 */
type Backend = "local" | "kernel";

interface KernelConnectOptions {
  timeoutSeconds?: number;
  stealth?: boolean;
  headless?: boolean;
}

interface PanelMessage {
  kind: "connect" | "user-text" | "transcribe" | "caption";
  /** `connect` only. Defaults to "local". */
  backend?: Backend;
  /** `connect` only, kernel backend only. */
  kernelOptions?: KernelConnectOptions;
  text?: string;
  msgId?: string;
  /** For `transcribe`: request correlation id — server echoes it in the response. */
  id?: string;
  /** For `transcribe`: base64 of a Float32 mono 16 kHz PCM buffer. */
  audioBase64?: string;
  /** For `transcribe`: "translate" forces English output regardless of source language. */
  task?: "transcribe" | "translate";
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
   * mid-turn. Cleared on dispose. Always null in kernel backend — the
   * remote browser doesn't map to any local tab.
   */
  private currentTabId: number | null = null;
  /** Which server-side flow the current WS is using. */
  private backend: Backend = "local";
  private disposed = false;
  private readonly onDetachListener: (source: { tabId?: number }, reason: string) => void;

  constructor(private readonly port: Browser.runtime.Port) {
    this.onDetachListener = (source, reason) => this.onExternalDetach(source, reason);
    browser.debugger.onDetach.addListener(this.onDetachListener);
  }

  handlePanelMessage(msg: PanelMessage): void {
    if (msg.kind === "connect") {
      void this.connect(msg.backend ?? "local", msg.kernelOptions);
    } else if (msg.kind === "user-text" && msg.text) {
      void this.handleUserText(msg.text, msg.msgId);
    } else if (msg.kind === "transcribe" && msg.id && msg.audioBase64) {
      this.forwardTranscribe(msg.id, msg.audioBase64, msg.task);
    } else if (msg.kind === "caption" && msg.text) {
      void showCaption(msg.text);
    }
  }

  /**
   * Relay a transcribe request from the panel to the server. The
   * server's `transcription` / `transcription-error` reply is carried
   * back to the panel by the default forwarding path in
   * `handleServerMessage` (anything that isn't a `cdp-call` is
   * forwarded verbatim).
   */
  private forwardTranscribe(
    id: string,
    audioBase64: string,
    task: "transcribe" | "translate" | undefined,
  ): void {
    if (!this.ws) {
      this.postToPanel({
        type: "transcription-error",
        id,
        message: "not connected — click connect first",
      });
      return;
    }
    this.ws.send(JSON.stringify({ type: "transcribe", id, audioBase64, task }));
  }

  // ── Lifecycle ────────────────────────────────────────────────────────────

  private async connect(
    backend: Backend,
    kernelOptions: KernelConnectOptions | undefined,
  ): Promise<void> {
    if (this.ws || this.disposed) return;
    this.backend = backend;

    // In local mode, attach the debugger to the active tab up-front so the
    // user sees a single "Chrome is being debugged" banner at connect time
    // instead of on the first user-text. Kernel mode doesn't touch local
    // tabs — the remote browser is owned by the server.
    if (backend === "local") {
      const tabId = await this.resolveAndAttachActiveTab();
      if (tabId === null || this.disposed) return;
      this.currentTabId = tabId;
    }

    try {
      this.ws = new WebSocket(SERVER_URL);
    } catch (err) {
      this.postToPanel({
        type: "error",
        message: `WebSocket init failed: ${errMsg(err)}`,
      });
      return;
    }

    // Both `error` and `close` fire on server-down. We want a single
    // user-visible error per failure — whichever arrives first wins.
    // `error` usually carries the more actionable message ("is serve
    // running?") for the common connection-refused case, while `close`
    // is the fallback when the server dropped mid-session.
    let wsFailureReported = false;
    const reportWsFailure = (message: string) => {
      if (wsFailureReported) return;
      wsFailureReported = true;
      this.postToPanel({ type: "error", message });
    };

    this.ws.addEventListener("open", () => {
      const initMsg =
        backend === "kernel"
          ? { type: "init", target: "kernel", kernelOptions: toServerKernelOptions(kernelOptions) }
          : { type: "init", target: "proxy" };
      this.ws?.send(JSON.stringify(initMsg));
    });
    this.ws.addEventListener("message", (ev) => {
      void this.handleServerMessage(ev);
    });
    this.ws.addEventListener("close", () => {
      reportWsFailure("server connection closed");
      this.ws = null;
    });
    this.ws.addEventListener("error", () => {
      reportWsFailure(`cannot connect to ${SERVER_URL} — is \`bun run serve\` running?`);
    });
  }

  /**
   * Start-of-turn handler. In local mode, re-resolves the current active tab
   * (so the user can switch tabs between prompts) and attaches debugger if
   * needed before forwarding. In kernel mode, the remote browser has no
   * relationship with local tabs; we just pass the text through.
   */
  private async handleUserText(text: string, msgId: string | undefined): Promise<void> {
    if (!this.ws) {
      this.postToPanel({
        type: "error",
        message: "not connected — click connect first",
      });
      return;
    }

    if (this.backend === "local") {
      const tabId = await this.resolveAndAttachActiveTab();
      if (tabId === null || this.disposed) return;
      this.currentTabId = tabId;
    }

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
        // Auto-attach + promote the newly-created tab so that subsequent
        // turns operate on it (e.g., "open a new tab" → "navigate to github"
        // should navigate the NEW tab, not the one the Target.createTarget
        // call ran on). See `autoAttachNewTarget` for the tab-id lookup.
        if (msg.method === "Target.createTarget") {
          const targetId = (result as { targetId?: string } | undefined)?.targetId;
          if (typeof targetId === "string") {
            await this.autoAttachNewTarget(targetId);
          }
        }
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

  /**
   * Attach chrome.debugger to a target the model just created and promote
   * it as `currentTabId` so follow-up turns operate on the new tab.
   *
   * `Target.createTarget` returns a CDP `targetId`, not a Chrome `tabId`.
   * We resolve the mapping via `chrome.debugger.getTargets()`, which lists
   * every debuggable target in the browser along with the `tabId` Chrome
   * assigned to it. Non-tab targets (background pages, service workers,
   * devtools) are skipped — we only auto-follow page targets.
   *
   * Failures here are intentionally swallowed: if the attach doesn't work
   * (restricted URL, race with the tab closing, getTargets unavailable),
   * we leave `currentTabId` on the previous tab and surface the issue on
   * the next real `cdp-call` rather than breaking the in-flight one.
   */
  private async autoAttachNewTarget(targetId: string): Promise<void> {
    try {
      const targets = (await browser.debugger.getTargets()) as Array<{
        tabId?: number;
        targetId?: string;
        type?: string;
      }>;
      const target = targets.find((t) => t.targetId === targetId);
      if (!target?.tabId || target.type !== "page") return;
      const newTabId = target.tabId;
      if (!this.attachedTabs.has(newTabId)) {
        await browser.debugger.attach({ tabId: newTabId }, CDP_VERSION);
        if (this.disposed) {
          browser.debugger.detach({ tabId: newTabId }).catch(() => {});
          return;
        }
        this.attachedTabs.add(newTabId);
      }
      this.currentTabId = newTabId;
    } catch {
      // Leave currentTabId unchanged; next user-text turn will re-resolve.
    }
  }

  // ── External detach (tab close, banner dismissed, Chrome timeout) ────────

  private onExternalDetach(source: { tabId?: number }, reason: string): void {
    const tabId = source.tabId;
    if (tabId === undefined) return;
    if (!this.attachedTabs.has(tabId)) return;
    this.attachedTabs.delete(tabId);
    if (tabId !== this.currentTabId) return;

    this.currentTabId = null;

    // `target_closed` means the tab was closed (either by the user or by a
    // tool call like `Page.close`). That's not an error state — the user is
    // done with this tab. Next `user-text` turn will transparently resolve
    // the now-active tab via `resolveAndAttachActiveTab`. Staying in
    // "ready" keeps the input enabled so the user isn't forced to click
    // reconnect after an intentional close.
    //
    // Other reasons (`canceled_by_user` = banner dismissed,
    // `replaced_with_devtools` = DevTools opened on the tab) are real
    // disruptions the user should see and explicitly recover from.
    if (reason === "target_closed") return;

    this.postToPanel({
      type: "error",
      message: `debugger detached from current tab (${reason})`,
    });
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

/**
 * Paint a voice-transcription caption on the user's currently active tab.
 *
 * Uses `chrome.scripting.executeScript` rather than `chrome.debugger` because
 * it works regardless of backend — kernel mode doesn't attach a local
 * debugger, but the caption still needs to show up on whatever the user is
 * looking at locally. The injected function is idempotent: first call on a
 * tab creates the overlay DOM node; later calls update text and reset the
 * auto-dismiss timer.
 *
 * Best-effort: restricted URLs (chrome://, chrome-untrusted://, the Web
 * Store) reject scripting.executeScript — we swallow the rejection so a
 * failed caption never surfaces as an error to the user.
 */
async function showCaption(text: string): Promise<void> {
  try {
    const [tab] = await browser.tabs.query({ active: true, currentWindow: true });
    if (!tab?.id) return;
    if (isRestrictedUrl(tab.url)) return;
    await browser.scripting.executeScript({
      target: { tabId: tab.id },
      func: paintCaption,
      args: [text],
    });
  } catch {
    // Ignore — captions are cosmetic.
  }
}

/**
 * Runs IN the target tab's main world (serialized by chrome.scripting). Must
 * be self-contained — no closures over background-script state.
 */
function paintCaption(text: string): void {
  const ID = "__chrome_diopside_caption";
  let el = document.getElementById(ID) as (HTMLDivElement & { __dt?: number }) | null;
  if (!el) {
    el = document.createElement("div");
    el.id = ID;
    el.style.cssText = [
      "position:fixed",
      "bottom:40px",
      "left:50%",
      "transform:translateX(-50%)",
      "background:rgba(0,0,0,0.78)",
      "color:white",
      "font:500 22px/1.4 system-ui,-apple-system,sans-serif",
      "padding:10px 18px",
      "border-radius:10px",
      "max-width:80vw",
      "z-index:2147483647",
      "pointer-events:none",
      "opacity:0",
      "transition:opacity 200ms ease-out",
      "word-wrap:break-word",
      "text-align:center",
    ].join(";");
    (document.body || document.documentElement).appendChild(el);
  }
  el.textContent = text;
  requestAnimationFrame(() => {
    if (el) el.style.opacity = "1";
  });
  if (el.__dt) clearTimeout(el.__dt);
  el.__dt = window.setTimeout(() => {
    if (el) el.style.opacity = "0";
  }, 4000);
}

/**
 * Forward the panel's kernel settings to the server in the shape
 * `src/kernel.ts#CreateBrowserOptions` expects. Undefined fields stay
 * undefined so the server falls back to its own defaults.
 */
function toServerKernelOptions(
  opts: KernelConnectOptions | undefined,
): Record<string, unknown> | undefined {
  if (!opts) return undefined;
  const out: Record<string, unknown> = {};
  if (opts.timeoutSeconds !== undefined) out.timeoutSeconds = opts.timeoutSeconds;
  if (opts.stealth !== undefined) out.stealth = opts.stealth;
  if (opts.headless !== undefined) out.headless = opts.headless;
  return Object.keys(out).length > 0 ? out : undefined;
}

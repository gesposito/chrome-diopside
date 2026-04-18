import type { Browser } from "wxt/browser";

/**
 * Durable wrapper around the side panel's `browser.runtime.Port` to the
 * background service worker.
 *
 * MV3 service workers are killed when idle. When that happens, the underlying
 * Port goes dead and any `postMessage` throws "Attempting to use a
 * disconnected port object". `PanelConnection` hides this by (a) keeping a
 * mutable `port` field we can swap on reconnect, and (b) maintaining a
 * stable set of subscribers that survive reopens — new Ports auto-dispatch
 * to the same listeners, so callers don't have to re-subscribe.
 *
 * The transport (`lib/ws-transport.ts`) takes a `PanelConnection` instead of
 * a raw Port for exactly this reason: `sendMessages()` streams keep working
 * across MV3 worker recycles without App.tsx having to rebuild the
 * `useChat` tree.
 */

type MessageListener = (msg: unknown) => void;

export class PanelConnection {
  private port!: Browser.runtime.Port;
  private disconnected = true;
  private readonly msgListeners = new Set<MessageListener>();
  private readonly disconnectListeners = new Set<() => void>();

  constructor(private readonly portName: string) {
    this.open();
  }

  /** Establish the underlying Port and install multiplexing listeners. */
  private open(): void {
    this.port = browser.runtime.connect({ name: this.portName });
    this.disconnected = false;
    this.port.onMessage.addListener((msg: unknown) => {
      for (const listener of this.msgListeners) listener(msg);
    });
    this.port.onDisconnect.addListener(() => {
      this.disconnected = true;
      for (const listener of this.disconnectListeners) listener();
    });
  }

  /** Tear down the current port (if live) and open a new one. */
  reconnect(): void {
    if (!this.disconnected) {
      try {
        this.port.disconnect();
      } catch {
        // already dead — ignore
      }
    }
    this.open();
  }

  get isDisconnected(): boolean {
    return this.disconnected;
  }

  postMessage(msg: unknown): void {
    if (this.disconnected) {
      throw new Error("panel-connection: port is disconnected");
    }
    this.port.postMessage(msg);
  }

  onMessage(listener: MessageListener): () => void {
    this.msgListeners.add(listener);
    return () => this.msgListeners.delete(listener);
  }

  onDisconnect(listener: () => void): () => void {
    this.disconnectListeners.add(listener);
    return () => this.disconnectListeners.delete(listener);
  }

  dispose(): void {
    try {
      this.port.disconnect();
    } catch {
      // already disconnected
    }
    this.msgListeners.clear();
    this.disconnectListeners.clear();
    this.disconnected = true;
  }
}

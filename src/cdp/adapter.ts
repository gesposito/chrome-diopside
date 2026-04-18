/**
 * CDP adapter abstraction. Unifies how grounding/execution code talks to
 * Chrome DevTools Protocol regardless of which backend provides it:
 *
 *   - Bun.WebView (local, server-owned browser)
 *     → src/cdp/webview.ts
 *
 *   - Remote Chrome over WebSocket (headless Chrome in Docker, CI farms,
 *     a separately-running Chrome with --remote-debugging-port)
 *     → src/cdp/remote.ts
 *
 *   - Proxy to a client (Chrome extension bridging chrome.debugger over WS
 *     back to the server — same interface, different transport)
 *     → src/cdp/proxy.ts  [future]
 *
 * All adapters speak the same CDP semantics; only the transport differs.
 * `src/grounding.ts` and all scripts that accept a `CdpAdapter` work
 * transparently with any of them.
 */

export interface CdpAdapter {
  /**
   * Invoke a CDP method. Returns the raw CDP result. Throws on transport
   * errors (connection closed, timeout) or CDP-reported errors
   * (`method not found`, `invalid params`, etc.).
   */
  cdp(method: string, params?: Record<string, unknown>): Promise<unknown>;

  /**
   * Release transport resources. Optional — not all adapters need cleanup.
   */
  close?(): Promise<void>;
}

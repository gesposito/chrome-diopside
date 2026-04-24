/**
 * Bun.WebView wrapper for CDP command execution.
 *
 * Provides typed results, error handling, and browser lifecycle management.
 * Used by `scripts/eval-exec.ts` for execution-based evaluation, by
 * `scripts/try.ts` for single-shot end-to-end runs, and by `src/server.ts`
 * when a WS session is initialised with `target="webview"`.
 */

// ── Types ──────────────────────────────────────────────────────────────────

export interface BrowserOptions {
  width?: number;
  height?: number;
  /** Initial URL — required before cdp() works. */
  initialUrl?: string;
}

export interface CdpResult {
  ok: boolean;
  data?: Record<string, unknown>;
  error?: string;
  latencyMs: number;
}

// ── Browser lifecycle ──────────────────────────────────────────────────────

/**
 * Create a headless Chrome browser via Bun.WebView.
 *
 * The Chrome backend requires an initial navigation before cdp() calls work
 * ("no session" error otherwise). This function handles that automatically.
 */
export async function createBrowser(
  opts: BrowserOptions = {},
): Promise<InstanceType<typeof Bun.WebView>> {
  const { width = 1280, height = 720, initialUrl = "about:blank" } = opts;

  const view = new Bun.WebView({
    width,
    height,
    backend: "chrome",
  });

  await view.navigate(initialUrl);
  return view;
}

/**
 * Execute a raw CDP command and return a typed result.
 *
 * For Page.navigate, also checks `errorText` in the response to detect
 * semantic failures (e.g., net::ERR_CONNECTION_REFUSED).
 */
const DEFAULT_TIMEOUT_MS = 5000;

export async function executeCdp(
  view: InstanceType<typeof Bun.WebView>,
  method: string,
  params: Record<string, unknown> = {},
  timeoutMs = DEFAULT_TIMEOUT_MS,
): Promise<CdpResult> {
  const start = performance.now();
  try {
    const cdpPromise = view.cdp(method, params) as Promise<Record<string, unknown>>;
    const timeoutPromise = new Promise<never>((_, reject) =>
      setTimeout(() => reject(new Error(`CDP timeout after ${timeoutMs}ms`)), timeoutMs),
    );

    const data = await Promise.race([cdpPromise, timeoutPromise]);
    const latencyMs = performance.now() - start;

    // Page.navigate resolves even for network errors — check errorText
    if (method === "Page.navigate" && data?.errorText) {
      return {
        ok: false,
        data,
        error: `Navigation error: ${data.errorText}`,
        latencyMs,
      };
    }

    return { ok: true, data, latencyMs };
  } catch (e) {
    return {
      ok: false,
      error: e instanceof Error ? e.message : String(e),
      latencyMs: performance.now() - start,
    };
  }
}

/**
 * Reset browser state by navigating to a blank page.
 */
export async function resetBrowser(
  view: InstanceType<typeof Bun.WebView>,
  baseUrl: string,
): Promise<void> {
  await view.navigate(baseUrl);
}

/**
 * Close the browser.
 */
export function closeBrowser(view: InstanceType<typeof Bun.WebView>): void {
  view.close();
}

/**
 * kernel.sh REST client. Spins up / tears down remote browser sessions whose
 * `cdp_ws_url` is fed into `remoteAdapter()` so the inference pipeline can
 * drive a cloud browser instead of the user's local tab.
 *
 * The API key lives server-side (`KERNEL_API_KEY` env). The extension asks
 * the server to create a session — the key never reaches the client.
 *
 * Docs: https://www.kernel.sh/docs/browsers/create-a-browser
 */

const KERNEL_BASE_URL = process.env.KERNEL_BASE_URL ?? "https://api.onkernel.com";

export interface CreateBrowserOptions {
  /**
   * Idle timeout (seconds) before kernel auto-deletes the session. Defaults
   * to 300 (5 min). Kernel's own default is 60s — too aggressive for
   * interactive use where the user might think for a while between prompts.
   * Max 259200 (72h).
   */
  timeoutSeconds?: number;
  /** Stealth mode. Free tier; bundles captcha solving. */
  stealth?: boolean;
  /**
   * Headless image. Cheaper ($0.06/hr vs $0.48/hr headful) but no live view.
   * Default false so the live view works.
   */
  headless?: boolean;
  /** Named profile to load — persistent cookies / logins. Paid tier. */
  profile?: { name: string; save_changes?: boolean };
  /** Proxy config id for geo-targeted browsing. */
  proxyId?: string;
}

export interface KernelBrowser {
  session_id: string;
  cdp_ws_url: string;
  /** Only populated for non-headless sessions. */
  browser_live_view_url?: string;
}

function apiKey(): string {
  const key = process.env.KERNEL_API_KEY;
  if (!key) {
    throw new Error("KERNEL_API_KEY is not set — export it in your shell or .env to use kernel.sh");
  }
  return key;
}

export async function createKernelBrowser(opts: CreateBrowserOptions = {}): Promise<KernelBrowser> {
  const body: Record<string, unknown> = {
    timeout_seconds: opts.timeoutSeconds ?? 300,
  };
  if (opts.stealth !== undefined) body.stealth = opts.stealth;
  if (opts.headless !== undefined) body.headless = opts.headless;
  if (opts.profile) body.profile = opts.profile;
  if (opts.proxyId) body.proxy_id = opts.proxyId;

  const res = await fetch(`${KERNEL_BASE_URL}/browsers`, {
    method: "POST",
    headers: {
      Authorization: `Bearer ${apiKey()}`,
      "Content-Type": "application/json",
    },
    body: JSON.stringify(body),
  });
  if (!res.ok) {
    const text = await res.text().catch(() => "");
    throw new Error(`kernel.sh create failed (${res.status}): ${text || res.statusText}`);
  }
  return (await res.json()) as KernelBrowser;
}

export async function deleteKernelBrowser(sessionId: string): Promise<void> {
  const res = await fetch(`${KERNEL_BASE_URL}/browsers/${encodeURIComponent(sessionId)}`, {
    method: "DELETE",
    headers: { Authorization: `Bearer ${apiKey()}` },
  });
  // 404 = already gone (idle timeout, manual delete). Not an error for us.
  if (!res.ok && res.status !== 404) {
    const text = await res.text().catch(() => "");
    throw new Error(`kernel.sh delete failed (${res.status}): ${text || res.statusText}`);
  }
}

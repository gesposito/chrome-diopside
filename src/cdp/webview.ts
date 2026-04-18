/**
 * CdpAdapter backed by a local Bun.WebView instance.
 *
 * Used by the inference service when the caller doesn't bring their own
 * Chrome (CLI runs, tests, demos). Lifetime of the WebView is the caller's
 * responsibility — this adapter only wraps `view.cdp()`.
 */

import type { CdpAdapter } from "./adapter.ts";

export function webviewAdapter(view: InstanceType<typeof Bun.WebView>): CdpAdapter {
  return {
    cdp: (method, params = {}) => view.cdp(method, params) as Promise<unknown>,
  };
}

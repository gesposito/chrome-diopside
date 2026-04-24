/**
 * Sequential command queue backed by a Bun.WebView instance.
 *
 * Thin wrapper around `executeCdp` that lets callers (today only
 * `scripts/eval-exec.ts`) pass a single "thing that can execute CDP"
 * through its state without carrying the raw view. CDP commands to a
 * single page are inherently serial at the transport level, so no
 * scheduling is needed here.
 */

import { executeCdp, type CdpResult } from "./browser.ts";

export interface CommandQueue {
  execute(method: string, params?: Record<string, unknown>): Promise<CdpResult>;
}

export function createQueue(view: InstanceType<typeof Bun.WebView>): CommandQueue {
  return {
    execute(method, params = {}) {
      return executeCdp(view, method, params);
    },
  };
}

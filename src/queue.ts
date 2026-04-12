/**
 * Command queue with configurable retry policy.
 *
 * For eval: maxAttempts=1 (no retry — measure what the model produces).
 * For the future service: configurable retry with exponential backoff.
 */

import { executeCdp, type CdpResult } from "./browser.ts";

// ── Types ──────────────────────────────────────────────────────────────────

export interface RetryPolicy {
  maxAttempts: number;
  baseDelayMs: number;
  maxDelayMs: number;
}

export interface CommandResult extends CdpResult {
  attempts: number;
}

export interface CommandQueue {
  execute(
    method: string,
    params?: Record<string, unknown>,
  ): Promise<CommandResult>;
}

// ── Policies ───────────────────────────────────────────────────────────────

export const NO_RETRY: RetryPolicy = {
  maxAttempts: 1,
  baseDelayMs: 0,
  maxDelayMs: 0,
};

export const DEFAULT_RETRY: RetryPolicy = {
  maxAttempts: 3,
  baseDelayMs: 100,
  maxDelayMs: 5000,
};

// ── Queue ──────────────────────────────────────────────────────────────────

/**
 * Create a sequential command queue backed by a Bun.WebView instance.
 * Commands are processed one at a time (CDP commands to a single page
 * are inherently serial).
 */
export function createQueue(
  view: InstanceType<typeof Bun.WebView>,
  policy: RetryPolicy = NO_RETRY,
): CommandQueue {
  return {
    async execute(
      method: string,
      params: Record<string, unknown> = {},
    ): Promise<CommandResult> {
      let lastResult: CdpResult | null = null;

      for (let attempt = 1; attempt <= policy.maxAttempts; attempt++) {
        lastResult = await executeCdp(view, method, params);

        if (lastResult.ok) {
          return { ...lastResult, attempts: attempt };
        }

        // Don't retry on the last attempt
        if (attempt < policy.maxAttempts) {
          const delay = Math.min(
            policy.baseDelayMs * 2 ** (attempt - 1),
            policy.maxDelayMs,
          );
          await Bun.sleep(delay);
        }
      }

      return { ...lastResult!, attempts: policy.maxAttempts };
    },
  };
}

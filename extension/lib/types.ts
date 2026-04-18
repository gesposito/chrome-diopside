import type { UIMessage } from "ai";

/**
 * Typed AI-SDK data parts for the Chrome Diopside pipeline trace.
 *
 * Each user turn produces one assistant message whose `parts` array holds
 * the structured trace — the server's prediction, the grounding layer's
 * decision, and the executed CDP call's result. The shapes here mirror the
 * wire payloads in `src/server.ts` (minus the transport envelope fields
 * `type`/`msgId`) so the transport is a near-identity translation.
 */
export interface PredictionData {
  tool: string | null;
  arguments: unknown;
  raw: string;
  latencyMs: number;
}

export interface GroundingData {
  grounded: boolean;
  reason: string | null;
  tool: string;
  arguments: unknown;
}

export interface ExecutionData {
  ok: boolean;
  result?: unknown;
  error?: string;
  latencyMs: number;
}

export type ChromeDiopsideDataParts = {
  prediction: PredictionData;
  grounding: GroundingData;
  execution: ExecutionData;
};

export type ChromeDiopsideUIMessage = UIMessage<
  unknown,
  ChromeDiopsideDataParts,
  Record<string, never>
>;

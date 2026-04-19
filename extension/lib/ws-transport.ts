import type { ChatTransport, InferUIMessageChunk } from "ai";
import type { PanelConnection } from "./panel-connection.ts";
import type {
  ChromeDiopsideUIMessage,
  ExecutionData,
  GroundingData,
  PredictionData,
} from "./types.ts";

/**
 * AI-SDK <-> Chrome Diopside adapter.
 *
 * Translates between the `@ai-sdk/react` `ChatTransport` interface and the
 * server's framework-neutral WS protocol (see `src/server.ts`). The wire
 * format on the WS is deliberately NOT AI-SDK-shaped — the server serves
 * `eval:exec`, `try`, CLI tools, and other clients. This file is the only
 * place AI SDK types are coupled to our protocol; dropping the AI SDK later
 * means deleting this file and rewriting `App.tsx` with plain state.
 *
 * Wire messages consumed (server → client):
 *   { type: "prediction" | "grounding" | "execution" | "error", msgId, … }
 *   { type: "done", msgId }          // terminator
 *   { type: "ready" | "cdp-call" }   // out-of-band control; ignored here
 *
 * Wire messages emitted (client → server):
 *   { kind: "user-text", text, msgId }
 *
 * The underlying duplex is a `PanelConnection` — a durable wrapper around
 * the side panel's `browser.runtime.Port` to the background service worker.
 * It survives MV3 worker recycles by swapping the inner Port on reconnect;
 * listeners registered via `onMessage` / `onDisconnect` persist across
 * reopens, so this transport doesn't need to rewire anything.
 */
type ServerMessage =
  | {
      type: "prediction";
      msgId: string;
      step?: number;
      tool: string | null;
      arguments: unknown;
      raw: string;
      latencyMs: number;
    }
  | {
      type: "grounding";
      msgId: string;
      step?: number;
      grounded: boolean;
      reason: string | null;
      tool: string;
      arguments: unknown;
    }
  | {
      type: "execution";
      msgId: string;
      step?: number;
      ok: boolean;
      result?: unknown;
      error?: string;
      latencyMs: number;
    }
  | { type: "error"; msgId?: string; step?: number; where?: string; message: string }
  | { type: "done"; msgId: string };

type Chunk = InferUIMessageChunk<ChromeDiopsideUIMessage>;

export class WsChatTransport implements ChatTransport<ChromeDiopsideUIMessage> {
  constructor(private readonly conn: PanelConnection) {}

  async sendMessages(options: {
    trigger: "submit-message" | "regenerate-message";
    chatId: string;
    messageId: string | undefined;
    messages: ChromeDiopsideUIMessage[];
    abortSignal: AbortSignal | undefined;
  }): Promise<ReadableStream<Chunk>> {
    const last = options.messages[options.messages.length - 1];
    if (!last || last.role !== "user") {
      throw new Error("WsChatTransport: last message must be from user");
    }
    const text = textOf(last);
    if (!text) {
      throw new Error("WsChatTransport: user message has no text");
    }
    const msgId = crypto.randomUUID();

    return new ReadableStream<Chunk>({
      start: (controller) => {
        let closed = false;
        let started = false;
        let offMessage: (() => void) | null = null;
        let offDisconnect: (() => void) | null = null;

        const ensureStarted = () => {
          if (started) return;
          started = true;
          controller.enqueue({ type: "start", messageId: msgId });
          controller.enqueue({ type: "start-step" });
        };

        const close = () => {
          if (closed) return;
          closed = true;
          offMessage?.();
          offDisconnect?.();
          try {
            controller.close();
          } catch {}
        };
        const fail = (err: unknown) => {
          if (closed) return;
          closed = true;
          offMessage?.();
          offDisconnect?.();
          try {
            controller.error(err instanceof Error ? err : new Error(String(err)));
          } catch {}
        };

        const onMessage = (raw: unknown) => {
          const m = raw as ServerMessage;
          // Control messages (ready, cdp-call, etc.) and chunks for other
          // in-flight turns: not ours.
          if (!("msgId" in m) || m.msgId !== msgId) return;

          // Data-part ids are qualified by step so compound prompts (one
          // user-text with multiple sub-steps, see server's `splitIntoSteps`)
          // produce distinct, non-colliding ids. Step defaults to 0 for
          // single-step turns.
          const step =
            typeof (m as { step?: number }).step === "number" ? (m as { step: number }).step : 0;
          const idFor = (kind: string) => `${msgId}-s${step}-${kind}`;

          switch (m.type) {
            case "prediction":
              ensureStarted();
              controller.enqueue({
                type: "data-prediction",
                id: idFor("prediction"),
                data: {
                  tool: m.tool,
                  arguments: m.arguments,
                  raw: m.raw,
                  latencyMs: m.latencyMs,
                } satisfies PredictionData,
              });
              return;
            case "grounding":
              controller.enqueue({
                type: "data-grounding",
                id: idFor("grounding"),
                data: {
                  grounded: m.grounded,
                  reason: m.reason,
                  tool: m.tool,
                  arguments: m.arguments,
                } satisfies GroundingData,
              });
              return;
            case "execution":
              controller.enqueue({
                type: "data-execution",
                id: idFor("execution"),
                data: {
                  ok: m.ok,
                  result: m.result,
                  error: m.error,
                  latencyMs: m.latencyMs,
                } satisfies ExecutionData,
              });
              return;
            case "error":
              ensureStarted();
              controller.enqueue({
                type: "error",
                errorText: m.message,
              });
              return;
            case "done":
              if (started) {
                controller.enqueue({ type: "finish-step" });
                controller.enqueue({ type: "finish" });
              }
              close();
              return;
          }
        };

        const onDisconnect = () => {
          fail(new Error("background port disconnected"));
        };

        options.abortSignal?.addEventListener(
          "abort",
          () => {
            // The server keeps running and will still emit `done`; we just
            // stop consuming. Proper server-side abort would require an
            // out-of-band "abort" message and a turn cancellation path.
            controller.enqueue({ type: "abort" });
            close();
          },
          { once: true },
        );

        offMessage = this.conn.onMessage(onMessage);
        offDisconnect = this.conn.onDisconnect(onDisconnect);

        try {
          this.conn.postMessage({ kind: "user-text", text, msgId });
        } catch (err) {
          fail(err);
        }
      },
    });
  }

  async reconnectToStream(): Promise<ReadableStream<Chunk> | null> {
    // Our server streams end on `done`; there's no persistent turn to
    // resume. When we add durable, resumable turns server-side, fetch the
    // existing stream for `options.chatId` and replay it here.
    return null;
  }
}

function textOf(m: ChromeDiopsideUIMessage): string {
  return m.parts
    .filter((p): p is { type: "text"; text: string } => p.type === "text")
    .map((p) => p.text)
    .join("");
}

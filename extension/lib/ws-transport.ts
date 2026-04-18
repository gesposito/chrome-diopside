import type { ChatTransport, InferUIMessageChunk } from "ai";
import type { Browser } from "wxt/browser";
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
 * The underlying duplex is a `browser.runtime.Port` to the extension's
 * background service worker, which owns the real WebSocket to the server.
 * We reuse one Port across many `sendMessages` calls; per-message routing
 * is by `msgId`.
 */
type ServerMessage =
  | {
      type: "prediction";
      msgId: string;
      tool: string | null;
      arguments: unknown;
      raw: string;
      latencyMs: number;
    }
  | {
      type: "grounding";
      msgId: string;
      grounded: boolean;
      reason: string | null;
      tool: string;
      arguments: unknown;
    }
  | {
      type: "execution";
      msgId: string;
      ok: boolean;
      result?: unknown;
      error?: string;
      latencyMs: number;
    }
  | { type: "error"; msgId?: string; where?: string; message: string }
  | { type: "done"; msgId: string };

type Chunk = InferUIMessageChunk<ChromeDiopsideUIMessage>;

export class WsChatTransport implements ChatTransport<ChromeDiopsideUIMessage> {
  constructor(private readonly port: Browser.runtime.Port) {}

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
        const close = () => {
          if (closed) return;
          closed = true;
          this.port.onMessage.removeListener(onMessage);
          this.port.onDisconnect.removeListener(onDisconnect);
          try {
            controller.close();
          } catch {}
        };
        const fail = (err: unknown) => {
          if (closed) return;
          closed = true;
          this.port.onMessage.removeListener(onMessage);
          this.port.onDisconnect.removeListener(onDisconnect);
          try {
            controller.error(err instanceof Error ? err : new Error(String(err)));
          } catch {}
        };

        const onMessage = (raw: unknown) => {
          const m = raw as ServerMessage;
          // Control messages (ready, cdp-call, etc.) and chunks for other
          // in-flight turns: not ours.
          if (!("msgId" in m) || m.msgId !== msgId) return;

          switch (m.type) {
            case "prediction":
              controller.enqueue({ type: "start", messageId: msgId });
              controller.enqueue({ type: "start-step" });
              controller.enqueue({
                type: "data-prediction",
                id: `${msgId}-prediction`,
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
                id: `${msgId}-grounding`,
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
                id: `${msgId}-execution`,
                data: {
                  ok: m.ok,
                  result: m.result,
                  error: m.error,
                  latencyMs: m.latencyMs,
                } satisfies ExecutionData,
              });
              return;
            case "error":
              controller.enqueue({
                type: "error",
                errorText: m.message,
              });
              return;
            case "done":
              controller.enqueue({ type: "finish-step" });
              controller.enqueue({ type: "finish" });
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

        this.port.onMessage.addListener(onMessage);
        this.port.onDisconnect.addListener(onDisconnect);

        try {
          this.port.postMessage({ kind: "user-text", text, msgId });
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

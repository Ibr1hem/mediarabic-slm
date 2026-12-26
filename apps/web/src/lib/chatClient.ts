/**
 * SSE client for POST /chat/stream (apps/api/mediarabic_api/routes/chat.py).
 *
 * Uses fetch + a streaming reader (not EventSource, which cannot POST a JSON
 * body). Frames are parsed with extractSSEEvents/parseJSONData from ./sse.
 *
 * Phase 8.19 event vocabulary: meta -> status* -> retrieval -> model_check ->
 * answer_delta* -> final (or error -> final on a reachable-backend failure).
 * Answer text is ONLY ever carried by `answer_delta` chunks -- `final` never
 * repeats it, so a caller must never re-render text from `onFinal`.
 */

import { extractSSEEvents, parseJSONData } from "./sse";
import type {
  AnswerDeltaEventData,
  ChatMeta,
  ErrorEventData,
  FinalEventData,
  ModelCheckEventData,
  RetrievalEventData,
  StatusEventData,
} from "./types";
import { API_BASE_URL } from "./config";

export interface StreamChatHandlers {
  onMeta?: (meta: ChatMeta) => void;
  onStatus?: (data: StatusEventData) => void;
  onRetrieval?: (data: RetrievalEventData) => void;
  onModelCheck?: (data: ModelCheckEventData) => void;
  onAnswerDelta?: (delta: string) => void;
  onFinal?: (data: FinalEventData) => void;
  /** True connection/transport failures (fetch threw, bad status, stream broke). */
  onError?: (error: Error) => void;
  /** A legitimate `event: error` frame from a reachable backend (e.g. model not
   * loaded). Distinct from `onError` so the UI doesn't claim the server is
   * offline when it plainly responded. */
  onServerError?: (data: ErrorEventData) => void;
}

export interface StreamChatOptions {
  signal?: AbortSignal;
  /** Injectable for tests; defaults to the global fetch. */
  fetchImpl?: typeof fetch;
  baseUrl?: string;
  /** continue an existing conversation. Omit/undefined to start
   * a fresh one -- the backend mints a conversation_id either way. */
  conversationId?: string;
  /** opaque client-side id echoed back in `final` for optimistic-UI reconciliation. */
  clientMessageId?: string;
}

/**
 * Stream a chat response for `message`. Resolves once the stream ends (either
 * via an `event: final` frame or the connection closing).
 */
export async function streamChat(
  message: string,
  handlers: StreamChatHandlers,
  options: StreamChatOptions = {},
): Promise<void> {
  const fetchImpl = options.fetchImpl ?? fetch;
  const baseUrl = options.baseUrl ?? API_BASE_URL;

  let response: Response;
  try {
    response = await fetchImpl(`${baseUrl}/chat/stream`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        message,
        conversation_id: options.conversationId ?? null,
        client_message_id: options.clientMessageId ?? null,
      }),
      signal: options.signal,
    });
  } catch (err) {
    handlers.onError?.(toError(err));
    return;
  }

  if (!response.ok || !response.body) {
    handlers.onError?.(new Error(`Unexpected response: ${response.status}`));
    return;
  }

  const reader = response.body.getReader();
  const decoder = new TextDecoder("utf-8");
  let buffer = "";

  try {
    for (;;) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });

      const { events, remainder } = extractSSEEvents(buffer);
      buffer = remainder;
      for (const event of events) {
        dispatchEvent(event.event, event.data, handlers);
      }
    }
  } catch (err) {
    handlers.onError?.(toError(err));
  }
}

function dispatchEvent(
  eventName: string,
  data: string,
  handlers: StreamChatHandlers,
): void {
  switch (eventName) {
    case "meta": {
      const meta = parseJSONData<ChatMeta>({ event: eventName, data });
      if (meta) handlers.onMeta?.(meta);
      break;
    }
    case "status": {
      const payload = parseJSONData<StatusEventData>({ event: eventName, data });
      if (payload) handlers.onStatus?.(payload);
      break;
    }
    case "retrieval": {
      const payload = parseJSONData<RetrievalEventData>({ event: eventName, data });
      if (payload) handlers.onRetrieval?.(payload);
      break;
    }
    case "model_check": {
      const payload = parseJSONData<ModelCheckEventData>({ event: eventName, data });
      if (payload) handlers.onModelCheck?.(payload);
      break;
    }
    case "answer_delta": {
      const payload = parseJSONData<AnswerDeltaEventData>({ event: eventName, data });
      if (payload?.delta) handlers.onAnswerDelta?.(payload.delta);
      break;
    }
    case "final": {
      const payload = parseJSONData<FinalEventData>({ event: eventName, data }) ?? {};
      handlers.onFinal?.(payload);
      break;
    }
    case "error": {
      const payload = parseJSONData<ErrorEventData>({ event: eventName, data }) ?? {};
      handlers.onServerError?.(payload);
      break;
    }
    default:
      break;
  }
}

function toError(err: unknown): Error {
  if (err instanceof Error) return err;
  return new Error(String(err));
}

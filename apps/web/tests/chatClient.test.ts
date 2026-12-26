import { describe, expect, it, vi } from "vitest";
import { streamChat } from "@/lib/chatClient";
import type { ChatMeta, FinalEventData } from "@/lib/types";

/** Build a fake fetch Response whose body streams the given raw text chunks. */
function fakeStreamingResponse(chunks: string[], opts: { ok?: boolean; status?: number } = {}) {
  const encoder = new TextEncoder();
  let index = 0;
  const body = {
    getReader() {
      return {
        async read() {
          if (index < chunks.length) {
            const value = encoder.encode(chunks[index]);
            index += 1;
            return { value, done: false };
          }
          return { value: undefined, done: true };
        },
      };
    },
  };
  return {
    ok: opts.ok ?? true,
    status: opts.status ?? 200,
    body,
  } as unknown as Response;
}

describe("streamChat", () => {
  it("dispatches meta, answer_delta, and final events in order", async () => {
    const chunks = [
      'event: meta\ndata: {"intent":"EXPLAIN_LAB","risk_level":"low","conversation_id":"c1"}\n\n',
      'event: status\ndata: {"stage":"understanding","message":"..."}\n\n',
      'event: retrieval\ndata: {"rag_used":true,"source_count":2}\n\n',
      'event: model_check\ndata: {"message":"checked","quality_checked":true,"quality_passed":true}\n\n',
      'event: answer_delta\ndata: {"delta":"مرحبا"}\n\n',
      'event: answer_delta\ndata: {"delta":" بك"}\n\n',
      'event: final\ndata: {"fallback_used":false,"finish_reason":"stop"}\n\n',
    ];
    const fetchImpl = vi.fn().mockResolvedValue(fakeStreamingResponse(chunks));

    const metas: ChatMeta[] = [];
    const deltas: string[] = [];
    const statuses: string[] = [];
    let retrievalSeen = false;
    let modelCheckSeen = false;
    let finalData: FinalEventData | null = null;

    await streamChat(
      "شنو hbac1؟",
      {
        onMeta: (meta) => metas.push(meta),
        onStatus: (data) => {
          if (data.message) statuses.push(data.message);
        },
        onRetrieval: () => {
          retrievalSeen = true;
        },
        onModelCheck: () => {
          modelCheckSeen = true;
        },
        onAnswerDelta: (delta) => deltas.push(delta),
        onFinal: (data) => {
          finalData = data;
        },
      },
      { fetchImpl, baseUrl: "http://test" },
    );

    expect(fetchImpl).toHaveBeenCalledWith(
      "http://test/chat/stream",
      expect.objectContaining({
        method: "POST",
        body: JSON.stringify({ message: "شنو hbac1؟", conversation_id: null, client_message_id: null }),
      }),
    );
    expect(metas).toEqual([{ intent: "EXPLAIN_LAB", risk_level: "low", conversation_id: "c1" }]);
    expect(statuses).toEqual(["..."]);
    expect(retrievalSeen).toBe(true);
    expect(modelCheckSeen).toBe(true);
    expect(deltas.join("")).toBe("مرحبا بك");
    expect(finalData).toEqual({ fallback_used: false, finish_reason: "stop" });
  });

  it("sends conversation_id and client_message_id when provided", async () => {
    const fetchImpl = vi.fn().mockResolvedValue(fakeStreamingResponse(["event: final\ndata: {}\n\n"]));

    await streamChat(
      "hi",
      {},
      { fetchImpl, baseUrl: "http://test", conversationId: "conv-123", clientMessageId: "msg-abc" },
    );

    expect(fetchImpl).toHaveBeenCalledWith(
      "http://test/chat/stream",
      expect.objectContaining({
        body: JSON.stringify({ message: "hi", conversation_id: "conv-123", client_message_id: "msg-abc" }),
      }),
    );
  });

  it("reassembles an answer_delta frame whose bytes are split across two read() calls", async () => {
    const chunks = ['event: answer_delta\ndata: {"del', 'ta":"hello"}\n\nevent: final\ndata: {}\n\n'];
    const fetchImpl = vi.fn().mockResolvedValue(fakeStreamingResponse(chunks));

    const deltas: string[] = [];
    let finalSeen = false;

    await streamChat(
      "hi",
      {
        onAnswerDelta: (delta) => deltas.push(delta),
        onFinal: () => {
          finalSeen = true;
        },
      },
      { fetchImpl, baseUrl: "http://test" },
    );

    expect(deltas).toEqual(["hello"]);
    expect(finalSeen).toBe(true);
  });

  it("does not re-render answer text from the final event (final carries no text field)", async () => {
    const chunks = [
      'event: answer_delta\ndata: {"delta":"hello"}\n\n',
      'event: final\ndata: {"answer_source":"model_stream","finish_reason":"stop"}\n\n',
    ];
    const fetchImpl = vi.fn().mockResolvedValue(fakeStreamingResponse(chunks));

    let finalData: FinalEventData | null = null;
    await streamChat(
      "test",
      {
        onFinal: (data) => {
          finalData = data;
        },
      },
      { fetchImpl, baseUrl: "http://test" },
    );

    expect(finalData).not.toBeNull();
    expect((finalData as unknown as Record<string, unknown>).text).toBeUndefined();
    expect((finalData as unknown as Record<string, unknown>).delta).toBeUndefined();
  });

  it("routes an 'event: error' frame to onServerError, not onError", async () => {
    const chunks = ['event: error\ndata: {"message":"model not loaded","detail":""}\n\n'];
    const fetchImpl = vi.fn().mockResolvedValue(fakeStreamingResponse(chunks));

    let connectionError: Error | null = null;
    let serverError: { message?: string } | null = null;

    await streamChat(
      "test",
      {
        onError: (err) => {
          connectionError = err;
        },
        onServerError: (data) => {
          serverError = data;
        },
      },
      { fetchImpl },
    );

    expect(connectionError).toBeNull();
    expect(serverError).toEqual({ message: "model not loaded", detail: "" });
  });

  it("calls onError when the network request rejects", async () => {
    const fetchImpl = vi.fn().mockRejectedValue(new TypeError("Failed to fetch"));
    let error: Error | null = null;

    await streamChat("test", { onError: (err) => (error = err) }, { fetchImpl });

    expect(error).not.toBeNull();
    expect((error as unknown as Error).message).toMatch(/failed to fetch/i);
  });

  it("calls onError on a non-ok HTTP response", async () => {
    const fetchImpl = vi
      .fn()
      .mockResolvedValue(fakeStreamingResponse([], { ok: false, status: 500 }));
    let error: Error | null = null;

    await streamChat("test", { onError: (err) => (error = err) }, { fetchImpl });

    expect(error).not.toBeNull();
  });
});

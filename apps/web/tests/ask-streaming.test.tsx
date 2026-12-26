import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import AskPage from "@/app/ask/page";

afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
  window.localStorage.clear();
});

/** Build a fake fetch Response whose body streams the given raw SSE text chunks. */
function fakeStreamingResponse(chunks: string[]) {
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
  return { ok: true, status: 200, body } as unknown as Response;
}

function sseFrames(conversationId: string): string[] {
  return [
    `event: meta\ndata: {"request_id":"r1","conversation_id":"${conversationId}","message_id":"m1"}\n\n`,
    'event: status\ndata: {"stage":"understanding","message":"أفهم السؤال..."}\n\n',
    'event: retrieval\ndata: {"rag_used":true,"source_count":1}\n\n',
    'event: model_check\ndata: {"message":"تم فحص الإجابة قبل عرضها","quality_checked":true,"quality_passed":true}\n\n',
    'event: answer_delta\ndata: {"delta":"فقر الدم"}\n\n',
    'event: answer_delta\ndata: {"delta":" يعني نقص"}\n\n',
    `event: final\ndata: {"answer_source":"model_with_rag_context","fallback_used":false,"finish_reason":"stop","conversation_id":"${conversationId}"}\n\n`,
  ];
}

describe("AskPage streaming", () => {
  it("progressively builds the assistant message from answer_delta chunks with no duplication after final", async () => {
    vi.stubGlobal("fetch", vi.fn().mockResolvedValue(fakeStreamingResponse(sseFrames("conv-1"))));

    render(<AskPage />);
    const textbox = screen.getByLabelText("سؤالك") as HTMLTextAreaElement;
    fireEvent.change(textbox, { target: { value: "شنو فقر الدم؟" } });
    fireEvent.click(screen.getByRole("button", { name: "إرسال" }));

    await waitFor(() => {
      expect(screen.getByText("فقر الدم يعني نقص")).toBeTruthy();
    });

    // The final event carries no text -- the assembled answer must appear
    // exactly once, not duplicated.
    const occurrences = screen.getAllByText("فقر الدم يعني نقص");
    expect(occurrences.length).toBe(1);
  });

  it("shows a subtle status line while streaming that clears once deltas arrive", async () => {
    vi.stubGlobal("fetch", vi.fn().mockResolvedValue(fakeStreamingResponse(sseFrames("conv-2"))));

    render(<AskPage />);
    const textbox = screen.getByLabelText("سؤالك") as HTMLTextAreaElement;
    fireEvent.change(textbox, { target: { value: "شنو فقر الدم؟" } });
    fireEvent.click(screen.getByRole("button", { name: "إرسال" }));

    await waitFor(() => {
      expect(screen.getByText("فقر الدم يعني نقص")).toBeTruthy();
    });
    // Once the answer has streamed in, the transient status line is cleared.
    expect(screen.queryByText("أفهم السؤال...")).toBeNull();
  });

  it("persists conversation_id across two sends in the same session", async () => {
    const fetchMock = vi
      .fn()
      .mockResolvedValueOnce(fakeStreamingResponse(sseFrames("conv-shared")))
      .mockResolvedValueOnce(fakeStreamingResponse(sseFrames("conv-shared")));
    vi.stubGlobal("fetch", fetchMock);

    render(<AskPage />);
    const textbox = screen.getByLabelText("سؤالك") as HTMLTextAreaElement;

    fireEvent.change(textbox, { target: { value: "شنو فقر الدم؟" } });
    fireEvent.click(screen.getByRole("button", { name: "إرسال" }));
    await waitFor(() => expect(fetchMock).toHaveBeenCalledTimes(1));
    await waitFor(() => {
      expect(screen.getAllByText("فقر الدم يعني نقص").length).toBeGreaterThan(0);
    });

    fireEvent.change(textbox, { target: { value: "واذا منخفض؟" } });
    fireEvent.click(screen.getByRole("button", { name: "إرسال" }));
    await waitFor(() => expect(fetchMock).toHaveBeenCalledTimes(2));

    const secondCallBody = JSON.parse(String(fetchMock.mock.calls[1][1]?.body));
    expect(secondCallBody.conversation_id).toBe("conv-shared");
  });

  it("starting a new conversation clears the stored conversation_id", async () => {
    const fetchMock = vi.fn().mockResolvedValue(fakeStreamingResponse(sseFrames("conv-x")));
    vi.stubGlobal("fetch", fetchMock);

    render(<AskPage />);
    const textbox = screen.getByLabelText("سؤالك") as HTMLTextAreaElement;
    fireEvent.change(textbox, { target: { value: "شنو فقر الدم؟" } });
    fireEvent.click(screen.getByRole("button", { name: "إرسال" }));
    await waitFor(() => {
      expect(screen.getAllByText("فقر الدم يعني نقص").length).toBeGreaterThan(0);
    });

    fireEvent.click(screen.getByRole("button", { name: "محادثة جديدة" }));
    expect(window.localStorage.getItem("mediarabic_conversation_id")).toBeNull();
  });
});

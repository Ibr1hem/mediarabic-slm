import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import ChatBubble from "@/components/ChatBubble";
import type { ChatMessage } from "@/lib/types";

afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
});

function assistantMessage(overrides: Partial<ChatMessage> = {}): ChatMessage {
  return {
    id: "assistant-1",
    role: "assistant",
    text: "HbA1c is an educational explanation.",
    promptText: "what is hba1c?",
    done: true,
    meta: {
      request_id: "req-123",
      answer_source: "rag_fallback",
      intent: "EXPLAIN_LAB",
      risk_level: "low",
      fallback_used: true,
      rag_sources: [
        {
          id: "lab_hba1c",
          title: "HbA1c",
          collection: "lab_tests",
          score: 1.23,
          source: "local seed",
          license: "internal-authored",
          review_status: "approved",
          allowed_use: "education_only",
        },
      ],
    },
    ...overrides,
  };
}

describe("FeedbackControls", () => {
  it("renders feedback buttons after an assistant answer", () => {
    render(<ChatBubble message={assistantMessage()} />);
    expect(screen.getByRole("button", { name: "مفيد" })).toBeTruthy();
    expect(screen.getByRole("button", { name: "غير مفيد" })).toBeTruthy();
    expect(screen.getByRole("button", { name: "غير آمن" })).toBeTruthy();
    expect(screen.getByRole("button", { name: "لم يفهم قصدي" })).toBeTruthy();
  });

  it("sends the provenance-aware feedback payload", async () => {
    const fetchMock = vi.fn().mockResolvedValue({
      ok: true,
      json: async () => ({ status: "ok", stored: true, anonymous: true }),
    });
    vi.stubGlobal("fetch", fetchMock);
    render(<ChatBubble message={assistantMessage()} />);

    fireEvent.click(screen.getByRole("button", { name: "مفيد" }));

    await waitFor(() => {
      expect(fetchMock).toHaveBeenCalled();
    });
    const [, init] = fetchMock.mock.calls[0];
    const payload = JSON.parse(init.body);
    expect(payload.request_id).toBe("req-123");
    expect(payload.message).toBe("what is hba1c?");
    expect(payload.answer).toContain("HbA1c");
    expect(payload.label).toBe("useful");
    expect(payload.answer_source).toBe("rag_fallback");
    expect(payload.intent).toBe("EXPLAIN_LAB");
    expect(payload.rag_sources[0].title).toBe("HbA1c");
    expect(screen.getByText("تم حفظ التقييم بشكل مجهول.")).toBeTruthy();
  });

  it("handles offline feedback errors without removing the answer", async () => {
    vi.stubGlobal("fetch", vi.fn().mockRejectedValue(new TypeError("Failed to fetch")));
    render(<ChatBubble message={assistantMessage()} />);

    fireEvent.click(screen.getByRole("button", { name: "غير مفيد" }));

    await waitFor(() => {
      expect(screen.getByText("تعذر حفظ التقييم الآن.")).toBeTruthy();
    });
    expect(screen.getByText("HbA1c is an educational explanation.")).toBeTruthy();
  });
});

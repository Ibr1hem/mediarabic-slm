import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import AskPage from "@/app/ask/page";
import { DISCLAIMER_TEXT, EXAMPLE_PROMPTS, OFFLINE_MESSAGE } from "@/lib/content";

afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
});

describe("AskPage", () => {
  it("shows the offline fallback message when the backend is unreachable", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn().mockRejectedValue(new TypeError("Failed to fetch")),
    );

    render(<AskPage />);

    const textbox = screen.getByLabelText("سؤالك") as HTMLTextAreaElement;
    fireEvent.change(textbox, { target: { value: "شنو hbac1؟" } });
    fireEvent.click(screen.getByRole("button", { name: "إرسال" }));

    await waitFor(() => {
      expect(screen.getByText(OFFLINE_MESSAGE)).toBeTruthy();
    });
  });

  it("renders the example prompt chips and an Arabic-labeled input", () => {
    render(<AskPage />);
    expect(screen.getByText(EXAMPLE_PROMPTS[0])).toBeTruthy();
    expect(screen.getByLabelText("سؤالك")).toBeTruthy();
  });

  it("keeps the safety disclaimer visible", () => {
    render(<AskPage />);
    expect(screen.getByText(DISCLAIMER_TEXT)).toBeTruthy();
  });

  it("sends the example prompt immediately when a chip is clicked", async () => {
    vi.stubGlobal("fetch", vi.fn().mockResolvedValue({ ok: true, body: null }));
    render(<AskPage />);
    fireEvent.click(screen.getByText(EXAMPLE_PROMPTS[3]));
    // A user chat bubble with the chip's text should now be in the history.
    await waitFor(() => {
      expect(screen.getAllByText(EXAMPLE_PROMPTS[3]).length).toBeGreaterThan(0);
    });
  });
});

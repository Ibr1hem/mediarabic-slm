import { cleanup, render } from "@testing-library/react";
import { afterEach, describe, expect, it } from "vitest";
import Disclaimer from "@/components/Disclaimer";
import { DISCLAIMER_TEXT } from "@/lib/content";

afterEach(() => {
  cleanup();
});

describe("Disclaimer", () => {
  it("renders the required Arabic safety disclaimer text", () => {
    const { container } = render(<Disclaimer />);
    expect(container.textContent).toContain(DISCLAIMER_TEXT);
    expect(DISCLAIMER_TEXT).toContain("لا يقدم تشخيصاً");
  });

  it("renders in compact mode without changing the wording", () => {
    const { container } = render(<Disclaimer compact />);
    expect(container.textContent).toContain(DISCLAIMER_TEXT);
  });
});

import { describe, expect, it } from "vitest";
import { extractSSEEvents, parseJSONData } from "@/lib/sse";

describe("extractSSEEvents", () => {
  it("parses a single complete frame", () => {
    const { events, remainder } = extractSSEEvents('event: token\ndata: {"token":"a"}\n\n');
    expect(events).toEqual([{ event: "token", data: '{"token":"a"}' }]);
    expect(remainder).toBe("");
  });

  it("parses multiple frames in one chunk", () => {
    const buffer =
      'event: meta\ndata: {"intent":"EXPLAIN_LAB"}\n\n' +
      'event: token\ndata: {"token":"ab"}\n\n' +
      "event: done\ndata: {}\n\n";
    const { events, remainder } = extractSSEEvents(buffer);
    expect(events).toHaveLength(3);
    expect(events[0].event).toBe("meta");
    expect(events[1].event).toBe("token");
    expect(events[2].event).toBe("done");
    expect(remainder).toBe("");
  });

  it("holds back an incomplete trailing frame", () => {
    const buffer = 'event: token\ndata: {"token":"a"}\n\nevent: token\ndata: {"token":"b"';
    const { events, remainder } = extractSSEEvents(buffer);
    expect(events).toEqual([{ event: "token", data: '{"token":"a"}' }]);
    expect(remainder).toBe('event: token\ndata: {"token":"b"');
  });

  it("reassembles a frame split across two chunks", () => {
    const first = extractSSEEvents('event: token\ndata: {"token":"a"}\n\nevent: token\ndata: {"tok');
    expect(first.events).toHaveLength(1);

    const second = extractSSEEvents(first.remainder + 'en":"b"}\n\n');
    expect(second.events).toEqual([{ event: "token", data: '{"token":"b"}' }]);
    expect(second.remainder).toBe("");
  });

  it("defaults to event name 'message' when no event: line is present", () => {
    const { events } = extractSSEEvents("data: hello\n\n");
    expect(events).toEqual([{ event: "message", data: "hello" }]);
  });

  it("ignores blank frames", () => {
    const { events } = extractSSEEvents("\n\n\n\n");
    expect(events).toEqual([]);
  });
});

describe("parseJSONData", () => {
  it("parses valid JSON payloads", () => {
    expect(parseJSONData<{ token: string }>({ event: "token", data: '{"token":"x"}' })).toEqual({
      token: "x",
    });
  });

  it("returns null for invalid JSON", () => {
    expect(parseJSONData({ event: "token", data: "not-json" })).toBeNull();
  });

  it("returns null for empty data", () => {
    expect(parseJSONData({ event: "done", data: "" })).toBeNull();
  });
});

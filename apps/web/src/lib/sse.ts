/**
 * Minimal Server-Sent Events (SSE) parsing for the MediArabic backend.
 *
 * The backend (apps/api) emits plain "event: X\ndata: Y\n\n" frames — see
 * apps/api/mediarabic_api/sse.py. Browsers cannot use the native EventSource
 * API here because the endpoint is a POST with a JSON body, so the frontend
 * reads the raw response stream and parses it with this module instead.
 */

export interface SSEEvent {
  event: string;
  data: string;
}

/**
 * Extract complete SSE frames from a growing text buffer.
 *
 * Frames are separated by a blank line ("\n\n"). Any trailing partial frame
 * (no terminating blank line yet) is returned as `remainder` so the caller can
 * prepend it to the next chunk of incoming text.
 */
export function extractSSEEvents(buffer: string): { events: SSEEvent[]; remainder: string } {
  const normalized = buffer.replace(/\r\n/g, "\n");
  const parts = normalized.split("\n\n");
  const remainder = parts.pop() ?? "";

  const events: SSEEvent[] = [];
  for (const part of parts) {
    if (!part.trim()) continue;
    events.push(parseSSEFrame(part));
  }
  return { events, remainder };
}

function parseSSEFrame(frame: string): SSEEvent {
  let eventName = "message";
  const dataLines: string[] = [];
  for (const line of frame.split("\n")) {
    if (line.startsWith("event:")) {
      eventName = line.slice("event:".length).trim();
    } else if (line.startsWith("data:")) {
      dataLines.push(line.slice("data:".length).trim());
    }
  }
  return { event: eventName, data: dataLines.join("\n") };
}

/** Parse an SSE event's `data:` payload as JSON; returns null on failure. */
export function parseJSONData<T = unknown>(event: SSEEvent): T | null {
  if (!event.data) return null;
  try {
    return JSON.parse(event.data) as T;
  } catch {
    return null;
  }
}

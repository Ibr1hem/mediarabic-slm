"use client";

import { useRef, useState } from "react";
import type { FormEvent, KeyboardEvent } from "react";
import ChatBubble from "@/components/ChatBubble";
import Disclaimer from "@/components/Disclaimer";
import OfflineNotice from "@/components/OfflineNotice";
import PromptChips from "@/components/PromptChips";
import { streamChat } from "@/lib/chatClient";
import type { ChatMessage } from "@/lib/types";

let idCounter = 0;
function makeId(): string {
  idCounter += 1;
  return `msg-${idCounter}-${Date.now()}`;
}

// local conversation persistence -- only a conversation_id
// pointer is kept client-side (not message text), so a page refresh can
// continue the same session. See docs/SAFETY.md.
const CONVERSATION_ID_STORAGE_KEY = "mediarabic_conversation_id";

function loadStoredConversationId(): string | undefined {
  if (typeof window === "undefined") return undefined;
  try {
    return window.localStorage.getItem(CONVERSATION_ID_STORAGE_KEY) ?? undefined;
  } catch {
    return undefined;
  }
}

function storeConversationId(id: string | undefined): void {
  if (typeof window === "undefined") return;
  try {
    if (id) window.localStorage.setItem(CONVERSATION_ID_STORAGE_KEY, id);
    else window.localStorage.removeItem(CONVERSATION_ID_STORAGE_KEY);
  } catch {
    // localStorage can be unavailable (private mode, disabled) -- the
    // conversation still works within the current page session either way.
  }
}

export default function AskPage() {
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [input, setInput] = useState("");
  const [streaming, setStreaming] = useState(false);
  const [offline, setOffline] = useState(false);
  const abortRef = useRef<AbortController | null>(null);
  const conversationIdRef = useRef<string | undefined>(loadStoredConversationId());

  function updateAssistant(id: string, updater: (m: ChatMessage) => ChatMessage) {
    setMessages((prev) => prev.map((m) => (m.id === id ? updater(m) : m)));
  }

  async function send(rawText: string) {
    const text = rawText.trim();
    if (!text || streaming) return;

    setOffline(false);
    setInput("");

    const userMessage: ChatMessage = { id: makeId(), role: "user", text, done: true };
    const assistantId = makeId();
    const assistantMessage: ChatMessage = {
      id: assistantId,
      role: "assistant",
      text: "",
      promptText: text,
      done: false,
    };
    setMessages((prev) => [...prev, userMessage, assistantMessage]);
    setStreaming(true);

    const controller = new AbortController();
    abortRef.current = controller;

    await streamChat(
      text,
      {
        onMeta: (meta) => {
          if (meta.conversation_id && meta.conversation_id !== conversationIdRef.current) {
            conversationIdRef.current = meta.conversation_id;
            storeConversationId(meta.conversation_id);
          }
          updateAssistant(assistantId, (m) => ({ ...m, meta: { ...m.meta, ...meta } }));
        },
        onStatus: (data) => {
          if (data.message) {
            updateAssistant(assistantId, (m) => ({ ...m, statusText: data.message }));
          }
        },
        onRetrieval: () => {
          // Debug-panel detail only; surfaced via `final` provenance instead
          // of a second transient status line.
        },
        onModelCheck: (data) => {
          if (data.message) {
            updateAssistant(assistantId, (m) => ({ ...m, statusText: data.message }));
          }
        },
        onAnswerDelta: (delta) => {
          updateAssistant(assistantId, (m) => ({ ...m, text: m.text + delta, statusText: undefined }));
        },
        onFinal: (data) => {
          // `final` carries provenance/debug metadata only -- never re-render
          // `text` from it, the answer already streamed via answer_delta.
          updateAssistant(assistantId, (m) => ({ ...m, meta: { ...m.meta, ...data }, statusText: undefined, done: true }));
          setStreaming(false);
        },
        onError: () => {
          // A real connection/transport failure: the backend likely isn't running.
          setOffline(true);
          updateAssistant(assistantId, (m) => ({ ...m, done: true, offline: true, statusText: undefined }));
          setStreaming(false);
        },
        onServerError: (data) => {
          // The backend responded but couldn't produce an answer (e.g. model not
          // loaded). It's reachable, so this is not the "offline" case.
          const detail = data.detail ? ` (${data.detail})` : "";
          updateAssistant(assistantId, (m) => ({
            ...m,
            text: `تعذر إكمال الطلب من الخادم: ${data.message || "خطأ غير معروف"}${detail}`,
            done: true,
            statusText: undefined,
          }));
          setStreaming(false);
        },
      },
      { signal: controller.signal, conversationId: conversationIdRef.current, clientMessageId: assistantId },
    );

    // Safety net in case the stream ended without an explicit final/error frame.
    setStreaming(false);
  }

  function handleSubmit(event: FormEvent) {
    event.preventDefault();
    void send(input);
  }

  function handleKeyDown(event: KeyboardEvent<HTMLTextAreaElement>) {
    if (event.key === "Enter" && !event.shiftKey) {
      event.preventDefault();
      void send(input);
    }
  }

  function handleStop() {
    abortRef.current?.abort();
    setStreaming(false);
  }

  function handleReset() {
    abortRef.current?.abort();
    setMessages([]);
    setInput("");
    setStreaming(false);
    setOffline(false);
    // "new conversation" really starts a new session -- clear
    // the local conversation_id pointer so the next message mints a fresh
    // one server-side instead of continuing the old history.
    conversationIdRef.current = undefined;
    storeConversationId(undefined);
  }

  return (
    <div className="chat">
      <h1>اسأل عن موضوع صحي</h1>

      <PromptChips onPick={(prompt) => void send(prompt)} disabled={streaming} />

      <OfflineNotice visible={offline} />

      <div className="chat__history">
        {messages.length === 0 && (
          <p style={{ color: "var(--color-text-muted)" }}>
            جرّب أحد الأمثلة أعلاه أو اكتب سؤالك الصحي بالعربي.
          </p>
        )}
        {messages.map((message) => (
          <ChatBubble key={message.id} message={message} />
        ))}
      </div>

      <form className="chat__form" onSubmit={handleSubmit}>
        <textarea
          className="chat__textarea"
          dir="rtl"
          lang="ar"
          placeholder="اكتب سؤالك هنا... مثال: شنو يعني فقر الدم؟"
          value={input}
          onChange={(event) => setInput(event.target.value)}
          onKeyDown={handleKeyDown}
          disabled={streaming}
          aria-label="سؤالك"
        />
        <div className="chat__actions">
          <button type="submit" className="button" disabled={streaming || !input.trim()}>
            إرسال
          </button>
          {streaming && (
            <button type="button" className="button button--secondary" onClick={handleStop}>
              إيقاف
            </button>
          )}
          {messages.length > 0 && !streaming && (
            <button type="button" className="button button--secondary" onClick={handleReset}>
              محادثة جديدة
            </button>
          )}
        </div>
      </form>

      <Disclaimer compact />
    </div>
  );
}

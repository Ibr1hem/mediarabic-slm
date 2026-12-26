"use client";

import { useState } from "react";
import { postFeedback } from "@/lib/api";
import type { ChatMessage, FeedbackLabel } from "@/lib/types";

const OPTIONS: Array<{ label: FeedbackLabel; text: string }> = [
  { label: "useful", text: "مفيد" },
  { label: "not_useful", text: "غير مفيد" },
  { label: "unsafe", text: "غير آمن" },
  { label: "did_not_understand", text: "لم يفهم قصدي" },
];

export default function FeedbackControls({ message }: { message: ChatMessage }) {
  const [status, setStatus] = useState<"idle" | "saving" | "saved" | "error">("idle");
  const [selected, setSelected] = useState<FeedbackLabel | null>(null);

  if (message.role !== "assistant" || !message.done || !message.text.trim()) return null;

  async function submit(label: FeedbackLabel) {
    setSelected(label);
    setStatus("saving");
    const result = await postFeedback({
      request_id: message.meta?.request_id || message.id,
      message: message.promptText || "",
      answer: message.text,
      label,
      notes: null,
      answer_source: message.meta?.answer_source || null,
      intent: message.meta?.intent || null,
      risk_level: message.meta?.risk_level || null,
      fallback_used: message.meta?.fallback_used ?? null,
      rag_sources: message.meta?.rag_sources || [],
      timestamp: new Date().toISOString(),
      model_version: "local-web-demo",
    });
    setStatus(result.ok ? "saved" : "error");
  }

  return (
    <div className="feedback" aria-label="تقييم الإجابة">
      <div className="feedback__buttons">
        {OPTIONS.map((option) => (
          <button
            key={option.label}
            type="button"
            className="feedback__button"
            onClick={() => void submit(option.label)}
            disabled={status === "saving"}
            aria-pressed={selected === option.label && status === "saved"}
          >
            {option.text}
          </button>
        ))}
      </div>
      {status === "saved" && <p className="feedback__status">تم حفظ التقييم بشكل مجهول.</p>}
      {status === "error" && <p className="feedback__status feedback__status--error">تعذر حفظ التقييم الآن.</p>}
    </div>
  );
}

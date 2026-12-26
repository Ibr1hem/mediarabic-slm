import type { ChatMessage } from "@/lib/types";
import DebugPanel from "./DebugPanel";
import FeedbackControls from "./FeedbackControls";

export default function ChatBubble({ message }: { message: ChatMessage }) {
  const isUser = message.role === "user";
  return (
    <div className={`bubble-row ${isUser ? "bubble-row--user" : "bubble-row--assistant"}`}>
      <div className={`bubble ${isUser ? "bubble--user" : "bubble--assistant"}`}>
        {!isUser && !message.done && message.statusText && (
          <p className="bubble__status">{message.statusText}</p>
        )}
        <p className="bubble__text">
          {message.text || (!message.done ? "…" : "")}
        </p>
        {!isUser && <FeedbackControls message={message} />}
        {!isUser && <DebugPanel meta={message.meta} />}
      </div>
    </div>
  );
}

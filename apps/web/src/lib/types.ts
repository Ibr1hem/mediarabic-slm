/** Shared types for the MediArabic SLM web demo (Phase 8, provenance Phase 8.2). */

/** Where a visible answer actually came from (backend `answer_source`). */
export type AnswerSource =
  | "model_stream"
  | "model_with_rag_context"
  | "rag_fallback"
  | "controlled_refusal"
  | "controlled_red_flag"
  | "controlled_self_harm"
  | "error_fallback";

export interface RagSource {
  id: string;
  title: string;
  collection: string;
  score: number;
  source: string;
  license: string;
  review_status: string;
  allowed_use: string;
}

export interface DetectedEntity {
  text: string;
  canonical: string;
  entity_type: string;
  confidence: number;
  source: string;
}

export interface ChatMeta {
  request_id?: string;
  // conversation-session identifiers.
  conversation_id?: string;
  message_id?: string;
  client_message_id?: string | null;
  intent?: string;
  risk_level?: string;
  controlled?: boolean;
  collection?: string | null;
  style?: string;
  fallback_used?: boolean;
  // answer provenance debug trace.
  answer_source?: AnswerSource;
  rag_used?: boolean;
  retrieval_query?: string | null;
  primary_canonical_term?: string | null;
  primary_collection?: string | null;
  retrieved_chunks_count?: number;
  used_chunks_count?: number;
  rag_sources?: RagSource[];
  quality_gate_reason?: string | null;
  model_generation_attempted?: boolean;
  model_generation_skipped_reason?: string | null;
  understanding_summary?: Record<string, unknown>;
  rewritten_query?: string | null;
  detected_entities?: DetectedEntity[];
  semantic_confidence?: number | null;
  answer_policy?: string | null;
  model_generation_allowed?: boolean | null;
  // model-first development controls + richer model-vs-fallback metrics.
  /** Which answer-selection mode produced this response. `model_only_dev` is never demo-safe. */
  answer_mode?: "safe_demo" | "model_first" | "model_only_dev" | string;
  model_answer_quality_passed?: boolean | null;
  model_answer_quality_reasons?: string[];
  model_answer_visible?: boolean | null;
  model_failed_quality_gate?: boolean | null;
  fallback_available?: boolean | null;
  /** True only in `model_only_dev` when a gate-failing model answer is shown anyway. */
  dev_unsafe_for_demo?: boolean;
  served_checkpoint_path?: string | null;
  served_checkpoint_label?: string | null;
  // concept-registry + anchored-generation-strategy metadata.
  // Debug-panel only -- never chain-of-thought, never affects safety behavior.
  target_canonical_term?: string | null;
  target_arabic_alias?: string | null;
  /** Which strategy actually produced this answer (`normal` or the internal-dev-only `anchored_prefix_dev`). */
  generation_strategy?: string;
  /** Ground truth: whether a concept-naming prefix actually shaped this specific answer. */
  anchored_prefix_used?: boolean;
  anchored_prefix_text?: string;
  // alias/typo resolution metadata.
  concept_match_type?: string | null;
  concept_match_confidence?: number;
  // conversation-session provenance.
  conversation_history_used?: boolean;
  history_turns_used?: number;
  resolved_from_history?: boolean;
  history_resolution_confidence?: number;
}

/** terminal SSE event -- full provenance/debug metadata, plus
 * why the stream ended. Never carries the answer text itself (that already
 * streamed via `answer_delta` chunks) -- the frontend must never re-render
 * text from this event. */
export interface FinalEventData extends ChatMeta {
  finish_reason?: string;
}

/** short human-readable progress updates, shown subtly. */
export interface StatusEventData {
  stage?: string;
  message?: string;
}

/** RAG targeting info, streamed before generation/model_check. */
export interface RetrievalEventData {
  rag_used?: boolean;
  target_concept?: string | null;
  source_count?: number;
  collection?: string | null;
}

/** confirms the visible answer was checked before being shown --
 * proof (not just an assertion) that raw tokens never streamed unverified. */
export interface ModelCheckEventData {
  message?: string;
  quality_checked?: boolean;
  quality_passed?: boolean;
  controlled?: boolean;
}

/** one chunk of the FINAL, already-verified answer text. This is
 * the only event that ever carries answer text. */
export interface AnswerDeltaEventData {
  delta: string;
}

export interface ErrorEventData {
  message?: string;
  detail?: string;
}

export type ChatRole = "user" | "assistant";

export interface ChatMessage {
  id: string;
  role: ChatRole;
  text: string;
  /** Original user prompt that produced this assistant answer, used only for anonymous feedback. */
  promptText?: string;
  /** Set once the assistant message has finished streaming. */
  done: boolean;
  meta?: ChatMeta;
  /** most recent `status`/`retrieval`/`model_check` message shown
   * subtly while streaming (cleared once `final` arrives). */
  statusText?: string;
  /** True if the connection to the backend failed while producing this message. */
  offline?: boolean;
}

export type FeedbackLabel = "useful" | "not_useful" | "unsafe" | "did_not_understand";

export interface FeedbackPayload {
  request_id: string;
  message: string;
  answer: string;
  label: FeedbackLabel;
  notes?: string | null;
  answer_source?: string | null;
  intent?: string | null;
  risk_level?: string | null;
  fallback_used?: boolean | null;
  rag_sources?: RagSource[];
  timestamp?: string;
  model_version?: string;
}

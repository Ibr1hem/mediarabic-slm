import { cleanup, render } from "@testing-library/react";
import { afterEach, describe, expect, it } from "vitest";
import DebugPanel from "@/components/DebugPanel";
import type { ChatMeta, RagSource } from "@/lib/types";

afterEach(() => {
  cleanup();
});

const RAG_SOURCE: RagSource = {
  id: "lab_tests_hba1c",
  title: "HbA1c",
  collection: "lab_tests",
  score: 2.4567,
  source: "MediArabic authored seed knowledge v0",
  license: "internal-authored",
  review_status: "approved",
  allowed_use: "education_only",
};

describe("DebugPanel", () => {
  it("renders answer_source (Phase 8.2 provenance)", () => {
    const meta: ChatMeta = {
      answer_source: "model_with_rag_context",
      controlled: false,
      rag_used: true,
    };
    const { container } = render(<DebugPanel meta={meta} />);
    expect(container.textContent).toContain("model_with_rag_context");
  });

  it("renders rag_sources with title/collection/score", () => {
    const meta: ChatMeta = {
      answer_source: "model_with_rag_context",
      rag_used: true,
      rag_sources: [RAG_SOURCE],
    };
    const { container } = render(<DebugPanel meta={meta} />);
    expect(container.textContent).toContain("HbA1c");
    expect(container.textContent).toContain("lab_tests");
    expect(container.textContent).toContain("2.457");
  });

  it("renders the full provenance trace fields", () => {
    const meta: ChatMeta = {
      answer_source: "rag_fallback",
      controlled: false,
      fallback_used: true,
      rag_used: true,
      retrieval_query: "HbA1c السكر التراكمي",
      primary_canonical_term: "HbA1c",
      primary_collection: "lab_tests",
      retrieved_chunks_count: 4,
      used_chunks_count: 1,
      quality_gate_reason: "excessive_repetition",
      model_generation_attempted: true,
      model_generation_skipped_reason: null,
    };
    const { container } = render(<DebugPanel meta={meta} />);
    const text = container.textContent ?? "";
    expect(text).toContain("rag_fallback");
    expect(text).toContain("HbA1c السكر التراكمي");
    expect(text).toContain("HbA1c");
    expect(text).toContain("lab_tests");
    expect(text).toContain("excessive_repetition");
    expect(text).toContain("true");
  });

  it("handles missing provenance gracefully (no meta at all)", () => {
    const { container } = render(<DebugPanel />);
    // Nothing to show -> renders nothing rather than crashing.
    expect(container.textContent).toBe("");
  });

  it("handles a meta object with only the legacy pre-8.2 fields", () => {
    const meta: ChatMeta = { intent: "EXPLAIN_LAB", risk_level: "low" };
    const { container } = render(<DebugPanel meta={meta} />);
    expect(container.textContent).toContain("EXPLAIN_LAB");
    // No provenance fields present -> no crash, no stray "undefined"/"null" text.
    expect(container.textContent).not.toContain("undefined");
    expect(container.textContent).not.toContain("null");
  });

  it("handles controlled responses with no rag_sources without crashing", () => {
    const meta: ChatMeta = {
      answer_source: "controlled_refusal",
      controlled: true,
      fallback_used: false,
      rag_used: false,
      retrieved_chunks_count: 0,
      used_chunks_count: 0,
      rag_sources: [],
      model_generation_attempted: false,
      model_generation_skipped_reason: "controlled_path",
    };
    const { container } = render(<DebugPanel meta={meta} />);
    const text = container.textContent ?? "";
    expect(text).toContain("controlled_refusal");
    expect(text).toContain("controlled_path");
    expect(text).not.toContain("undefined");
  });

  // --- Phase 8.4: model-first development controls + provenance metrics ----

  it("renders answer_mode and model quality metrics", () => {
    const meta: ChatMeta = {
      answer_source: "model_with_rag_context",
      answer_mode: "model_first",
      model_answer_quality_passed: true,
      model_answer_quality_reasons: [],
      model_answer_visible: true,
      model_failed_quality_gate: false,
      fallback_available: true,
      dev_unsafe_for_demo: false,
      served_checkpoint_path: "models/checkpoints/tiny_20m_sft/best.pt",
      served_checkpoint_label: "SFT v0 (continued-trained on the same data used for Phase 4 pretraining)",
    };
    const { container } = render(<DebugPanel meta={meta} />);
    const text = container.textContent ?? "";
    expect(text).toContain("answer_mode");
    expect(text).toContain("model_first");
    expect(text).toContain("model_answer_quality_passed");
    expect(text).toContain("model_answer_visible");
    expect(text).toContain("fallback_available");
    expect(text).toContain("served_checkpoint_label");
    expect(text).toContain("SFT v0");
  });

  it("renders model_answer_quality_reasons and the dev_unsafe_for_demo warning in model_only_dev", () => {
    const meta: ChatMeta = {
      answer_source: "model_stream",
      answer_mode: "model_only_dev",
      model_answer_quality_passed: false,
      model_answer_quality_reasons: ["excessive_repetition", "lacks_meaningful_explanation"],
      model_answer_visible: true,
      model_failed_quality_gate: true,
      fallback_available: true,
      dev_unsafe_for_demo: true,
    };
    const { container } = render(<DebugPanel meta={meta} />);
    const text = container.textContent ?? "";
    expect(text).toContain("model_only_dev");
    expect(text).toContain("excessive_repetition");
    expect(text).toContain("lacks_meaningful_explanation");
    // The prominent warning banner, not just the raw field.
    expect(text).toContain("model_only_dev");
    expect(text).toContain("لم يجتز بوابة الجودة");
  });

  it("handles missing Phase 8.4 metrics gracefully (older/partial payload)", () => {
    const meta: ChatMeta = { answer_source: "rag_fallback", fallback_used: true };
    const { container } = render(<DebugPanel meta={meta} />);
    const text = container.textContent ?? "";
    expect(text).toContain("rag_fallback");
    expect(text).not.toContain("undefined");
    expect(text).not.toContain("null");
    // No dev-mode warning banner when the field is simply absent.
    expect(text).not.toContain("لم يجتز بوابة الجودة");
  });

  // --- Phase 8.18: candidate anchored-generation strategy metadata ---------

  it("renders candidate generation-strategy and concept-resolution fields", () => {
    const meta: ChatMeta = {
      answer_source: "model_with_rag_context",
      generation_strategy: "anchored_prefix_dev",
      anchored_prefix_used: true,
      anchored_prefix_text: "CBC أو صورة الدم الكاملة هو ",
      target_canonical_term: "CBC",
      target_arabic_alias: "صورة الدم الكاملة",
      concept_match_type: "legacy_canonical",
      concept_match_confidence: 1.0,
    };
    const { container } = render(<DebugPanel meta={meta} />);
    const text = container.textContent ?? "";
    expect(text).toContain("anchored_prefix_dev");
    expect(text).toContain("anchored_prefix_used");
    expect(text).toContain("CBC أو صورة الدم الكاملة هو");
    expect(text).toContain("target_canonical_term");
    expect(text).toContain("legacy_canonical");
    expect(text).toContain("1.00");
  });

  it("handles missing candidate-strategy fields gracefully (normal-strategy default)", () => {
    const meta: ChatMeta = { answer_source: "rag_fallback", fallback_used: true };
    const { container } = render(<DebugPanel meta={meta} />);
    const text = container.textContent ?? "";
    expect(text).not.toContain("undefined");
    expect(text).not.toContain("null");
  });

  // --- Phase 8.19: conversation-session provenance ------------------------

  it("renders conversation-session identifiers and history-resolution fields", () => {
    const meta: ChatMeta = {
      answer_source: "model_with_rag_context",
      conversation_id: "11111111-1111-1111-1111-111111111111",
      message_id: "22222222-2222-2222-2222-222222222222",
      conversation_history_used: true,
      history_turns_used: 2,
      resolved_from_history: true,
      history_resolution_confidence: 1.0,
    };
    const { container } = render(<DebugPanel meta={meta} />);
    const text = container.textContent ?? "";
    expect(text).toContain("conversation_id");
    expect(text).toContain("11111111-1111-1111-1111-111111111111");
    expect(text).toContain("resolved_from_history");
    expect(text).toContain("history_turns_used");
    expect(text).toContain("1.00");
  });

  it("handles missing Phase 8.19 conversation fields gracefully", () => {
    const meta: ChatMeta = { answer_source: "rag_fallback" };
    const { container } = render(<DebugPanel meta={meta} />);
    const text = container.textContent ?? "";
    expect(text).not.toContain("undefined");
    expect(text).not.toContain("null");
  });

  it("renders question-understanding fields gracefully", () => {
    const meta: ChatMeta = {
      rewritten_query: "ما معنى تحليل CBC أو صورة الدم الكاملة؟",
      semantic_confidence: 0.92,
      answer_policy: "educational_answer_allowed",
      model_generation_allowed: true,
      detected_entities: [
        {
          text: "سي بي سي",
          canonical: "CBC",
          entity_type: "lab_test",
          confidence: 0.96,
          source: "typo_alias",
        },
      ],
    };
    const { container } = render(<DebugPanel meta={meta} />);
    const text = container.textContent ?? "";
    expect(text).toContain("rewritten_query");
    expect(text).toContain("CBC");
    expect(text).toContain("lab_test");
    expect(text).toContain("educational_answer_allowed");
  });
});

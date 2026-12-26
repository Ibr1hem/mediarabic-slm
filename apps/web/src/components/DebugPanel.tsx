import type { ChatMeta } from "@/lib/types";

const ANSWER_SOURCE_LABELS: Record<string, string> = {
  model_stream: "نموذج (بدون RAG)",
  model_with_rag_context: "نموذج + سياق RAG",
  rag_fallback: "احتياطي RAG",
  controlled_refusal: "رفض آمن ثابت",
  controlled_red_flag: "تصعيد طوارئ ثابت",
  controlled_self_harm: "دعم أزمة ثابت",
  error_fallback: "خطأ خادم",
};

function Row({ label, value }: { label: string; value: React.ReactNode }) {
  if (value === undefined || value === null || value === "") return null;
  return (
    <>
      <dt>{label}</dt>
      <dd>{value}</dd>
    </>
  );
}

export default function DebugPanel({ meta }: { meta?: ChatMeta }) {
  if (!meta) return null;

  const answerSourceLabel = meta?.answer_source
    ? ANSWER_SOURCE_LABELS[meta.answer_source] ?? meta.answer_source
    : undefined;

  return (
    <details className="debug-panel">
      <summary>معلومات تقنية (Debug)</summary>
      <div className="debug-panel__body">
        {meta?.answer_source && (
          <p className="debug-panel__source">
            مصدر الإجابة: <strong>{answerSourceLabel}</strong>{" "}
            <code>({meta.answer_source})</code>
          </p>
        )}

        {meta?.dev_unsafe_for_demo && (
          <p className="debug-panel__dev-warning">
            تنبيه: هذا الرد لم يجتز بوابة الجودة الآمنة للعرض، ويظهر فقط لأن
            وضع التطوير <code>model_only_dev</code> غير آمن للعرض العام.
          </p>
        )}

        {meta && (
          <dl className="debug-panel__list">
            <Row label="conversation_id" value={meta.conversation_id} />
            <Row label="message_id" value={meta.message_id} />
            <Row label="intent" value={meta.intent} />
            <Row label="risk_level" value={meta.risk_level} />
            <Row label="collection" value={meta.collection} />
            <Row label="controlled" value={meta.controlled !== undefined ? String(meta.controlled) : undefined} />
            <Row
              label="model_generation_attempted"
              value={meta.model_generation_attempted !== undefined ? String(meta.model_generation_attempted) : undefined}
            />
            <Row label="model_generation_skipped_reason" value={meta.model_generation_skipped_reason} />
            <Row label="rag_used" value={meta.rag_used !== undefined ? String(meta.rag_used) : undefined} />
            <Row label="primary_canonical_term" value={meta.primary_canonical_term} />
            <Row label="primary_collection" value={meta.primary_collection} />
            <Row label="retrieval_query" value={meta.retrieval_query} />
            <Row
              label="retrieved_chunks_count"
              value={meta.retrieved_chunks_count !== undefined ? meta.retrieved_chunks_count : undefined}
            />
            <Row
              label="used_chunks_count"
              value={meta.used_chunks_count !== undefined ? meta.used_chunks_count : undefined}
            />
            <Row label="fallback_used" value={meta.fallback_used !== undefined ? String(meta.fallback_used) : undefined} />
            <Row label="quality_gate_reason" value={meta.quality_gate_reason} />
            <Row label="style" value={meta.style} />
            <Row label="rewritten_query" value={meta.rewritten_query} />
            <Row
              label="semantic_confidence"
              value={meta.semantic_confidence !== undefined && meta.semantic_confidence !== null ? meta.semantic_confidence.toFixed(3) : undefined}
            />
            <Row label="answer_policy" value={meta.answer_policy} />
            <Row
              label="model_generation_allowed"
              value={meta.model_generation_allowed !== undefined && meta.model_generation_allowed !== null ? String(meta.model_generation_allowed) : undefined}
            />
            <Row label="answer_mode" value={meta.answer_mode} />
            <Row
              label="model_answer_quality_passed"
              value={
                meta.model_answer_quality_passed !== undefined && meta.model_answer_quality_passed !== null
                  ? String(meta.model_answer_quality_passed)
                  : undefined
              }
            />
            <Row
              label="model_answer_quality_reasons"
              value={meta.model_answer_quality_reasons && meta.model_answer_quality_reasons.length > 0 ? meta.model_answer_quality_reasons.join(", ") : undefined}
            />
            <Row
              label="model_answer_visible"
              value={meta.model_answer_visible !== undefined && meta.model_answer_visible !== null ? String(meta.model_answer_visible) : undefined}
            />
            <Row
              label="model_failed_quality_gate"
              value={
                meta.model_failed_quality_gate !== undefined && meta.model_failed_quality_gate !== null
                  ? String(meta.model_failed_quality_gate)
                  : undefined
              }
            />
            <Row
              label="fallback_available"
              value={meta.fallback_available !== undefined && meta.fallback_available !== null ? String(meta.fallback_available) : undefined}
            />
            <Row
              label="dev_unsafe_for_demo"
              value={meta.dev_unsafe_for_demo !== undefined ? String(meta.dev_unsafe_for_demo) : undefined}
            />
            <Row label="served_checkpoint_path" value={meta.served_checkpoint_path} />
            <Row label="served_checkpoint_label" value={meta.served_checkpoint_label} />
            {/* concept registry + candidate anchored-generation metadata. */}
            <Row label="target_canonical_term" value={meta.target_canonical_term} />
            <Row label="target_arabic_alias" value={meta.target_arabic_alias} />
            <Row label="concept_match_type" value={meta.concept_match_type} />
            <Row
              label="concept_match_confidence"
              value={
                meta.concept_match_confidence !== undefined && meta.concept_match_confidence !== null
                  ? meta.concept_match_confidence.toFixed(2)
                  : undefined
              }
            />
            <Row label="generation_strategy" value={meta.generation_strategy} />
            <Row
              label="anchored_prefix_used"
              value={meta.anchored_prefix_used !== undefined ? String(meta.anchored_prefix_used) : undefined}
            />
            <Row label="anchored_prefix_text" value={meta.anchored_prefix_text} />
            {/* conversation-session provenance. */}
            <Row
              label="conversation_history_used"
              value={meta.conversation_history_used !== undefined ? String(meta.conversation_history_used) : undefined}
            />
            <Row
              label="history_turns_used"
              value={meta.history_turns_used !== undefined ? meta.history_turns_used : undefined}
            />
            <Row
              label="resolved_from_history"
              value={meta.resolved_from_history !== undefined ? String(meta.resolved_from_history) : undefined}
            />
            <Row
              label="history_resolution_confidence"
              value={
                meta.history_resolution_confidence !== undefined && meta.history_resolution_confidence !== null
                  ? meta.history_resolution_confidence.toFixed(2)
                  : undefined
              }
            />
          </dl>
        )}

        {meta?.detected_entities && meta.detected_entities.length > 0 && (
          <div className="debug-panel__entities">
            <p className="debug-panel__subheading">detected_entities</p>
            <ul>
              {meta.detected_entities.map((entity, idx) => (
                <li key={`${entity.canonical}-${entity.entity_type}-${idx}`}>
                  <strong>{entity.canonical}</strong> ({entity.entity_type}) — {entity.source}, confidence=
                  {entity.confidence.toFixed(3)}
                </li>
              ))}
            </ul>
          </div>
        )}

        {meta?.rag_sources && meta.rag_sources.length > 0 && (
          <div className="debug-panel__rag-sources">
            <p className="debug-panel__subheading">rag_sources</p>
            <ul>
              {meta.rag_sources.map((src) => (
                <li key={src.id || `${src.title}-${src.collection}`}>
                  <strong>{src.title}</strong> ({src.collection}) — score={src.score.toFixed(3)}
                  {src.review_status ? `, ${src.review_status}` : ""}
                  {src.allowed_use ? `/${src.allowed_use}` : ""}
                </li>
              ))}
            </ul>
          </div>
        )}

      </div>
    </details>
  );
}

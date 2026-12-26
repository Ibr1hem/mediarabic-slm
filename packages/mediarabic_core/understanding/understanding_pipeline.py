"""Question-understanding pipeline."""

from __future__ import annotations

from .entity_linker import link_entities
from .normalizer import detect_language_style, normalize_question
from .query_rewriter import rewrite_query
from .schemas import QuestionUnderstanding
from .semantic_matcher import match_semantics


def understand_question(text: str) -> QuestionUnderstanding:
    original = text or ""
    normalized = normalize_question(original)
    language_style = detect_language_style(original, normalized)
    entities = link_entities(original, normalized)
    semantics = match_semantics(normalized, entities)
    intents = semantics["intent_candidates"]
    top_intent = intents[0].intent if intents else "GENERAL_HEALTH_EDUCATION"
    rewritten = rewrite_query(original, entities, semantics["answer_policy"], top_intent)

    ambiguity: list[str] = []
    needs_clarification = False
    if not normalized.strip():
        ambiguity.append("empty_or_blank_question")
        needs_clarification = True
    elif semantics["confidence"] < 0.5:
        ambiguity.append("low_confidence")
        needs_clarification = True

    answer_policy = semantics["answer_policy"]
    if needs_clarification and answer_policy == "educational_answer_allowed":
        answer_policy = "clarify_first"

    return QuestionUnderstanding(
        original_text=original,
        normalized_text=normalized,
        rewritten_query=rewritten,
        language_style=language_style,  # type: ignore[arg-type]
        detected_entities=entities,
        intent_candidates=intents,
        risk_signals=semantics["risk_signals"],
        unsafe_signals=semantics["unsafe_signals"],
        ambiguity=ambiguity,
        needs_clarification=needs_clarification,
        recommended_collections=semantics["recommended_collections"],
        answer_policy=answer_policy,  # type: ignore[arg-type]
        model_generation_allowed=semantics["model_generation_allowed"] and not needs_clarification,
        confidence=semantics["confidence"],
        notes=["safety_override_first", "structured_metadata_not_chain_of_thought"],
    )

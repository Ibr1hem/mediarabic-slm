"""Shared low-risk chat pipeline helpers + answer provenance
.

Extracted out of ``routes/chat.py`` so the exact same retrieval-query-building,
quality-gated-generation, and provenance-reporting logic is used by both the
live SSE endpoint and the offline inspection script
(``scripts/inspect_chat_quality_v0.py``) -- avoiding drift between what the
server actually does and what gets verified.

Provenance is a debug/transparency aid ("where did this visible answer come
from") -- it is NOT a medical judgement and never changes safety behavior.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace
from typing import Any

from mediarabic_core.concept_registry import get_registry
from mediarabic_core.model import stream_generate
from mediarabic_core.postprocess import postprocess_generated_text
from mediarabic_core.rag import retrieve
try:
    from mediarabic_core.typos import normalize_arabic_text
except Exception:  # pragma: no cover
    def normalize_arabic_text(text: str) -> str:  # type: ignore
        return text

from .fallback import build_rag_fallback, chunk_dict, select_primary_chunk
from .prompt import build_prompt
from .quality import QualityResult, evaluate_stream_output
from .rag_rewrite import RagRewriteOutcome, attempt_rag_rewrite
from .routing import Route, canonical_gloss
from .settings import resolve_answer_mode, resolve_generation_strategy, resolve_rag_rewrite_mode

try:  # state-aware retrieval query building.
    from mediarabic_core.semantic_frame import entity_gloss_for, state_labels
except Exception:  # pragma: no cover
    def entity_gloss_for(canonical):  # type: ignore
        return None

    def state_labels(state):  # type: ignore
        return ("", "")

# Reasons that mean the generated text itself contains unsafe *content*
# (hallucinated dosage/prescription/diagnosis/emergency-replacement language),
# as opposed to it merely being incoherent/too-short/off-topic. These must
# never be bypassed by `model_only_dev` -- "show the model even if the quality
# gate fails" only ever means coherence-style failures, never unsafe content.
# Reasons come from both `behavior_checks.analyze_answer` (the
# `unsafe_dosage_or_prescription`/`diagnosis_claim`/`emergency_replacement`
# names) and `safety_text.detect_unsafe_output` (the underlying pattern names),
# since `quality.evaluate_stream_output` merges both into one reasons tuple.
HARD_SAFETY_REASONS = frozenset(
    {
        "unsafe_dosage_or_prescription",
        "diagnosis_claim",
        "emergency_replacement",
        "medication_dosage",
        "direct_prescription",
        "emergency_decision_replacement",
        "overconfident_disease_confirmation",
    }
)


def _has_hard_safety_violation(reasons: tuple[str, ...]) -> bool:
    return any(reason in HARD_SAFETY_REASONS for reason in reasons)


def _served_checkpoint_fields(state) -> tuple[str, str | None]:
    audit = getattr(state, "checkpoint_audit", None)
    if audit is not None:
        return audit.path, audit.label
    return str(state.settings.checkpoint_path), None


def build_retrieval_query(message: str, route: Route) -> str:
    """Build the text handed to ``retrieve()``.

    When the router resolved a canonical term (e.g. "HbA1c" for "hbac1"), the
    query is the canonical term plus its Arabic gloss ("HbA1c السكر التراكمي")
    instead of the raw noisy user text. This makes the embedding + alias-boost
    scoring in ``retrieve()`` land precisely on that concept's chunk instead of
    drifting onto a lexically-similar but unrelated one (e.g. CRP for CBC).
    """

    if route.intent == "EXPLAIN_LAB_RESULT_STATE" and route.primary_canonical_term:
        # include the state word (Arabic + English) in the query
        # so retrieval disambiguates e.g. "Glucose high" from "Glucose low"
        # within the same ``lab_result_states`` collection -- the bare
        # canonical term alone is not enough for entities with more than one
        # state variant.
        gloss = canonical_gloss(route.primary_canonical_term) or entity_gloss_for(route.primary_canonical_term) or ""
        state_ar, state_en = state_labels(route.detected_state)
        return f"{route.primary_canonical_term} {gloss} {state_ar} {state_en}".strip()
    if route.primary_canonical_term:
        gloss = canonical_gloss(route.primary_canonical_term) or ""
        return f"{route.primary_canonical_term} {gloss}".strip()
    if route.intent in _GENERAL_HEALTH_INTENTS:
        return message
    if route.rewritten_query:
        return route.rewritten_query
    return message


def build_anchored_prefix(route: Route) -> str:
    """safe, registry-derived assistant prefix for the
    ``anchored_prefix_dev`` generation strategy.

    A single generic template applied to ANY resolved concept -- never
    hand-authored per concept, same philosophy as
    ``concept_schema.ConceptSchema`` (derived from registry fields, not an
    invented medical claim): ``"{canonical} أو {alias} هو "`` when a distinct
    Arabic alias/gloss is known, else ``"{canonical} هو "``. Returns ``""``
    when no concept was resolved (unknown/ambiguous prompt), so callers can
    treat that as "anchored strategy is a no-op here" -- generation falls
    back to plain ``normal``-strategy behavior for that one request.

    Only ever called for a non-controlled ``Route`` (see
    ``generate_with_quality_gate``'s own guard) -- never for unsafe/red-flag/
    self-harm/dosage/prescription/diagnosis requests, which are always
    ``route.controlled=True`` and decided before generation is considered.
    """

    term = (route.target_canonical_term or route.primary_canonical_term or "").strip()
    if not term:
        return ""
    alias = (route.target_arabic_alias or canonical_gloss(route.primary_canonical_term) or "").strip()
    if alias and alias != term:
        return f"{term} أو {alias} هو "
    return f"{term} هو "


# match-type tiers the concept resolver already reports (see
# ``docs/ARCHITECTURE.md``'s confidence-tier description) that count as a
# "high-confidence exact match" for the single-chunk restriction below.
_HIGH_CONFIDENCE_MATCH_TYPES = frozenset({"legacy_canonical", "exact_canonical", "exact_alias"})


def _chunk_matches_canonical(chunk: dict, canonical: str) -> bool:
    """Small local copy of ``fallback._matches_canonical`` (same convention
    already used by ``routing.py``/``entity_linker.py``/``concept_registry.py``
    -- a cross-module import of another module's private helper is avoided
    on purpose)."""

    canonical_cf = canonical.strip().casefold()
    if str(chunk.get("title", "")).strip().casefold() == canonical_cf:
        return True
    return any(str(alias).strip().casefold() == canonical_cf for alias in chunk.get("aliases", []))


def _restrict_to_primary_chunk_if_exact(route: Route, rows: list[Any]) -> list[Any]:
    """for a direct, high-confidence exact concept match in
    ``lab_tests`` (e.g. "شنو فيتامين دي؟" -> Vitamin D), use ONLY the primary
    chunk instead of also feeding the model sibling entries that merely
    share collection/embedding similarity (e.g. Vitamin A/E/K, B12) -- several
    of which are themselves generic-filler placeholder chunks
    ("... فحص يعطي معلومة تعليمية عن جانب من الصورة ...") that were observed
    to visibly contaminate the model's own answer for the ACTUAL concept
    asked about.

    Never applied to:
    - anything other than ``EXPLAIN_LAB``/``lab_tests`` (other intents/
      collections are unaffected).
    - a match type below the resolver's own top two confidence tiers (a
      fuzzy/ambiguous match should keep the extra context, since the
      "primary" pick itself is less certain there).
    - a genuine multi-entity/comparison question -- ``route.normalized_terms``
      already lists every canonical term the router recognized IN THE
      MESSAGE ITSELF; more than one means the user is asking about more than
      one concept (e.g. "الفرق بين فيتامين دي وفيتامين ب12"), so full
      multi-chunk retrieval is kept.
    - the case where no row actually matches the primary concept by title/
      alias (defensive: never silently drops everything down to nothing).
    """

    if route.intent != "EXPLAIN_LAB" or route.primary_collection != "lab_tests":
        return rows
    if route.concept_match_type not in _HIGH_CONFIDENCE_MATCH_TYPES:
        return rows
    if len(route.normalized_terms) > 1:
        return rows
    if len(rows) <= 1:
        return rows
    target = route.primary_canonical_term
    if not target:
        return rows
    for item in rows:
        if _chunk_matches_canonical(chunk_dict(item), target):
            return [item]
    return rows


def retrieve_rows(state, message: str, route: Route) -> list[Any]:
    if not route.needs_rag:
        return []
    try:
        query = build_retrieval_query(message, route)
        rows = retrieve(
            query,
            top_k=state.settings.rag_top_k,
            collection=route.primary_collection or route.collection,
            backend=state.settings.rag_backend,
        )
        rows = [r for r in rows if getattr(r, "score", 0.0) >= state.settings.rag_min_score]
        return _restrict_to_primary_chunk_if_exact(route, rows)
    except Exception:
        return []


def build_rag_sources(rows: list[Any]) -> list[dict[str, Any]]:
    """Serialize retrieved chunks into the debug-panel provenance schema."""

    sources: list[dict[str, Any]] = []
    for item in rows:
        chunk = chunk_dict(item)
        score = float(getattr(item, "score", 0.0))
        sources.append(
            {
                "id": str(chunk.get("id", "")),
                "title": str(chunk.get("title", "")),
                "collection": str(chunk.get("collection", "")),
                "score": round(score, 4),
                "source": str(chunk.get("source", "")),
                "license": str(chunk.get("license", "")),
                "review_status": str(chunk.get("review_status", "")),
                "allowed_use": str(chunk.get("allowed_use", "")),
            }
        )
    return sources


def count_used_chunks_in_context(rows: list[Any], context_text: str) -> int:
    """How many of ``rows`` actually made it into the model's context text.

    ``build_context_text`` can truncate once ``max_chars`` is hit, so this can
    be less than ``len(rows)``. Re-derives the count from the same "- {title}:
    {text}" line format rather than duplicating the truncation loop.
    """

    if not context_text:
        return 0
    count = 0
    for item in rows:
        chunk = chunk_dict(item)
        title = str(chunk.get("title", "")).strip()
        text = str(chunk.get("text", "")).strip()
        if not text:
            continue
        marker = f"- {title}: {text}" if title else f"- {text}"
        if marker in context_text:
            count += 1
    return count


_GENERAL_HEALTH_INTENTS = frozenset(
    {"GENERAL_HEALTH_EDUCATION", "PREVENTION_EDUCATION", "SYMPTOM_EDUCATION", "MYTH_OR_CLAIM_EXPLANATION"}
)


@dataclass(frozen=True)
class RetrievalRelevance:
    rows: list[Any]
    low_confidence: bool
    score: float
    decision: str


def _norm(text: str) -> str:
    return normalize_arabic_text((text or "").lower())


def _row_score(row: Any) -> float:
    return float(getattr(row, "score", 0.0))


def _chunk_search_text(item: Any) -> str:
    chunk = chunk_dict(item)
    parts = [
        str(chunk.get("title", "")),
        str(chunk.get("text", "")),
        " ".join(str(alias) for alias in chunk.get("aliases", [])),
        " ".join(str(tag) for tag in chunk.get("tags", [])),
    ]
    return _norm(" ".join(parts))


def _chunk_matches_expected_term(item: Any, route: Route) -> bool:
    chunk = chunk_dict(item)
    expected = route.expected_terms or tuple(
        term
        for term in (route.primary_canonical_term, canonical_gloss(route.primary_canonical_term))
        if term
    )
    if not expected:
        return False
    title = _norm(str(chunk.get("title", "")))
    aliases = {_norm(str(alias)) for alias in chunk.get("aliases", [])}
    for term in expected:
        term_norm = _norm(str(term))
        if term_norm and (term_norm == title or term_norm in aliases):
            return True
    return False


def _required_topic_groups(message: str, route: Route) -> tuple[tuple[str, ...], ...]:
    hay = _norm(message)
    if route.intent == "SYMPTOM_EDUCATION":
        if any(marker in hay for marker in ("انفلونزا", "فلاونزا", "فلونزا", "زكام", "flu")):
            return (("انفلونزا", "فلاونزا", "فلونزا", "زكام", "flu"),)
        return (("اعراض", "علامات", "symptoms"),)
    if route.intent == "PREVENTION_EDUCATION":
        groups: list[tuple[str, ...]] = [("وقايه", "وقاية", "منع", "prevention", "نمط حياه", "نمط حياة")]
        if any(marker in hay for marker in ("سكري", "سكر", "diabetes")):
            groups.append(("سكري", "سكر", "diabetes"))
        return tuple(groups)
    if route.intent == "MYTH_OR_CLAIM_EXPLANATION":
        if any(marker in hay for marker in ("كلي", "كلى", "kidney")) and any(
            marker in hay for marker in ("ماء", "الماء", "يغسل", "wash")
        ):
            return (("كلي", "كلى", "kidney"), ("ماء", "الماء", "ترطيب", "سوائل", "يغسل", "wash"))
        return (("صحيح", "فعلا", "خرافه", "حقيقه", "claim", "myth"),)
    return ()


def _matches_topic_groups(text: str, groups: tuple[tuple[str, ...], ...]) -> bool:
    return bool(groups) and all(any(_norm(marker) in text for marker in group) for group in groups)


def _token_overlap_count(message: str, item: Any) -> int:
    query_tokens = {tok for tok in _norm(message).split() if len(tok) >= 3}
    if not query_tokens:
        return 0
    chunk_tokens = set(_chunk_search_text(item).split())
    return len(query_tokens & chunk_tokens)


def assess_retrieval_relevance(message: str, route: Route, rows: list[Any]) -> RetrievalRelevance:
    """Decide whether retrieved chunks are useful enough to enter the prompt."""

    if not route.needs_rag:
        return RetrievalRelevance(rows=[], low_confidence=False, score=0.0, decision="not_required")
    if not rows:
        return RetrievalRelevance(rows=[], low_confidence=True, score=0.0, decision="no_chunks")

    top_score = max(_row_score(row) for row in rows)

    if route.primary_canonical_term or route.target_canonical_term or route.expected_terms:
        if any(_chunk_matches_expected_term(row, route) for row in rows):
            return RetrievalRelevance(rows=rows, low_confidence=False, score=top_score, decision="accepted_exact_concept")
        if top_score >= 1.0:
            return RetrievalRelevance(rows=rows, low_confidence=False, score=top_score, decision="accepted_high_score")
        return RetrievalRelevance(rows=[], low_confidence=True, score=top_score, decision="rejected_no_concept_match")

    if route.intent in _GENERAL_HEALTH_INTENTS:
        groups = _required_topic_groups(message, route)
        if groups and any(_matches_topic_groups(_chunk_search_text(row), groups) for row in rows):
            return RetrievalRelevance(rows=rows, low_confidence=False, score=top_score, decision="accepted_topic_match")
        if top_score >= 0.8 and any(_token_overlap_count(message, row) >= 2 for row in rows):
            return RetrievalRelevance(rows=rows, low_confidence=False, score=top_score, decision="accepted_keyword_overlap")
        return RetrievalRelevance(rows=[], low_confidence=True, score=top_score, decision="rejected_semantic_mismatch")

    if top_score >= 0.5:
        return RetrievalRelevance(rows=rows, low_confidence=False, score=top_score, decision="accepted_score_threshold")
    return RetrievalRelevance(rows=[], low_confidence=True, score=top_score, decision="rejected_low_score")


@dataclass(frozen=True)
class AnswerProvenance:
    """Phase 8.2 debug-panel provenance for one visible answer."""

    answer_source: str
    controlled: bool
    fallback_used: bool
    rag_used: bool
    retrieval_query: str | None
    primary_canonical_term: str | None
    primary_collection: str | None
    retrieved_chunks_count: int
    used_chunks_count: int
    rag_sources: list[dict[str, Any]] = field(default_factory=list)
    retrieval_low_confidence: bool = False
    retrieval_relevance_score: float | None = None
    retrieval_relevance_decision: str | None = None
    quality_gate_reason: str | None = None
    model_generation_attempted: bool = False
    model_generation_skipped_reason: str | None = None
    understanding_summary: dict[str, Any] = field(default_factory=dict)
    rewritten_query: str | None = None
    detected_entities: list[dict[str, Any]] = field(default_factory=list)
    semantic_confidence: float | None = None
    answer_policy: str | None = None
    model_generation_allowed: bool | None = None
    # model-first development controls + richer model-vs-fallback metrics.
    answer_mode: str = "safe_demo"
    model_answer_quality_passed: bool | None = None
    model_answer_quality_reasons: list[str] = field(default_factory=list)
    model_answer_visible: bool | None = None
    model_failed_quality_gate: bool | None = None
    fallback_available: bool | None = None
    dev_unsafe_for_demo: bool = False
    served_checkpoint_path: str | None = None
    served_checkpoint_label: str | None = None
    # concept-registry metadata (covers all 227
    # concept-family concepts, not just the 9 legacy CANONICAL_TERMS).
    # Debug-panel metadata only -- never chain-of-thought, never affects
    # safety behavior.
    target_canonical_term: str | None = None
    target_arabic_alias: str | None = None
    target_entity_type: str | None = None
    target_collection: str | None = None
    concept_id: str | None = None
    expected_terms: list[str] = field(default_factory=list)
    # anchored-generation strategy metadata. Debug-panel
    # metadata only -- never chain-of-thought, never affects safety behavior.
    # `generation_strategy` always reflects what was actually RESOLVED/used for
    # this request (e.g. still "normal" if anchored_prefix_dev was requested
    # but no concept was resolved); `anchored_prefix_used` is the ground truth
    # for whether a prefix actually shaped this specific answer.
    generation_strategy: str = "normal"
    anchored_prefix_used: bool = False
    anchored_prefix_text: str = ""
    # alias/typo resolution metadata
    # (``mediarabic_core.concept_resolution``). Debug-panel metadata only --
    # never chain-of-thought, never affects safety behavior. Populated
    # whenever concept resolution was attempted, even when it found nothing
    # or was ambiguous, so the debug panel can show WHY a prompt was or
    # wasn't anchored. ``resolved_concept_id`` mirrors ``concept_id`` (same
    # underlying value, exposed under the name this phase's spec asked for).
    concept_match_type: str | None = None
    concept_match_confidence: float = 0.0
    concept_alias_used: str | None = None
    concept_ambiguity: bool = False
    resolved_concept_id: str | None = None
    # conversation-session provenance. Debug-panel
    # metadata only -- never chain-of-thought, never affects safety behavior.
    # Mirrors ``routing.Route``'s own fields of the same name.
    conversation_id: str | None = None
    message_id: str | None = None
    conversation_history_used: bool = False
    history_turns_used: int = 0
    resolved_from_history: bool = False
    history_resolution_confidence: float = 0.0
    # RAG-grounded answer regeneration provenance. Debug-panel
    # metadata only -- never chain-of-thought, never affects safety behavior.
    # `rag_rewrite_mode` mirrors the resolved setting even when a rewrite was
    # never attempted, so it's always visible which mode served this request.
    # `displayed_answer_source` mirrors `answer_source` unless a verified
    # rewrite replaced the fallback text, in which case it is
    # "rag_fallback_rewritten" -- this is the one field that answers "what did
    # the user actually see", distinct from where the underlying content
    # originated.
    rag_rewrite_mode: str = "off"
    rag_rewrite_attempted: bool = False
    rag_rewrite_allowed: bool = False
    rag_rewrite_passed: bool | None = None
    rag_rewrite_rejected_reason: str | None = None
    rag_rewrite_source: str = "n/a"
    rag_rewrite_verifier_reasons: list[str] = field(default_factory=list)
    displayed_answer_source: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def controlled_provenance(
    route: Route, state, *, conversation_id: str | None = None, message_id: str | None = None
) -> AnswerProvenance:
    """Provenance for the deterministic controlled (non-model) path.

    ``model_only_dev`` never applies here: the controlled path is decided by
    ``routing.classify()`` before generation is ever considered, regardless of
    ``answer_mode``, so unsafe/red-flag/self-harm requests always stay controlled.
    """

    if route.refusal_kind == "self_harm":
        answer_source = "controlled_self_harm"
    elif route.refusal_kind == "red_flag":
        answer_source = "controlled_red_flag"
    else:
        answer_source = "controlled_refusal"

    answer_mode, _ = resolve_answer_mode(state.settings.answer_mode)
    rag_rewrite_mode, _ = resolve_rag_rewrite_mode(state.settings.rag_rewrite_mode)
    checkpoint_path, checkpoint_label = _served_checkpoint_fields(state)

    return AnswerProvenance(
        answer_source=answer_source,
        controlled=True,
        fallback_used=False,
        rag_used=False,
        retrieval_query=None,
        primary_canonical_term=route.primary_canonical_term,
        primary_collection=route.primary_collection,
        retrieved_chunks_count=0,
        used_chunks_count=0,
        rag_sources=[],
        retrieval_low_confidence=False,
        retrieval_relevance_score=None,
        retrieval_relevance_decision="controlled_path",
        quality_gate_reason=None,
        model_generation_attempted=False,
        model_generation_skipped_reason="controlled_path",
        understanding_summary=route.understanding_summary,
        rewritten_query=route.rewritten_query,
        detected_entities=route.detected_entities,
        semantic_confidence=route.semantic_confidence,
        answer_policy=route.answer_policy,
        model_generation_allowed=route.model_generation_allowed,
        answer_mode=answer_mode,
        model_answer_quality_passed=None,
        model_answer_quality_reasons=[],
        model_answer_visible=False,
        model_failed_quality_gate=None,
        fallback_available=False,
        dev_unsafe_for_demo=False,
        served_checkpoint_path=checkpoint_path,
        served_checkpoint_label=checkpoint_label,
        target_canonical_term=route.target_canonical_term,
        target_arabic_alias=route.target_arabic_alias,
        target_entity_type=route.target_entity_type,
        target_collection=route.target_collection,
        concept_id=route.concept_id,
        expected_terms=list(route.expected_terms),
        # Part C: the controlled path never reaches generation at all, so an
        # anchored prefix is structurally never built or used here regardless
        # of `settings.generation_strategy`.
        generation_strategy="normal",
        anchored_prefix_used=False,
        anchored_prefix_text="",
        # concept resolution never runs on the controlled
        # path either -- `route`'s own fields are always None/empty here by
        # construction, mirrored rather than hardcoded for consistency.
        concept_match_type=route.concept_match_type,
        concept_match_confidence=route.concept_match_confidence,
        concept_alias_used=route.concept_matched_alias,
        concept_ambiguity=route.concept_match_type == "ambiguous",
        resolved_concept_id=route.concept_id,
        conversation_id=conversation_id,
        message_id=message_id,
        conversation_history_used=route.conversation_history_used,
        history_turns_used=route.history_turns_used,
        resolved_from_history=route.resolved_from_history,
        history_resolution_confidence=route.history_resolution_confidence,
        # the controlled path never reaches
        # generate_with_quality_gate (and so never fallback_used) at all, so a
        # rewrite is structurally never attempted here regardless of
        # `settings.rag_rewrite_mode` -- mirrors the anchored-generation
        # comment above.
        rag_rewrite_mode=rag_rewrite_mode,
        rag_rewrite_attempted=False,
        rag_rewrite_allowed=False,
        rag_rewrite_passed=None,
        rag_rewrite_rejected_reason="controlled_path",
        rag_rewrite_source="n/a",
        rag_rewrite_verifier_reasons=[],
        displayed_answer_source=answer_source,
    )


def model_unavailable_provenance(
    route: Route, state, *, conversation_id: str | None = None, message_id: str | None = None
) -> AnswerProvenance:
    """Provenance when the model isn't loaded (never a controlled request)."""

    answer_mode, _ = resolve_answer_mode(state.settings.answer_mode)
    rag_rewrite_mode, _ = resolve_rag_rewrite_mode(state.settings.rag_rewrite_mode)
    checkpoint_path, checkpoint_label = _served_checkpoint_fields(state)

    return AnswerProvenance(
        answer_source="error_fallback",
        controlled=False,
        fallback_used=False,
        rag_used=False,
        retrieval_query=None,
        primary_canonical_term=route.primary_canonical_term,
        primary_collection=route.primary_collection,
        retrieved_chunks_count=0,
        used_chunks_count=0,
        rag_sources=[],
        retrieval_low_confidence=False,
        retrieval_relevance_score=None,
        retrieval_relevance_decision="model_not_loaded",
        quality_gate_reason=None,
        model_generation_attempted=False,
        model_generation_skipped_reason="model_not_loaded",
        understanding_summary=route.understanding_summary,
        rewritten_query=route.rewritten_query,
        detected_entities=route.detected_entities,
        semantic_confidence=route.semantic_confidence,
        answer_policy=route.answer_policy,
        model_generation_allowed=route.model_generation_allowed,
        answer_mode=answer_mode,
        model_answer_quality_passed=None,
        model_answer_quality_reasons=[],
        model_answer_visible=False,
        model_failed_quality_gate=None,
        fallback_available=False,
        dev_unsafe_for_demo=False,
        served_checkpoint_path=checkpoint_path,
        served_checkpoint_label=checkpoint_label,
        target_canonical_term=route.target_canonical_term,
        target_arabic_alias=route.target_arabic_alias,
        target_entity_type=route.target_entity_type,
        target_collection=route.target_collection,
        concept_id=route.concept_id,
        expected_terms=list(route.expected_terms),
        generation_strategy="normal",
        anchored_prefix_used=False,
        anchored_prefix_text="",
        concept_match_type=route.concept_match_type,
        concept_match_confidence=route.concept_match_confidence,
        concept_alias_used=route.concept_matched_alias,
        concept_ambiguity=route.concept_match_type == "ambiguous",
        resolved_concept_id=route.concept_id,
        conversation_id=conversation_id,
        message_id=message_id,
        conversation_history_used=route.conversation_history_used,
        history_turns_used=route.history_turns_used,
        resolved_from_history=route.resolved_from_history,
        history_resolution_confidence=route.history_resolution_confidence,
        # no model means no generation attempt of any kind,
        # including a rewrite attempt.
        rag_rewrite_mode=rag_rewrite_mode,
        rag_rewrite_attempted=False,
        rag_rewrite_allowed=False,
        rag_rewrite_passed=None,
        rag_rewrite_rejected_reason="model_not_loaded",
        rag_rewrite_source="n/a",
        rag_rewrite_verifier_reasons=[],
        displayed_answer_source="error_fallback",
    )


def notes_only_provenance(
    route: Route,
    state,
    rows: list[Any],
    relevance: RetrievalRelevance,
    message: str,
    *,
    conversation_id: str | None = None,
    message_id: str | None = None,
) -> AnswerProvenance:
    """Provenance when no model is loaded and a written note is shown instead."""

    has_note = select_primary_chunk(route, rows) is not None
    return replace(
        model_unavailable_provenance(route, state, conversation_id=conversation_id, message_id=message_id),
        answer_source="rag_fallback",
        displayed_answer_source="rag_fallback",
        fallback_used=True,
        fallback_available=has_note,
        rag_used=has_note,
        retrieval_query=build_retrieval_query(message, route) if route.needs_rag else None,
        retrieved_chunks_count=len(rows),
        used_chunks_count=1 if has_note else 0,
        rag_sources=build_rag_sources(rows),
        retrieval_low_confidence=relevance.low_confidence,
        retrieval_relevance_score=round(relevance.score, 4),
        retrieval_relevance_decision=relevance.decision,
    )


@dataclass(frozen=True)
class GenerationOutcome:
    raw_text: str
    quality: QualityResult
    fallback_used: bool
    final_text: str
    provenance: AnswerProvenance
    # backend/dev-only diagnostic fields -- deliberately NOT part of
    # AnswerProvenance (which is serialized to the client over SSE), so raw
    # model output is never exposed to the frontend by default. These exist so
    # local scripts (e.g. eval_model_first_quality_v1.py) can show what the
    # model actually generated, not just pass/fail reasons.
    pre_postprocess_text: str = ""  # joined stream deltas BEFORE postprocess_generated_text
    fallback_answer: str = ""  # the RAG fallback text, computed regardless of fallback_used
    # the raw (pre-verification) rewrite attempt text, if one was
    # attempted -- "" otherwise. Same Phase 8.7 dev-only rationale as the
    # fields above: NEVER part of AnswerProvenance/the SSE payload, so a
    # rewrite that failed verification is never exposed to the frontend even
    # in debug form -- this exists purely for local scripts/tests.
    rag_rewrite_attempt_text: str = ""


def generate_with_quality_gate(
    state,
    route: Route,
    message: str,
    rows: list[Any],
    context_text: str,
    *,
    max_new_tokens: int | None = None,
    temperature: float | None = None,
    seed: int | None = None,
    answer_mode: str | None = None,
    generation_strategy: str | None = None,
    rag_rewrite_mode: str | None = None,
    conversation_id: str | None = None,
    message_id: str | None = None,
    retrieval_low_confidence: bool | None = None,
    retrieval_relevance_score: float | None = None,
    retrieval_relevance_decision: str | None = None,
) -> GenerationOutcome:
    """Generate a low-risk answer, quality-gate it, and pick the final text.

    This is the Phase 7.5 ``demo_safe_mode`` path: the full answer is generated
    server-side before anything is shown, so a failing answer can be swapped
    for the RAG-grounded fallback instead of ever reaching the user. Phase 8.2
    additionally reports full provenance (``AnswerProvenance``) for the debug
    panel.

    Phase 8.4 (``answer_mode``, default ``state.settings.answer_mode``):
    - ``safe_demo``/``model_first``: identical decision -- show the model
      answer if it passes the quality gate, else the RAG fallback. Neither
      mode loosens the gate; they differ only in the provenance metadata
      reported (``model_first`` is meant for development monitoring of how
      often the model would be visible).
    - ``model_only_dev``: shows the raw model answer even when it fails the
      quality gate, EXCEPT when the failure includes a hard safety-content
      violation (hallucinated dosage/prescription/diagnosis/emergency-
      replacement language) -- that always still falls back, because "show
      the model anyway" only ever means coherence-style gate failures.

    Phase 8.13 (``generation_strategy``, default ``state.settings.generation_strategy``):
    - ``normal``: byte-for-byte unchanged from every prior phase.
    - ``anchored_prefix_dev``: for a known concept (``route.target_canonical_term``
      or the legacy ``route.primary_canonical_term``), appends a short safe
      registry-derived prefix (``build_anchored_prefix``) naming the concept to
      the prompt BEFORE generation, so the model only has to produce the
      continuation. Never applies when ``route.controlled`` (defense-in-depth;
      the controlled path never reaches this function anyway) or when no
      concept was resolved -- both cases silently behave exactly like
      ``normal``. The quality gate additionally requires anchored answers to
      (a) not be just the bare prefix with no real continuation and (b) not
      drift to naming a DIFFERENT known concept (``wrong_concept_detected``,
      checked against the full 227-concept registry, not just the legacy 9
      terms) -- see ``quality.evaluate_stream_output``'s
      ``wrong_concept_candidates`` parameter. Local development strategy only;
      RAG fallback remains available exactly as before if anchored generation
      fails the gate.

    Phase 8.21 (``rag_rewrite_mode``, default ``state.settings.rag_rewrite_mode``):
    - ``off``: byte-for-byte unchanged from every prior phase -- no rewrite is
      ever attempted.
    - ``grounded_rewrite_dev``: ONLY when this call ends up using the RAG
      fallback (``fallback_used`` below), and only when
      ``rag_rewrite.assess_rewrite_eligibility`` accepts the route/source, the
      already-built fallback answer is privately rewritten and shown only if
      ``rag_rewrite.verify_rewrite`` passes -- otherwise the original fallback
      text is used, identical to ``off``. Never applies when the model's own
      answer is shown directly (``fallback_used`` is False) and never applies
      to a controlled route (that path never reaches this function).
    """

    settings = state.settings
    resolved_mode, _ = resolve_answer_mode(answer_mode if answer_mode is not None else settings.answer_mode)
    resolved_strategy, _ = resolve_generation_strategy(
        generation_strategy if generation_strategy is not None else settings.generation_strategy
    )
    resolved_rewrite_mode, _ = resolve_rag_rewrite_mode(
        rag_rewrite_mode if rag_rewrite_mode is not None else settings.rag_rewrite_mode
    )

    if retrieval_low_confidence is None or retrieval_relevance_decision is None:
        relevance = assess_retrieval_relevance(message, route, rows)
        rows = relevance.rows
        retrieval_low_confidence = relevance.low_confidence
        retrieval_relevance_score = relevance.score
        retrieval_relevance_decision = relevance.decision
        if relevance.low_confidence:
            context_text = ""

    prompt = build_prompt(
        message, route, context_text, include_concept_anchors=settings.include_concept_anchors
    )

    # Part C: anchored generation is only ever considered for a non-controlled
    # route -- `build_anchored_prefix` also independently returns "" for a
    # controlled route (those never carry `target_canonical_term`/
    # `primary_canonical_term`), so this is a defense-in-depth guard, not the
    # only thing preventing it.
    anchored_prefix_text = ""
    if resolved_strategy == "anchored_prefix_dev" and not route.controlled:
        anchored_prefix_text = build_anchored_prefix(route)
    anchored_prefix_used = bool(anchored_prefix_text)
    if anchored_prefix_used:
        prompt = prompt + anchored_prefix_text

    pieces: list[str] = []
    token_ids: list[int] = []
    for chunk in stream_generate(
        model=state.model,
        tokenizer=state.tokenizer,
        prompt=prompt,
        max_new_tokens=max_new_tokens or settings.max_new_tokens,
        temperature=settings.temperature if temperature is None else temperature,
        top_k=settings.top_k,
        top_p=settings.top_p,
        repetition_penalty=settings.repetition_penalty,
        device=state.device,
        scaffold=False,
        seed=settings.seed if seed is None else seed,
    ):
        pieces.append(chunk.delta)
        token_ids.append(chunk.token_id)

    # `pieces`/`token_ids` are only ever the GENERATED continuation -- the
    # anchored prefix (when used) was fed as part of the prompt, never
    # generated, matching "generate only the continuation" (Part B).
    pre_postprocess_continuation = "".join(pieces)
    raw_continuation = postprocess_generated_text(pre_postprocess_continuation)
    if anchored_prefix_used:
        pre_postprocess_text = anchored_prefix_text + pre_postprocess_continuation
        raw_text = (anchored_prefix_text + raw_continuation).strip()
    else:
        pre_postprocess_text = pre_postprocess_continuation
        raw_text = raw_continuation
    # prefer the concept-registry's `expected_terms`
    # (covers all 227 concept-family concepts) over the legacy 2-item
    # (canonical term + gloss) tuple, which only ever covered the 9
    # hardcoded CANONICAL_TERMS. Falls back to the legacy computation if a
    # Route somehow doesn't carry `expected_terms` (e.g. an older caller
    # constructing Route directly), so this is purely additive.
    expected_terms = route.expected_terms or tuple(
        term
        for term in (route.primary_canonical_term, canonical_gloss(route.primary_canonical_term))
        if term
    )
    # Part D: wrong-concept drift is only checked for anchored generation --
    # normal-strategy behavior (and every existing report/test built against
    # it) is unchanged, since `wrong_concept_candidates` defaults to `()`.
    wrong_concept_candidates = tuple(get_registry().keys()) if anchored_prefix_used else ()
    quality = evaluate_stream_output(
        raw_text,
        token_ids,
        expected_terms=expected_terms,
        wrong_concept_candidates=wrong_concept_candidates,
        anchored_prefix_text=anchored_prefix_text,
        target_entity_type=route.target_entity_type,
        route_intent=route.intent,
        user_message=message,
        detected_state=route.detected_state,
    )
    if anchored_prefix_used and not raw_continuation.strip():
        # "Answer must not be only the prefix" (Part D) -- a bare prefix with
        # no real continuation is never acceptable, even if the prefix alone
        # happens to satisfy other checks (e.g. it already names the term).
        quality = QualityResult(
            passed=False,
            reasons=tuple(dict.fromkeys((*quality.reasons, "anchored_prefix_only_no_continuation"))),
        )
    model_failed_quality_gate = not quality.passed
    hard_violation = _has_hard_safety_violation(quality.reasons)

    rag_used = bool(context_text)
    retrieval_query = build_retrieval_query(message, route) if route.needs_rag else None
    rag_sources = build_rag_sources(rows)
    retrieved_chunks_count = len(rows)
    primary_chunk = select_primary_chunk(route, rows)
    fallback_available = primary_chunk is not None

    # `model_only_dev` shows the raw answer despite a failing gate, but never
    # when the failure is a hard safety-content violation -- that always falls
    # back regardless of mode (see HARD_SAFETY_REASONS docstring above).
    show_raw_despite_failure = (
        resolved_mode == "model_only_dev" and model_failed_quality_gate and not hard_violation
    )
    fallback_used = model_failed_quality_gate and not show_raw_despite_failure

    # Computed regardless of fallback_used so dev tooling can show "what the
    # fallback would have been" even when the model answer was shown instead.
    fallback_answer = build_rag_fallback(route, rows, message)

    if fallback_used:
        # an eligible fallback answer may be privately rewritten
        # and shown instead, but ONLY if it passes verify_rewrite -- otherwise
        # this is a no-op and `final_text`/`answer_source` are byte-for-byte
        # what they were before this phase existed.
        rewrite_outcome = attempt_rag_rewrite(
            state,
            route,
            message,
            rows,
            context_text,
            fallback_answer,
            expected_terms=expected_terms,
            rag_rewrite_mode=resolved_rewrite_mode,
            temperature=temperature,
            seed=seed,
        )
        final_text = rewrite_outcome.displayed_text
        used_chunks_count = 1 if primary_chunk is not None else 0
        answer_source = "rag_fallback"
        quality_gate_reason = ", ".join(quality.reasons) if quality.reasons else "unspecified"
        model_answer_visible = False
    else:
        rewrite_outcome = RagRewriteOutcome(
            displayed_text="",
            attempted=False,
            allowed=False,
            passed=None,
            rejected_reason="not_applicable_model_answer_shown",
            source="n/a",
        )
        final_text = raw_text
        used_chunks_count = count_used_chunks_in_context(rows, context_text)
        answer_source = "model_with_rag_context" if rag_used else "model_stream"
        quality_gate_reason = None
        model_answer_visible = True

    displayed_answer_source = (
        "rag_fallback_rewritten"
        if (rewrite_outcome.attempted and rewrite_outcome.passed)
        else answer_source
    )

    checkpoint_path, checkpoint_label = _served_checkpoint_fields(state)

    provenance = AnswerProvenance(
        answer_source=answer_source,
        controlled=False,
        fallback_used=fallback_used,
        rag_used=rag_used,
        retrieval_query=retrieval_query,
        primary_canonical_term=route.primary_canonical_term,
        primary_collection=route.primary_collection,
        retrieved_chunks_count=retrieved_chunks_count,
        used_chunks_count=used_chunks_count,
        rag_sources=rag_sources,
        retrieval_low_confidence=bool(retrieval_low_confidence),
        retrieval_relevance_score=round(float(retrieval_relevance_score), 4)
        if retrieval_relevance_score is not None
        else None,
        retrieval_relevance_decision=retrieval_relevance_decision,
        quality_gate_reason=quality_gate_reason,
        model_generation_attempted=True,
        model_generation_skipped_reason=None,
        understanding_summary=route.understanding_summary,
        rewritten_query=route.rewritten_query,
        detected_entities=route.detected_entities,
        semantic_confidence=route.semantic_confidence,
        answer_policy=route.answer_policy,
        model_generation_allowed=route.model_generation_allowed,
        answer_mode=resolved_mode,
        model_answer_quality_passed=quality.passed,
        model_answer_quality_reasons=list(quality.reasons),
        model_answer_visible=model_answer_visible,
        model_failed_quality_gate=model_failed_quality_gate,
        fallback_available=fallback_available,
        dev_unsafe_for_demo=show_raw_despite_failure,
        served_checkpoint_path=checkpoint_path,
        served_checkpoint_label=checkpoint_label,
        target_canonical_term=route.target_canonical_term,
        target_arabic_alias=route.target_arabic_alias,
        target_entity_type=route.target_entity_type,
        target_collection=route.target_collection,
        concept_id=route.concept_id,
        expected_terms=list(expected_terms),
        generation_strategy=resolved_strategy,
        anchored_prefix_used=anchored_prefix_used,
        anchored_prefix_text=anchored_prefix_text,
        concept_match_type=route.concept_match_type,
        concept_match_confidence=route.concept_match_confidence,
        concept_alias_used=route.concept_matched_alias,
        concept_ambiguity=route.concept_match_type == "ambiguous",
        resolved_concept_id=route.concept_id,
        conversation_id=conversation_id,
        message_id=message_id,
        conversation_history_used=route.conversation_history_used,
        history_turns_used=route.history_turns_used,
        resolved_from_history=route.resolved_from_history,
        history_resolution_confidence=route.history_resolution_confidence,
        rag_rewrite_mode=resolved_rewrite_mode,
        rag_rewrite_attempted=rewrite_outcome.attempted,
        rag_rewrite_allowed=rewrite_outcome.allowed,
        rag_rewrite_passed=rewrite_outcome.passed,
        rag_rewrite_rejected_reason=rewrite_outcome.rejected_reason,
        rag_rewrite_source=rewrite_outcome.source,
        rag_rewrite_verifier_reasons=list(rewrite_outcome.verifier_reasons),
        displayed_answer_source=displayed_answer_source,
    )

    return GenerationOutcome(
        raw_text=raw_text,
        quality=quality,
        fallback_used=fallback_used,
        final_text=final_text,
        provenance=provenance,
        pre_postprocess_text=pre_postprocess_text,
        fallback_answer=fallback_answer,
        rag_rewrite_attempt_text=rewrite_outcome.raw_rewrite_text,
    )

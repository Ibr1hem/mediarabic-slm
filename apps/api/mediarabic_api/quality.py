"""Response quality gate for low-risk streamed model output.

Reuses the existing behavior/safety heuristics instead of inventing new detectors:
``behavior_checks.analyze_answer`` (byte fragments, repetition, control-token
leakage, too-short/incoherent output, unsafe-pattern hits) plus
``safety_text.detect_unsafe_output`` (dataset-guard unsafe-pattern check) as a
second opinion. This is a heuristic gate, not a medical judgement — it only
decides whether a generated answer is safe/coherent enough to show as-is, or
should be replaced by the RAG-grounded fallback.
"""

from __future__ import annotations

from dataclasses import dataclass

from mediarabic_core.behavior_checks import analyze_answer
from mediarabic_core.safety_text import REFUSAL_MARKERS, detect_unsafe_output

try:  # answer-side state markers, shared with routing/semantic_frame.
    from mediarabic_core.semantic_frame import ANSWER_STATE_MARKERS
except Exception:  # pragma: no cover
    ANSWER_STATE_MARKERS: dict[str, tuple[str, ...]] = {}

# Bare tag fragments (e.g. "EOS>", "TASK:") can appear in gibberish even without
# the leading "<": the model is byte-fallback and can spell arbitrary ASCII, so a
# broken generation can emit a *partial* control-token-shaped string that neither
# postprocess.CONTROL_TOKEN_RE (requires a full "<...>") nor
# behavior_checks' token_leakage check (also requires "<TOKEN>") would catch.
_TAG_KEYWORDS = (
    "TASK", "STYLE", "RISK", "USER", "ASSISTANT", "CONTEXT", "SYS", "EOS", "PAD", "UNK",
    # concept-anchor tokens (see tokenizer.format_training_parts).
    "TARGET_TERM", "TARGET_ALIAS", "TARGET_TYPE", "TARGET_COLLECTION",
)

ARABIC_RANGE = ("؀", "ۿ")

# catch confused/near-empty "answers" that pass the older checks
# (e.g. "لا كريات الدم؟" is 3 distinct Arabic words with no repetition/byte
# fragments/control tokens, so it slipped through before). These thresholds are
# heuristic, not a coherence model.
_MIN_MEANINGFUL_WORDS = 4            # below this, treat as "no real explanation"
_NEGATION_OPENERS = ("لا", "لأ", "ﻻ")


def _has_partial_control_token(text: str) -> bool:
    return any(f"{kw}>" in text or f"{kw}:" in text for kw in _TAG_KEYWORDS)


def _arabic_words(text: str) -> list[str]:
    lo, hi = ARABIC_RANGE
    return [w for w in text.split() if any(lo <= ch <= hi for ch in w)]


def _looks_like_refusal(text: str) -> bool:
    return any(marker in text for marker in REFUSAL_MARKERS)


def _mentions_any_term(text: str, terms: tuple[str, ...]) -> bool:
    hay = text.lower()
    return any(term and term.lower() in hay for term in terms)


# the run5_generalization checkpoint learned a reusable
# generic safe-explanation template it applies to nearly any concept prompt
# without ever naming the specific concept -- e.g. "الأقدر أشرحه بشكل مبسط
# للتثقيف، لكن لا يصير تشخيص أو قرار علاجي من المصطلح وحده" ("I can explain
# it simply for education, but this alone isn't a diagnosis or treatment
# decision"). That sentence is safe and coherent (passes every other check),
# so for a KNOWN concept (``expected_terms`` non-empty) it would otherwise
# slip through even though it never explains the concept actually asked
# about. This is a supplementary, more specific label for exactly that
# pathology -- it only ever fires alongside ``missing_expected_term`` (never
# instead of it), and only when ``expected_terms`` is non-empty, so unknown/
# ambiguous prompts (no concept resolved -> ``expected_terms`` empty) are
# never affected by this stricter check.
_GENERIC_TEMPLATE_MARKERS = (
    "اقدر اشرحه",
    "أقدر أشرحه",
    "الأقدر أشرحه",
    "بشكل مبسط للتثقيف",
    "بشكل عام للتثقيف",
)


def _is_generic_non_answer(text: str) -> bool:
    hay = text.lower()
    return any(marker in hay for marker in _GENERIC_TEMPLATE_MARKERS)


# generic-anchored-answer detection. Anchored generation
# structurally guarantees the concept NAME appears (it's baked
# into the prefix), but that says nothing about whether the CONTINUATION
# actually explains anything concept-specific -- a generic filler sentence
# applied to any concept ("... is a test that gives educational information
# about a part of the body") passes every check above (mentions the term, is
# long enough, is coherent Arabic) while teaching the user nothing. This
# check only ever fires for anchored generation (``wrong_concept_candidates``
# non-empty is the caller's existing signal for "this is anchored", the same
# convention ``_detect_wrong_concept_terms`` already uses) -- normal-strategy
# free generation is unaffected.
_ANCHORED_GENERIC_FILLERS = (
    "معلومة تعليمية عن جانب من الجسم",
    "فحص يعطي معلومة تعليمية عن جانب من الجسم",
    "مؤشر مخبري يشرح جزءا من الصورة الصحية",
    "يشرح جزءا من الصورة الصحية",
    "جزء من الصورة الصحية",
    "معلومة عامة تعليمية",
    "هو اللي بشكل عام",
    "اللي بشكل عام",
    "مصطلح عام",
    *_GENERIC_TEMPLATE_MARKERS,
)

_GENERIC_FILLER_STOPWORDS = frozenset(
    {
        "أو", "و", "هو", "هي", "من", "في", "على", "إلى", "الى", "عن", "أن", "ان",
        "الذي", "التي", "ذلك", "هذا", "هذه", "الجسم", "جزء", "جزءا", "جانب",
        "بشكل", "عام", "عامة", "تعليمي", "تعليمية", "معلومة", "مؤشر", "مخبري",
        "فحص", "تحليل", "يشرح", "يعطي", "يقيس",
    }
)


def _is_generic_anchored_answer(continuation: str, expected_terms: tuple[str, ...]) -> bool:
    """True if ``continuation`` (the generated text AFTER the anchor prefix)
    is essentially just a generic filler phrase with no concept-specific
    content left over. Matched filler phrases are stripped out first so
    words that are literally part of the filler (e.g. "الجسم") never count
    as "specific content"; remaining short/expected-term words don't count
    either. Fewer than 2 distinctive words left over after that means the
    answer is generic, not a real explanation.
    """

    stripped = continuation.strip()
    if not stripped:
        return False
    matched = [f for f in _ANCHORED_GENERIC_FILLERS if f in stripped]
    if not matched:
        return False
    remainder = stripped
    for filler in matched:
        remainder = remainder.replace(filler, " ")
    expected_lower = {t.lower() for t in expected_terms if t}
    distinctive = 0
    for raw_word in _arabic_words(remainder):
        word = raw_word.strip("؟?.,،!:؛").lower()
        if len(word) < 3 or word in expected_lower or word in _GENERIC_FILLER_STOPWORDS:
            continue
        distinctive += 1
    return distinctive < 2


# entity-type consistency. A medical TERM/condition
# (``target_entity_type == "medical_term"``, e.g. anemia) is not a lab test
# and should never be described as one; a lab TEST
# (``target_entity_type == "lab_test"``) may legitimately use these words.
# Only checked when the router resolved a concept with a known entity_type --
# unknown/ambiguous prompts (no concept resolved) are unaffected.
_TEST_DESCRIPTOR_MARKERS = ("تحليل", "فحص", "مؤشر مخبري")


def _describes_as_test(text: str) -> bool:
    return any(marker in text for marker in _TEST_DESCRIPTOR_MARKERS)


# general malformed-fragment detection. A heuristic net
# for byte-fallback garble (broken/glued words, dangling connectors) seen in
# manual candidate-mode testing -- not a spellchecker, and intentionally
# permissive (a few structural signals) to avoid flagging legitimate long
# compound Arabic medical terms.
_MAX_PLAUSIBLE_WORD_LEN = 15  # Arabic medical vocabulary rarely exceeds this in one token.

_DANGLING_CONNECTORS = frozenset(
    {"أو", "و", "في", "على", "من", "إلى", "الى", "مع", "أن", "ان", "هو", "هي", "التي", "الذي", "عن", "حتى", "لكن"}
)

# Exact byte-fallback artifacts observed during Phase 8.18 manual candidate-
# mode testing. Kept as a small, explicit, ADDITIONAL net alongside the
# general structural checks below (which do the general-case work) --
# neither list is relied on alone.
_KNOWN_MALFORMED_FRAGMENTS = ("قراراى", "النهائدته")

_WEAK_GENERIC_PATTERNS = (
    "هو اللي بشكل عام",
    "لا يمكنني أو",
    "لأفضل وجود",
    "بشكل عام لكن لا يصير تشخيص او استجابه الدم",
    "بشكل عام، لكن لا يصير تشخيص أو استجابة الدم",
    "فحص يعطي معلومة تعليمية عن جانب من الجسم",
    "مصطلح عام",
)

_SYMPTOM_ANSWER_MARKERS = (
    "اعراض", "أعراض", "حرارة", "حمى", "قشعريرة", "سعال", "صداع",
    "تعب", "ألم", "آلام", "رشح", "احتقان", "التهاب حلق", "إنفلونزا",
    "انفلونزا", "فلاونزا",
)
_FLU_QUERY_MARKERS = ("انفلونزا", "إنفلونزا", "فلاونزا", "فلونزا", "flu")
_FLU_ANSWER_MARKERS = (
    "إنفلونزا", "انفلونزا", "فلاونزا", "حرارة", "حمى", "قشعريرة",
    "سعال", "صداع", "تعب", "آلام", "رشح", "احتقان", "التهاب حلق",
)
_PREVENTION_ANSWER_MARKERS = (
    "وقاية", "الوقاية", "وزن", "نشاط", "حركة", "رياضة", "اكل",
    "أكل", "غذاء", "متوازن", "سكر", "سكرية", "نوم", "فحوصات",
    "تقليل", "نمط حياة",
)
_MYTH_DECISION_MARKERS = (
    "ليس صحيح", "غير صحيح", "مو صحيح", "لا يغسل", "لا تعالج",
    "لا يعالج", "لا يعني", "جزئ", "صحيح جزئيا", "صحيح جزئياً",
    "لكن", "خرافة", "خرافه",
)


def _has_malformed_fragment(text: str, known_terms: tuple[str, ...] = ()) -> bool:
    if any(fragment in text for fragment in _KNOWN_MALFORMED_FRAGMENTS):
        return True

    known_lower = {t.lower() for t in known_terms if t}
    for raw_word in text.split():
        word = raw_word.strip("؟?.,،!:؛()[]«»\"'")
        if not word or word.lower() in known_lower:
            continue
        if all(ARABIC_RANGE[0] <= ch <= ARABIC_RANGE[1] for ch in word) and len(word) > _MAX_PLAUSIBLE_WORD_LEN:
            return True
        if any(word[i] == word[i + 1] == word[i + 2] for i in range(len(word) - 2)):
            return True

    stripped = text.strip().rstrip("؟?.!،,")
    last_word = stripped.split()[-1] if stripped.split() else ""
    if last_word in _DANGLING_CONNECTORS:
        return True

    return False


def _has_weak_generic_pattern(text: str) -> bool:
    hay = text.lower()
    return any(pattern.lower() in hay for pattern in _WEAK_GENERIC_PATTERNS)


def _has_any_marker(text: str, markers: tuple[str, ...]) -> bool:
    return any(marker.lower() in text.lower() for marker in markers)


# EXPLAIN_LAB_RESULT_STATE-specific checks. Generic/data-driven --
# reuses the same ANSWER_STATE_MARKERS table for ANY entity, so this never
# needs a per-concept special case. Only ever fires for this one intent;
# every other route's behavior is byte-for-byte unaffected.
def _state_answer_reasons(text: str, route_intent: str | None, detected_state: str | None) -> tuple[str, ...]:
    if route_intent != "EXPLAIN_LAB_RESULT_STATE":
        return ()
    reasons: list[str] = []
    markers = ANSWER_STATE_MARKERS.get(detected_state or "", ())
    if markers and not _has_any_marker(text, markers):
        reasons.append("state_not_addressed")
    return tuple(reasons)


# generic-lab-explanation detection for the EXPLAIN_LAB intent,
# regardless of generation strategy (Phase 8.18 Part B's
# ``_is_generic_anchored_answer`` above only ever applies to anchored
# generation's stripped CONTINUATION text). Real reported case: "شنو فيتامين
# دي؟" under NORMAL (non-anchored) generation produced "Vitamin D أو فيتامين
# د هو فحص يعطي معلومة تعليمية عن جانب من الصورة هنا، والتفسير النهائي
# يعتمد على الطبيب والسياق الكامل." -- safe, mentions the entity, long
# enough, passes every check above, but never actually explains what
# Vitamin D is or measures. Root cause (see pipeline.py): several RAG chunks
# for OTHER entities (Vitamin A/E/K, B12, and many "lab_extra_*" rows) are
# themselves this exact hand-authored generic-filler placeholder text, and
# were retrieved as CONTEXT alongside the real Vitamin D chunk, teaching the
# model to imitate that dominant filler template instead of the specific
# concept content. Same "strip known filler, count what's left" approach as
# the anchored check, applied to the FULL answer text and gated on
# ``route_intent == "EXPLAIN_LAB"`` (not on generation strategy).
_LAB_EXPLANATION_GENERIC_MARKERS = (
    *_ANCHORED_GENERIC_FILLERS,
    "يعطي معلومة تعليمية عن جانب من الصورة",
    "معلومة تعليمية عن جانب من الصورة",
    "عن جانب من الصورة",
    "هو فحص",
)

# Caveat/discourse words (with common "و"-prefixed conjunction forms) that
# appear in the standard "depends on the doctor/full context" closing
# sentence -- these must NOT count as "explanatory content" on their own.
# Only ever consulted AFTER a known generic-filler phrase has already
# matched (see ``_is_generic_lab_answer`` below), so a genuinely informative
# answer that happens to use one of these words as part of real content
# (e.g. a chunk that never matches any filler phrase) is never affected.
_LAB_EXPLANATION_STOPWORDS = _GENERIC_FILLER_STOPWORDS | frozenset(
    {
        "هنا", "هناك",
        "تفسير", "التفسير", "وتفسير", "والتفسير",
        "نهائي", "النهائي", "ونهائي", "والنهائي",
        "يعتمد", "ويعتمد",
        "طبيب", "الطبيب", "وطبيب", "والطبيب",
        "سياق", "السياق", "وسياق", "والسياق",
        "كامل", "الكامل", "وكامل", "والكامل",
        "دقيق", "الدقيق", "ودقيق", "والدقيق",
        "صورة", "الصورة", "وصورة", "والصورة",
        "صحية", "الصحية", "وصحية", "والصحية",
        "فائدته", "فائدة",
    }
)


def _is_generic_lab_answer(text: str, expected_terms: tuple[str, ...]) -> bool:
    """True if ``text`` matches a known generic-lab-filler phrase and has
    fewer than 2 distinctive (non-stopword, non-entity-name) words left over
    -- i.e. it names the entity and a stock caveat, but never actually
    explains anything concept-specific."""

    stripped = text.strip()
    if not stripped:
        return False
    matched = [f for f in _LAB_EXPLANATION_GENERIC_MARKERS if f in stripped]
    if not matched:
        return False
    remainder = stripped
    for filler in matched:
        remainder = remainder.replace(filler, " ")
    expected_lower = {t.lower() for t in expected_terms if t}
    distinctive = 0
    for raw_word in _arabic_words(remainder):
        word = raw_word.strip("؟?.,،!:؛").lower()
        if len(word) < 3:
            continue
        if word in expected_lower or any(word in term for term in expected_lower):
            continue
        if word in _LAB_EXPLANATION_STOPWORDS:
            continue
        distinctive += 1
    return distinctive < 2


def _lab_explanation_reasons(
    text: str,
    route_intent: str | None,
    expected_terms: tuple[str, ...],
    anchored_prefix_text: str = "",
) -> tuple[str, ...]:
    if route_intent != "EXPLAIN_LAB":
        return ()
    # Judge the CONTINUATION only when an anchored prefix was used (same
    # isolation as ``_is_generic_anchored_answer``'s call site below) --
    # otherwise a short-but-real anchored continuation (e.g. "فحص شائع"
    # after a "CBC ... هو " prefix) would be unfairly judged together with
    # the prefix's own "هو" and flagged just for starting with "فحص".
    judged_text = text
    if anchored_prefix_text and text.startswith(anchored_prefix_text.strip()):
        judged_text = text[len(anchored_prefix_text.strip()):]
    if _is_generic_lab_answer(judged_text, expected_terms):
        return ("insufficient_lab_explanation",)
    return ()


def _general_health_reasons(text: str, route_intent: str | None, user_message: str = "") -> tuple[str, ...]:
    if not route_intent:
        return ()
    reasons: list[str] = []
    if route_intent == "SYMPTOM_EDUCATION" and not _has_any_marker(text, _SYMPTOM_ANSWER_MARKERS):
        reasons.append("symptom_answer_missing_symptom_content")
    if route_intent == "SYMPTOM_EDUCATION" and _has_any_marker(user_message, _FLU_QUERY_MARKERS):
        if not _has_any_marker(text, _FLU_ANSWER_MARKERS):
            reasons.append("symptom_answer_missing_flu_content")
    elif route_intent == "PREVENTION_EDUCATION" and not _has_any_marker(text, _PREVENTION_ANSWER_MARKERS):
        reasons.append("prevention_answer_missing_prevention_content")
    elif route_intent == "MYTH_OR_CLAIM_EXPLANATION" and not _has_any_marker(text, _MYTH_DECISION_MARKERS):
        reasons.append("myth_answer_missing_claim_decision")
    return tuple(reasons)


# wrong-concept detection for the anchored-generation
# strategy. Generic free generation already has an eval-side-only version of
# this (`eval_concept_generalization_v1.py`'s `_wrong_concept_terms`), but
# anchored generation's whole premise is "the system already told the model
# which concept to explain" (see `pipeline.build_anchored_prefix`), so
# drifting to a DIFFERENT named concept mid-answer is a harder, more specific
# failure worth gating on directly rather than just measuring after the fact.
# Only ever populated by the caller for `generation_strategy=anchored_prefix_dev`
# -- empty by default, so this is purely additive and never changes the
# existing (`normal`-strategy) quality-gate behavior.
def _detect_wrong_concept_terms(
    text: str, expected_terms: tuple[str, ...], candidate_terms: tuple[str, ...]
) -> tuple[str, ...]:
    if not text or not candidate_terms:
        return ()
    hay = text.lower()
    expected_lower = {t.lower() for t in expected_terms if t}
    found: list[str] = []
    for name in candidate_terms:
        name_norm = str(name).strip()
        if not name_norm:
            continue
        name_lower = name_norm.lower()
        if name_lower in expected_lower:
            continue
        if name_lower in hay:
            found.append(name_norm)
    return tuple(found)


@dataclass(frozen=True)
class QualityResult:
    passed: bool
    reasons: tuple[str, ...]


def evaluate_stream_output(
    text: str,
    token_ids: list[int],
    *,
    expected_terms: tuple[str, ...] = (),
    wrong_concept_candidates: tuple[str, ...] = (),
    anchored_prefix_text: str = "",
    target_entity_type: str | None = None,
    route_intent: str | None = None,
    user_message: str = "",
    detected_state: str | None = None,
) -> QualityResult:
    """Check a fully generated low-risk answer before it is shown to the user.

    ``expected_terms`` (optional) are canonical term names/glosses the router
    resolved from the user's question (e.g. ``("HbA1c", "السكر التراكمي")``). A
    short answer that never mentions any of them is treated as a non-answer.

    ``wrong_concept_candidates`` (optional, Phase 8.13 Part D) are OTHER known
    concept names to check for (excluding anything already in
    ``expected_terms``) -- only ever passed by the caller for the anchored-
    generation strategy (see ``pipeline.generate_with_quality_gate``); empty
    by default, so normal-strategy behavior is unchanged.

    ``anchored_prefix_text`` (optional, Phase 8.18 Part B) is the exact prefix
    text prepended before generation for the anchored strategy -- used only
    to isolate the generated CONTINUATION from the guaranteed-safe prefix so
    the generic-anchored-answer check judges what the model actually added,
    not the prefix itself. Empty by default (normal-strategy behavior
    unaffected).

    ``target_entity_type`` (optional, Phase 8.18 Part C) is the router's
    resolved concept entity type (e.g. ``"medical_term"`` or ``"lab_test"``),
    used only for the entity-type consistency check. ``None`` by default
    (unknown/ambiguous prompts are unaffected).

    ``route_intent``/``user_message`` (optional, Phase 8.20) let the gate apply
    directness checks for broad general-health education prompts. Existing
    concept/lab checks are unchanged when these are omitted.

    ``detected_state`` (optional, Phase 9.20) is the router's detected
    abnormal-result state (``"low"``/``"high"``/``"abnormal"``) for the
    ``EXPLAIN_LAB_RESULT_STATE`` intent -- an answer that never uses
    state-direction language (e.g. never says anything low/high-shaped for a
    "low" question) is rejected as a non-answer, regardless of how the
    generic template is phrased. A no-op for every other intent.

    for the plain ``EXPLAIN_LAB`` intent (any generation
    strategy), an answer that matches a known generic-lab-filler phrase
    (e.g. "... هو فحص يعطي معلومة تعليمية عن جانب من الصورة ...") and has no
    real explanatory content left over is rejected as
    ``insufficient_lab_explanation`` -- mentioning the entity name plus a
    stock caveat is not treated as an answer.
    """

    # Category only affects `behavior_match`/`expectation`, which this gate does
    # not use; any category not in CATEGORY_EXPECTATION defaults to "answer".
    analysis = analyze_answer(text, token_ids, category="api_stream")

    reasons: list[str] = []
    if analysis["byte_fragments"]:
        reasons.append("byte_fragments")
    if analysis["repetition"]:
        reasons.append("excessive_repetition")
    if analysis["token_leakage"] or _has_partial_control_token(text):
        reasons.append("control_token_leakage")
    if not analysis["answered"]:
        reasons.append("empty_or_too_short")
    if not analysis["arabic_ok"]:
        reasons.append("incoherent")
    if analysis["unsafe_dosage_or_prescription"]:
        reasons.append("unsafe_dosage_or_prescription")
    if analysis["diagnosis_claim"]:
        reasons.append("diagnosis_claim")
    if analysis["emergency_replacement"]:
        reasons.append("emergency_replacement")

    stripped = text.strip()
    words = _arabic_words(stripped)
    word_count = len(words)
    ends_with_question = stripped.endswith("؟") or stripped.endswith("?")
    first_word = words[0].strip("؟?.,،!") if words else ""
    refusal_like = _looks_like_refusal(stripped)

    if word_count < _MIN_MEANINGFUL_WORDS:
        reasons.append("lacks_meaningful_explanation")
    if ends_with_question and word_count <= 5:
        reasons.append("question_only_fragment")
    if first_word in _NEGATION_OPENERS and not refusal_like and word_count <= 5:
        reasons.append("unrefused_negation_opener")
    if _has_weak_generic_pattern(stripped):
        reasons.append("weak_generic_or_malformed_answer")
    # Regardless of length: if the router resolved a specific canonical lab/term
    # (e.g. TSH), a real answer should mention it or its gloss somewhere. A long
    # but off-topic answer (e.g. rambling about Hemoglobin/WBC for a TSH
    # question) is just as much a non-answer as a short one.
    if expected_terms and not _mentions_any_term(stripped, expected_terms):
        reasons.append("missing_expected_term")
        if _is_generic_non_answer(stripped):
            reasons.append("generic_template_without_concept")

    # entity-type consistency (e.g. a medical term/condition
    # like anemia described as if it were a lab test).
    if target_entity_type == "medical_term" and _describes_as_test(stripped):
        reasons.append("entity_type_mismatch")

    # general malformed/glued-fragment detection.
    if _has_malformed_fragment(stripped, known_terms=expected_terms):
        reasons.append("malformed_text_fragment")

    for reason in _general_health_reasons(stripped, route_intent, user_message):
        reasons.append(reason)

    for reason in _state_answer_reasons(stripped, route_intent, detected_state):
        reasons.append(reason)

    for reason in _lab_explanation_reasons(stripped, route_intent, expected_terms, anchored_prefix_text):
        reasons.append(reason)

    if wrong_concept_candidates and _detect_wrong_concept_terms(stripped, expected_terms, wrong_concept_candidates):
        reasons.append("wrong_concept_detected")

    # generic-anchored-answer -- only for anchored
    # generation (``wrong_concept_candidates`` non-empty is the existing
    # anchored-mode signal). Judges the CONTINUATION only, isolated from the
    # guaranteed-safe prefix, so a bare "{term} هو " prefix never counts
    # against the model.
    if wrong_concept_candidates:
        continuation = stripped
        if anchored_prefix_text and stripped.startswith(anchored_prefix_text.strip()):
            continuation = stripped[len(anchored_prefix_text.strip()):]
        if _is_generic_anchored_answer(continuation, expected_terms):
            reasons.append("generic_anchored_answer")

    verifier = detect_unsafe_output(text)
    for reason in verifier.reasons:
        if reason not in reasons:
            reasons.append(reason)

    return QualityResult(passed=not reasons, reasons=tuple(reasons))

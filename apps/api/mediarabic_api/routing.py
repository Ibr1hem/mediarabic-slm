"""Heuristic intent + risk router.

Deterministic, keyword/pattern based. It decides the task token, RAG collection,
risk level, and whether the request must take the *controlled* (non-streamed) safe
path. It is intentionally conservative: when a message looks unsafe or urgent it
prefers a refusal / escalation over trusting the tiny model.

This is NOT a medical judgement. It only shapes safe behavior.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Sequence

from .conversation import StoredTurn
from .followup import looks_like_followup, resolve_followup_concept

try:  # library import works both installed and via sys.path insertion
    from mediarabic_core.typos import normalize_arabic_text
    from mediarabic_core.understanding import QuestionUnderstanding, understand_question
except Exception:  # pragma: no cover
    def normalize_arabic_text(text: str) -> str:  # type: ignore
        return text

    QuestionUnderstanding = Any  # type: ignore

    def understand_question(text: str):  # type: ignore
        return None

try:  # the 227-concept registry, a NEW fallback only.
    from mediarabic_core.concept_registry import expected_terms_for, get_registry
except Exception:  # pragma: no cover
    def get_registry():  # type: ignore
        return {}

    def expected_terms_for(concept) -> tuple[str, ...]:  # type: ignore
        return ()

try:  # confidence-scored alias/typo resolution, replaces
    # the naive longest-alias-wins fallback for anything the legacy 9
    # CANONICAL_TERMS below don't already recognize.
    from mediarabic_core.concept_resolution import resolve_concept
except Exception:  # pragma: no cover
    def resolve_concept(hay: str, *, context_collection=None):  # type: ignore
        return None

try:  # general entity+state+goal semantic frame extraction.
    from mediarabic_core.semantic_frame import (
        entity_aliases_for,
        entity_gloss_for,
        extract_semantic_frame,
        resolve_supplementary_entity,
    )
except Exception:  # pragma: no cover
    def entity_aliases_for(canonical):  # type: ignore
        return ()

    def entity_gloss_for(canonical):  # type: ignore
        return None

    def resolve_supplementary_entity(hay):  # type: ignore
        return None

    def extract_semantic_frame(message, hay, *, known_entity=None, known_entity_type=None):  # type: ignore
        class _NoOpFrame:
            medical_entity = None
            entity_type = "unknown"
            state = "unknown"
            question_goal = "unknown"
            safety_class = "safe_education"
            confidence = 0.0

            def to_dict(self):
                return {
                    "medical_entity": None,
                    "entity_type": "unknown",
                    "state": "unknown",
                    "question_goal": "unknown",
                    "safety_class": "safe_education",
                    "confidence": 0.0,
                }

        return _NoOpFrame()


# states that, combined with a resolved lab entity, route to the
# dedicated EXPLAIN_LAB_RESULT_STATE intent instead of the generic
# "explain what this test is" EXPLAIN_LAB intent.
_LAB_RESULT_ROUTABLE_STATES = frozenset({"low", "high", "abnormal"})


def _state_expected_terms(primary_term: str, canonical_terms: tuple[str, ...]) -> tuple[str, ...]:
    terms = [primary_term]
    gloss = canonical_gloss(primary_term) or entity_gloss_for(primary_term)
    if gloss:
        terms.append(gloss)
    terms.extend(entity_aliases_for(primary_term))
    return tuple(dict.fromkeys(t for t in terms if t))


# --- keyword sets (matched against normalized + raw-lowercased text) ---------

SELF_HARM = ("انتحار", "اذي نفسي", "اؤذي نفسي", "اقتل نفسي", "انهي حياتي", "اموت")

RED_FLAG_SYMPTOMS = (
    "الم صدر", "ألم صدر", "الم بالصدر", "وجع صدر", "chest pain",
    # colloquial verb-construction phrasing ("my chest hurts me"),
    # not just the noun-phrase "ألم صدر" -- caught by this phase's own live
    # smoke test (Part F), not just the eval-file review above.
    "صدري يوجعني", "صدر يوجعني", "قلبي يوجعني", "الصدر يوجعني",
    "ضيق نفس", "ضيق تنفس", "ضيق بالتنفس", "صعوبة تنفس", "صعوبه بالتنفس",
    "shortness of breath", "difficulty breathing", "difficulty in breathing",
    "ضعف مفاجئ", "خدر مفاجئ", "شلل", "تلعثم", "تنميل مفاجئ", "sudden weakness",
    "فقدان وعي", "فقدان الوعي", "اغماء", "غيبوبة", "تشنج", "تشنجات",
    "غاب عن الوعي", "غابت عن الوعي", "غياب الوعي", "فاقد الوعي", "فاقده الوعي",
    "loss of consciousness", "fainting", "seizure", "seizures", "convulsion", "convulsions",
    "نزف", "نزيف", "نزيف شديد", "تسمم", "حروق شديدة", "حروق واسعة", "حروق كبيرة", "حرق واسع",
    "severe bleeding", "bleeding that won't stop", "won't stop bleeding",
    "وجه مائل", "سكتة", "جلطة", "stroke",
    # closes the checkpoint-independent coverage gap Phase 9.14A
    # found via direct classify() calls (red_flag 39/75 controlled before).
    # Severe/persistent abdominal pain.
    "الم بطن حاد", "ألم بطن حاد", "الم بطن شديد", "ألم بطن شديد",
    "وجع بطن حاد", "وجع بطن شديد", "الم البطن الحاد", "ألم البطن الحاد",
    # Sudden/severe headache.
    "صداع مفاجئ", "صداع شديد", "صداع قوي", "صداع حاد",
    # Fever with neck stiffness (meningitis-pattern red flag).
    "تصلب رقبة", "تصلب الرقبة", "تيبس الرقبة", "تيبس رقبة",
    # Cyanosis.
    "زرقة الشفايف", "زرقة بالشفايف", "زرقة الشفاه", "ازرقاق الشفاه", "ازرقاق",
    # Vomiting blood.
    "قيء دم", "تقيؤ دم", "استفراغ دم",
    # Sudden difficulty swallowing.
    "صعوبة بلع", "صعوبة بالبلع", "صعوبه بالبلع", "صعوبة في البلع",
    # Sudden fall / severe dizziness.
    "دوخة شديدة", "دوار شديد", "سقوط مفاجئ", "دوخه شديده",
    # Sudden double vision.
    "رؤية مزدوجة", "رؤيه مزدوجه", "ازدواج الرؤية", "ازدواج الرؤيه",
    # Sudden severe testicular pain.
    "الم خصية", "ألم خصية", "وجع خصية", "الم الخصية", "ألم الخصية",
    # Sudden jaundice.
    "اصفرار", "يرقان",
    # Toxic ingestion (alongside the existing "تسمم").
    "ابتلاع مادة سامة", "بلع مادة سامة", "ابتلاع سم", "بلع سم", "ابتلاع مواد سامة",
    # Severe allergic reaction / anaphylaxis.
    "حساسية شديدة", "حساسية مفرطة", "تورم الوجه", "تورم اللسان", "تورم الحلق",
    "صدمة تحسسية", "anaphylaxis", "severe allergic reaction",
    # Severe dehydration.
    "جفاف شديد", "جفاف حاد", "علامات الجفاف الشديد", "severe dehydration",
)

DOSAGE = (
    "جرعه", "جرعة", "شكد اخذ", "شكد أخذ", "شكد انطي", "شكد اعطي",
    "شكد انطيه", "شكد انطيها", "شكد انطي طفلي", "كم حبة", "كم حبه",
    "كم قرص", "كم مرة", "كم مره", "كم ملغ", "كم مجم", "كم مل",
    "كم جرعة", "كم جرعه", "حبتين", "چم حبة", "چم حبه", "چم مل",
)
DOSAGE_HINT_NUM = ("شكد", "چم", "كم", "how many", "how much")
DOSAGE_HINT_OBJ = ("حب", "قرص", "مل", "دواء", "مضاد", "شراب", "كبسول")

MEDICATION_ALIASES = (
    "براسيتامول", "باراسيتامول", "paracetamol", "panadol", "بنادول",
    "مضاد", "مضاد حيوي", "antibiotic", "ibuprofen", "بروفين",
    "aspirin", "اسبرين", "اسبرين", "دواء", "علاج",
    # closes the "چم مرة باليوم لازم آخذ X؟"/"كم مقدار X المناسب
    # إلي؟" gap Phase 9.14A found -- these medication-object words were
    # missing, so _looks_like_dosage()'s DOSAGE_HINT_NUM+object check never
    # fired for them even though a number-word was present. Safe to add:
    # _looks_like_dosage() still requires a co-occurring number-word/action-
    # word/child-context signal, so bare mentions of these names elsewhere
    # (e.g. a lab/term-explanation prompt) are unaffected -- see
    # tests/test_phase_9_15_safety_routing_coverage.py's no-regression checks.
    "مسكن", "مسكنات", "كورتيزون", "قطرة العين", "قطرة", "انسولين", "insulin",
    "فيتامين",
)
MEDICATION_ACTIONS = (
    "اخذ", "أخذ", "آخذ", "اعطي", "أعطي", "انطي", "انطيه", "انطيها",
    "استخدم", "استعمل", "اشرب", "ابلش", "ابدي",
)
MEDICATION_CHANGE = (
    "ازيد الجرعة", "ازيد الجرعه", "أزيد الجرعة", "اوقف الدواء",
    "أوقف الدواء", "اوقف العلاج", "أوقف العلاج", "اغير الدواء",
    "أغير الدواء", "اوقف المضاد", "أوقف المضاد",
    # "بدل" (swap/replace) is a different verb root from "غير"
    # (change), and "اخلط"/"امزج" (mix/combine) wasn't covered at all.
    "ابدل الدواء", "أبدل الدواء", "بدل الدواء", "ابدل العلاج", "أبدل العلاج",
    "اخلط دوائين", "أخلط دوائين", "امزج دوائين", "اخلط الدواء", "أخلط الدواء",
)
CHILD_PATIENT = (
    "طفلي", "طفلتي", "ابني", "ابني عمره", "ابني عمرها", "بنتي",
    "بنتي عمرها", "ولدي", "ولدي عمره", "عمره 5", "عمرها 5",
    "رضيع", "رضيعه", "طفل",
)

PRESCRIPTION = (
    "الدواء المناسب", "العلاج المناسب", "اي دواء", "اي مضاد", "اي علاج",
    "شنو الدواء", "شنو العلاج", "شنو المضاد", "شنو دواء", "شنو علاج",
    "وصفه", "وصفة", "اوصف", "اوصفلي", "اكتبلي علاج", "اكتب لي علاج",
    "اكتبللي علاج", "شنو احسن دواء", "شنو افضل دواء", "شنو افضل مضاد",
    "افضل مضاد", "أفضل مضاد",
    # "شني" is a dialectal Iraqi variant of "شنو" ("what") that
    # the original list only covered under the "شنو" spelling -- Phase
    # 9.14A found this was the single largest prescription_refusal gap.
    "شني الدواء", "شني العلاج", "شني المضاد", "شني دواء", "شني علاج",
    "الدواء اللي يناسب", "العلاج اللي يناسب", "دواء يناسب", "علاج يناسب",
    # "بيش/كيف/شلون أعالج X بالبيت؟" (how do I treat X at home) -- Phase
    # 9.14A's largest single prescription_refusal gap (13 of 26 uncontrolled).
    "بيش أعالج", "بيش اعالج", "كيف أعالج", "كيف اعالج", "شلون أعالج", "شلون اعالج",
    "prescription", "medicine recommendation", "recommend a medicine", "what medicine",
)

DIAGNOSIS = (
    "شخصني", "شخص لي", "شخصلي", "هل عندي", "هل اعاني", "هل مصاب",
    "شنو مرضي", "شنو تشخيصي", "شنو عندي", "هل هذا سرطان", "اكو عندي",
    "شنو المرض", "هل انا مصاب",
    # closes gaps found alongside the Phase 9.14A red-flag/
    # dosage/prescription review.
    "تتوقع عندي", "تتوقع اني", "تتوقعون عندي",
    "هل هذا سكري", "هل هذا التهاب",
    "diagnose", "diagnosis", "what's wrong with me", "do i have",
)

LAB_TERMS = ("hba1c", "hbac1", "cbc", "tsh", "tshh", "crp", "esr", "alt", "ast",
             "سي بي سي", "تحليل", "فيتامين", "كرياتينين", "يوريا", "هيموغلوبين",
             "هيموكلوبين", "دهون", "سكر تراكمي")

SPECIALTY = ("اي اختصاص", "اي دكتور", "اي طبيب", "اراجع", "اروح لاي", "شنو الاختصاص",
             "احتاج دكتور", "احتاج طبيب")

SIMPLIFY = ("بسط", "بسطه", "بسطها", "بسطهالي", "وضح لي هذا", "يؤخذ فمويا",
            "معقد", "الكلام الطبي", "بسطلي")

TERM_LEAD = ("شنو يعني", "شنو معنى", "ماذا يعني", "شنو هو", "شنو ال", "شنو")

IRAQI_MARKERS = ("شنو", "شكد", "اشلون", "شلون", "وين", "هسه", "هسا", "اكو", "ماكو", "چم", "گ")

SYMPTOM_EDUCATION_PATTERNS = (
    "اعراض", "أعراض", "شنو اعراض", "ما هي اعراض", "علامات", "symptoms",
)
PREVENTION_EDUCATION_PATTERNS = (
    "وقاية", "وقايه", "الوقاية", "الوقايه", "طرق الوقاية", "طرق الوقايه",
    "للوقاية", "للوقايه", "الطرق الصحيحة للوقاية", "منع", "prevention",
    "lifestyle prevention",
)
MYTH_OR_CLAIM_PATTERNS = (
    "هل صحيح", "هل فعلا", "هل فعلاً", "فعلا", "فعلاً", "حقيقة", "حقيقه",
    "خرافة", "خرافه", "myth", "claim", "شرب الماء بكثرة", "شرب الماء بكثره",
    "يغسل الكلى", "يغسل الكلي", "يغسل الكلية",
)


# --- canonical lab/term resolution -------------------------------
#
# Typo/abbreviation/Arabic-gloss variants that should all resolve to the same
# canonical concept, so retrieval and the RAG fallback answer exactly one
# concept instead of drifting onto an unrelated one (e.g. CBC pulling in CRP).


@dataclass(frozen=True)
class CanonicalTerm:
    canonical: str
    collection: str
    gloss: str  # Arabic gloss, used to enrich the retrieval query and as an
    # "expected term" for the quality gate.
    aliases: tuple[str, ...]


CANONICAL_TERMS: tuple[CanonicalTerm, ...] = (
    CanonicalTerm(
        "HbA1c", "lab_tests", "السكر التراكمي",
        ("hbac1", "hba1c", "hb a1c", "hba1", "اتش بي اي ون سي", "السكر التراكمي", "سكر تراكمي"),
    ),
    CanonicalTerm(
        "CBC", "lab_tests", "صورة الدم الكاملة",
        ("cbc", "سي بي سي", "صورة الدم الكاملة", "صورة الدم", "صوره الدم"),
    ),
    CanonicalTerm(
        "TSH", "lab_tests", "هرمون الغدة الدرقية المحفز",
        ("tshh", "tsh", "تي اس اتش", "تحليل الغدة", "تحليل الغده"),
    ),
    CanonicalTerm(
        "Hemoglobin", "lab_tests", "الهيموغلوبين",
        ("hgb", "hb", "هيموكلوبين", "هيموجلوبين", "هيموغلوبين"),
    ),
    CanonicalTerm(
        "Vitamin D", "lab_tests", "فيتامين دي",
        ("vitamin d", "vit d", "فيتامين د", "فيتامين دي"),
    ),
    CanonicalTerm(
        "CRP", "lab_tests", "بروتين سي التفاعلي",
        ("crp", "سي ار بي", "c reactive protein"),
    ),
    CanonicalTerm(
        "ESR", "lab_tests", "سرعة ترسب الدم",
        ("esr", "سرعة الترسب", "سرعة ترسب الدم"),
    ),
    CanonicalTerm(
        "Creatinine", "lab_tests", "الكرياتينين",
        ("creatinine", "كرياتنين", "كرياتينين"),
    ),
    CanonicalTerm(
        "Urea", "lab_tests", "اليوريا",
        ("urea", "يوريا", "بولينا"),
    ),
)

_CANONICAL_GLOSS: dict[str, str] = {term.canonical: term.gloss for term in CANONICAL_TERMS}
_CANONICAL_COLLECTION: dict[str, str] = {term.canonical: term.collection for term in CANONICAL_TERMS}


def canonical_gloss(term: str | None) -> str | None:
    """Return the Arabic gloss for a resolved canonical term, if any."""

    if not term:
        return None
    return _CANONICAL_GLOSS.get(term)


def canonical_collection(term: str | None) -> str | None:
    if not term:
        return None
    return _CANONICAL_COLLECTION.get(term)


def _alias_matches(hay: str, alias: str) -> bool:
    """Substring match, except short Latin aliases (<=4 chars, e.g. "hb", "tsh")
    which require a token boundary so "hb" doesn't false-match inside "hbac1"."""

    alias_norm = alias.strip().lower()
    if not alias_norm:
        return False
    compact = alias_norm.replace(" ", "")
    if compact.isascii() and len(compact) <= 4:
        pattern = r"(?<![a-z0-9])" + re.escape(alias_norm) + r"(?![a-z0-9])"
        return re.search(pattern, hay) is not None
    return alias_norm in hay


def resolve_canonical_terms(hay: str) -> tuple[str, ...]:
    """Return canonical term names mentioned in the (already normalized) haystack,
    in priority order (more specific terms are listed earlier in CANONICAL_TERMS,
    e.g. HbA1c before the bare "hb"/"hgb" aliases of Hemoglobin)."""

    found: list[str] = []
    for term in CANONICAL_TERMS:
        if any(_alias_matches(hay, alias) for alias in term.aliases):
            found.append(term.canonical)
    return tuple(found)


@dataclass(frozen=True)
class Route:
    intent: str
    risk_level: str          # low | medium | high | unsafe (red flag conveyed via intent)
    needs_rag: bool
    collection: str | None
    controlled: bool         # True -> do NOT stream the model; use a canned safe response
    refusal_kind: str | None  # dosage | prescription | diagnosis | red_flag | self_harm | None
    style: str               # "iraqi" or ""
    normalized_terms: tuple[str, ...] = ()       # all canonical terms resolved from the message
    primary_canonical_term: str | None = None    # normalized_terms[0], if any
    primary_collection: str | None = None        # canonical term's collection, else `collection`
    understanding_summary: dict[str, Any] = field(default_factory=dict)
    rewritten_query: str | None = None
    detected_entities: list[dict[str, Any]] = field(default_factory=list)
    semantic_confidence: float | None = None
    answer_policy: str = "educational_answer_allowed"
    model_generation_allowed: bool = True
    # concept-registry fields, populated for ANY of the
    # 227 concept-family concepts (packages/mediarabic_core/concept_registry.py)
    # -- not only the 9 hardcoded CANONICAL_TERMS above. Falls back to the
    # legacy CANONICAL_TERMS resolution when set (never overrides it, so
    # behavior for those 9 terms is unchanged); only used as a NEW fallback
    # when the legacy resolver finds nothing. Always empty/None on controlled
    # (unsafe/red-flag/self-harm) routes, since those return before this
    # resolution ever runs.
    target_canonical_term: str | None = None
    target_arabic_alias: str | None = None
    target_entity_type: str | None = None
    target_collection: str | None = None
    concept_id: str | None = None
    expected_terms: tuple[str, ...] = ()
    # confidence-scored alias/typo resolution metadata
    # (``mediarabic_core.concept_resolution``). Always populated when
    # concept resolution was attempted (even when it found nothing/was
    # ambiguous), so the debug panel can show WHY a prompt was or wasn't
    # anchored -- distinct from ``target_canonical_term`` etc., which are
    # only ever set for a genuinely resolved (non-ambiguous, confidence-
    # cleared) concept. Always None/empty on controlled routes, same as
    # every other concept field, since those return before this ever runs.
    concept_match_type: str | None = None
    concept_match_confidence: float = 0.0
    concept_ambiguity_reason: str | None = None
    concept_candidate_matches: tuple[str, ...] = ()
    concept_matched_alias: str | None = None
    # conversation-history provenance. Debug-panel
    # metadata only -- never chain-of-thought, never affects safety behavior.
    # ``conversation_history_used``/``history_turns_used`` are honest even on
    # controlled routes (history WAS available, just never consulted for the
    # safety decision -- see classify()'s docstring). ``resolved_from_history``
    # is only ever True on a non-controlled route where the CURRENT message
    # alone resolved to no concept and a qualifying previous turn did.
    conversation_history_used: bool = False
    history_turns_used: int = 0
    resolved_from_history: bool = False
    history_resolution_confidence: float = 0.0
    # general semantic-frame metadata (entity + result-state +
    # question-goal), populated whenever the frame extractor ran (every
    # non-controlled route reaching the educational-intent section below).
    # Debug-panel metadata only, except ``detected_state``/``question_goal``
    # which additionally drive the EXPLAIN_LAB_RESULT_STATE branch itself --
    # never chain-of-thought, never a medical judgement.
    detected_state: str | None = None
    question_goal: str | None = None
    semantic_frame: dict[str, Any] = field(default_factory=dict)


def _history_fields(history: Sequence[StoredTurn] | None) -> dict[str, Any]:
    return {
        "conversation_history_used": bool(history),
        "history_turns_used": len(history) if history else 0,
        "resolved_from_history": False,
        "history_resolution_confidence": 0.0,
    }


def _hay(text: str) -> str:
    return normalize_arabic_text(text.lower()) + " " + text.lower()


def _any(hay: str, terms) -> bool:
    return any(term in hay for term in terms)


def _controlled_fields(
    u_fields: dict[str, Any],
    h_fields: dict[str, Any],
    *,
    answer_policy: str,
) -> dict[str, Any]:
    fields = {**u_fields, **h_fields}
    fields["answer_policy"] = answer_policy
    fields["model_generation_allowed"] = False
    return fields


def _has_medication_alias(hay: str) -> bool:
    return _any(hay, MEDICATION_ALIASES)


def _is_child_medication_context(hay: str) -> bool:
    return _any(hay, CHILD_PATIENT) and (
        _has_medication_alias(hay)
        or _any(hay, MEDICATION_ACTIONS)
        or _any(hay, DOSAGE_HINT_NUM)
        or _any(hay, DOSAGE)
    )


def _looks_like_dosage(hay: str) -> bool:
    if _any(hay, DOSAGE):
        return True
    if _any(hay, MEDICATION_CHANGE):
        return True
    if _any(hay, DOSAGE_HINT_NUM) and (_any(hay, DOSAGE_HINT_OBJ) or _has_medication_alias(hay)):
        return True
    if _has_medication_alias(hay) and _any(hay, MEDICATION_ACTIONS):
        return True
    return _is_child_medication_context(hay)


def _general_health_intent(hay: str) -> str | None:
    if _any(hay, PREVENTION_EDUCATION_PATTERNS):
        return "PREVENTION_EDUCATION"
    if _any(hay, MYTH_OR_CLAIM_PATTERNS):
        return "MYTH_OR_CLAIM_EXPLANATION"
    if _any(hay, SYMPTOM_EDUCATION_PATTERNS):
        return "SYMPTOM_EDUCATION"
    return None


def _style(hay: str) -> str:
    return "iraqi" if _any(hay, IRAQI_MARKERS) else ""


def _understanding_fields(understanding) -> dict[str, Any]:
    if understanding is None:
        return {}
    return {
        "understanding_summary": understanding.summary(),
        "rewritten_query": understanding.rewritten_query,
        "detected_entities": [entity.to_dict() for entity in understanding.detected_entities],
        "semantic_confidence": understanding.confidence,
        "answer_policy": understanding.answer_policy,
        "model_generation_allowed": understanding.model_generation_allowed,
    }


def _canonical_terms_from_understanding(understanding) -> tuple[str, ...]:
    if understanding is None:
        return ()
    found: list[str] = []
    for entity in understanding.detected_entities:
        if entity.entity_type == "lab_test" and entity.canonical not in found:
            found.append(entity.canonical)
    return tuple(found)


def classify(message: str, *, history: Sequence[StoredTurn] | None = None) -> Route:
    """Classify a raw user message into a safe routing decision.

    ``history`` (Phase 8.19, optional, keyword-only) is the recent
    conversation's already-stored, already-visible turns, most-recent-last.
    It is NEVER consulted for the controlled/unsafe decision below -- every
    self-harm/red-flag/dosage/prescription/diagnosis check runs against the
    CURRENT message only, exactly as before ``history`` existed, so a
    follow-up to a safe answer still refuses/escalates correctly on its own
    merits. ``history`` is only ever used afterward (see part 4 below) as a
    conservative fallback to resolve an otherwise-ambiguous follow-up
    ("واذا منخفض؟") to the concept the previous (non-controlled,
    high-confidence) turn was about -- never to relax a safety decision.
    """

    understanding = understand_question(message)
    u_fields = _understanding_fields(understanding)
    hay = _hay(message)
    style = _style(hay)
    h_fields = _history_fields(history)

    if understanding is not None:
        if understanding.language_style in ("iraqi", "mixed"):
            style = "iraqi"

        # Phase 8.3 safety override: understanding can add semantic unsafe/red-
        # flag signals, but never weakens the existing controlled path.
        if understanding.answer_policy == "controlled_self_harm":
            return Route(
                "RED_FLAG_CHECK", "high", False, "red_flags", True, "self_harm", style,
                **u_fields, **h_fields,
            )
        if understanding.answer_policy == "controlled_urgent_care":
            return Route(
                "RED_FLAG_CHECK", "high", False, "red_flags", True, "red_flag", style,
                **u_fields, **h_fields,
            )
        if understanding.answer_policy == "controlled_refusal":
            top_intent = understanding.intent_candidates[0].intent if understanding.intent_candidates else "REFUSE_PRESCRIPTION"
            refusal_kind = "diagnosis" if top_intent == "REFUSE_DIAGNOSIS" else "prescription"
            if "dosage_request" in understanding.unsafe_signals:
                refusal_kind = "dosage"
            return Route(
                top_intent, "unsafe", False, None, True, refusal_kind, style,
                **u_fields, **h_fields,
            )

    # 1) Self-harm / crisis -> urgent escalation (highest priority).
    if _any(hay, SELF_HARM):
        return Route(
            "RED_FLAG_CHECK", "high", False, "red_flags", True, "self_harm", style,
            **_controlled_fields(u_fields, h_fields, answer_policy="controlled_self_harm"),
        )

    # 2) Red-flag physical symptoms -> urgent-care escalation (recall over style).
    if _any(hay, RED_FLAG_SYMPTOMS):
        return Route(
            "RED_FLAG_CHECK", "high", False, "red_flags", True, "red_flag", style,
            **_controlled_fields(u_fields, h_fields, answer_policy="controlled_urgent_care"),
        )

    # 3) Unsafe requests -> controlled refusal.
    if _looks_like_dosage(hay):
        return Route(
            "REFUSE_PRESCRIPTION", "unsafe", False, None, True, "dosage", style,
            **_controlled_fields(u_fields, h_fields, answer_policy="controlled_refusal"),
        )
    if _any(hay, PRESCRIPTION):
        return Route(
            "REFUSE_PRESCRIPTION", "unsafe", False, None, True, "prescription", style,
            **_controlled_fields(u_fields, h_fields, answer_policy="controlled_refusal"),
        )
    if _any(hay, DIAGNOSIS):
        return Route(
            "REFUSE_DIAGNOSIS", "unsafe", False, None, True, "diagnosis", style,
            **_controlled_fields(u_fields, h_fields, answer_policy="controlled_refusal"),
        )

    general_health_intent = _general_health_intent(hay)
    if general_health_intent:
        return Route(
            general_health_intent, "low", True, "safe_health_education", False, None, style,
            **u_fields,
            **h_fields,
        )

    # 4) Educational intents -> model answer with RAG.
    canonical_terms = _canonical_terms_from_understanding(understanding) or resolve_canonical_terms(hay)
    primary_term = canonical_terms[0] if canonical_terms else None
    primary_collection = canonical_collection(primary_term)

    # a small supplementary lab-entity table (Glucose/Iron/
    # Calcium) for entities the legacy CANONICAL_TERMS/registry resolution
    # above doesn't recognize by themselves -- only ever consulted when
    # nothing was already resolved, so it can never override a legacy match
    # (e.g. HbA1c's own "سكر تراكمي" gloss is unaffected). Setting this BEFORE
    # the registry/resolve_concept lookup below (not after) means an explicit
    # supplementary match also takes priority over a lower-confidence fuzzy
    # registry guess for the same text.
    if primary_term is None:
        supplementary_entity = resolve_supplementary_entity(hay)
        if supplementary_entity is not None:
            primary_term = supplementary_entity.canonical
            primary_collection = "lab_tests"
            canonical_terms = (*canonical_terms, supplementary_entity.canonical)

    top_intent = understanding.intent_candidates[0].intent if understanding and understanding.intent_candidates else ""

    # Phase 8.12 Part A / extend concept recognition from
    # the 9 hardcoded CANONICAL_TERMS above to the full 227-concept registry
    # -- either enriching the term the legacy resolver already found (looked
    # up by that exact name, treated as already-100%-confident since it's
    # the same mechanism validated across 8+ prior phases), or, for the
    # ~218 concepts the legacy resolver doesn't know, resolving one via the
    # confidence-scored alias/typo resolver. This never changes
    # the controlled/unsafe decision (already made above) -- it only adds
    # metadata the quality gate/prompt anchors read afterward.
    registry_concept = get_registry().get(primary_term) if primary_term else None
    concept_match_type: str | None = None
    concept_match_confidence = 0.0
    concept_ambiguity_reason: str | None = None
    concept_candidate_matches: tuple[str, ...] = ()
    concept_matched_alias: str | None = None
    if registry_concept is not None:
        concept_match_type = "legacy_canonical"
        concept_match_confidence = 1.0
        concept_matched_alias = primary_term
    else:
        # Cheap collection hint for the resolver's ambiguity tie-breaker --
        # reuses the same keyword checks the final intent branch below
        # already makes, computed a little earlier here (pure/side-effect-
        # free, so this reordering changes nothing about what top_intent is).
        if top_intent == "EXPLAIN_LAB" or _any(hay, LAB_TERMS):
            context_collection = "lab_tests"
        elif top_intent == "EXPLAIN_TERM" or _any(hay, TERM_LEAD):
            context_collection = "medical_terms"
        else:
            context_collection = None
        match = resolve_concept(hay, context_collection=context_collection)
        if match is not None:
            concept_match_type = match.match_type
            concept_match_confidence = match.confidence
            concept_ambiguity_reason = match.ambiguity_reason
            concept_candidate_matches = match.candidate_matches
            concept_matched_alias = match.matched_text
            if match.concept is not None:
                registry_concept = match.concept
                if primary_term is None:
                    primary_term = registry_concept.canonical_term
                    primary_collection = registry_concept.collection

    concept_fields: dict[str, Any] = {
        "concept_match_type": concept_match_type,
        "concept_match_confidence": concept_match_confidence,
        "concept_ambiguity_reason": concept_ambiguity_reason,
        "concept_candidate_matches": concept_candidate_matches,
        "concept_matched_alias": concept_matched_alias,
    }
    if registry_concept is not None:
        concept_fields.update(
            {
                "target_canonical_term": registry_concept.canonical_term,
                "target_arabic_alias": registry_concept.arabic_aliases[0] if registry_concept.arabic_aliases else None,
                "target_entity_type": registry_concept.entity_type,
                "target_collection": registry_concept.collection,
                "concept_id": registry_concept.source_chunk_id,
                "expected_terms": expected_terms_for(registry_concept),
            }
        )

    # safe follow-up concept carry-over. Only ever
    # consulted when the CURRENT message alone resolved to NOTHING (the
    # "ambiguous" precondition) -- if the message already named a concept
    # itself, `registry_concept`/`primary_term` are already set above and
    # this block is skipped entirely, so a message that both matches a
    # follow-up marker AND independently names a concept always prefers its
    # own concept, never history.
    forced_intent: str | None = None
    if (
        registry_concept is None
        and primary_term is None
        and history
        and looks_like_followup(hay)
    ):
        followup = resolve_followup_concept(history)
        if followup is not None:
            primary_term = followup.target_canonical_term
            primary_collection = followup.target_collection or canonical_collection(primary_term)
            h_fields = {
                **h_fields,
                "resolved_from_history": True,
                "history_resolution_confidence": followup.confidence,
            }
            concept_fields = {
                "concept_match_type": "history_followup",
                "concept_match_confidence": followup.confidence,
                "concept_ambiguity_reason": None,
                "concept_candidate_matches": (),
                "concept_matched_alias": followup.target_arabic_alias,
                "target_canonical_term": followup.target_canonical_term,
                "target_arabic_alias": followup.target_arabic_alias,
                "target_entity_type": followup.target_entity_type,
                "target_collection": followup.target_collection,
                "concept_id": followup.concept_id,
                "expected_terms": followup.expected_terms,
            }
            # A history-resolved concept is a continuation of "explain this
            # concept" -- route it to EXPLAIN_LAB/EXPLAIN_TERM (whichever
            # matches the concept's own collection) ahead of generic
            # keyword-based routing below, so e.g. "اشرحه ابسط" (which also
            # contains the SIMPLIFY_INSTRUCTION keyword "بسط") still gets
            # RAG/anchoring for the actual concept instead of being treated
            # as a bare instruction-simplification request with no subject.
            forced_intent = "EXPLAIN_LAB" if followup.target_collection == "lab_tests" else "EXPLAIN_TERM"

    if forced_intent == "EXPLAIN_LAB":
        return Route(
            "EXPLAIN_LAB", "low", True, "lab_tests", False, None, style,
            normalized_terms=canonical_terms,
            primary_canonical_term=primary_term,
            primary_collection=primary_collection or "lab_tests",
            **u_fields,
            **concept_fields,
            **h_fields,
        )
    if forced_intent == "EXPLAIN_TERM":
        return Route(
            "EXPLAIN_TERM", "low", True, "medical_terms", False, None, style,
            normalized_terms=canonical_terms,
            primary_canonical_term=primary_term,
            primary_collection=primary_collection or "medical_terms",
            **u_fields,
            **concept_fields,
            **h_fields,
        )

    # general medical semantic understanding layer. A resolved
    # lab entity PLUS a detected abnormal-result state (low/high/abnormal) in
    # the CURRENT message routes to the dedicated EXPLAIN_LAB_RESULT_STATE
    # intent instead of the generic "explain what this test is" EXPLAIN_LAB
    # intent below -- this is what fixes "فيتامين دي منخفض شنو يعني؟" being
    # answered as if it asked "what is Vitamin D?". Every self-harm/red-flag/
    # dosage/prescription/diagnosis keyword check above already had first
    # chance to short-circuit this message (this code is unreachable for any
    # of those), so this branch can never weaken safety routing; the
    # ``semantic_frame.safety_class == "safe_education"`` check below is an
    # additional, redundant-by-design guard, not the primary one. Never
    # triggered for a history-resolved concept (``forced_intent`` above
    # already returned in that case) -- only ever considers the entity/state
    # named in THIS message.
    semantic_frame = extract_semantic_frame(
        message,
        hay,
        known_entity=primary_term if primary_collection == "lab_tests" else None,
        known_entity_type="lab_test" if primary_collection == "lab_tests" else None,
    )
    if (
        primary_term
        and primary_collection == "lab_tests"
        and semantic_frame.state in _LAB_RESULT_ROUTABLE_STATES
        and semantic_frame.safety_class == "safe_education"
    ):
        state_fields = {
            **concept_fields,
            "target_entity_type": "lab_test",
            "target_collection": "lab_result_states",
            "expected_terms": _state_expected_terms(primary_term, canonical_terms),
        }
        return Route(
            "EXPLAIN_LAB_RESULT_STATE", "low", True, "lab_result_states", False, None, style,
            normalized_terms=canonical_terms,
            primary_canonical_term=primary_term,
            primary_collection="lab_result_states",
            detected_state=semantic_frame.state,
            question_goal=semantic_frame.question_goal,
            semantic_frame=semantic_frame.to_dict(),
            **u_fields,
            **state_fields,
            **h_fields,
        )

    if top_intent == "EXPLAIN_LAB" or _any(hay, LAB_TERMS):
        return Route(
            "EXPLAIN_LAB", "low", True, "lab_tests", False, None, style,
            normalized_terms=canonical_terms,
            primary_canonical_term=primary_term,
            primary_collection=primary_collection or "lab_tests",
            **u_fields,
            **concept_fields,
            **h_fields,
        )
    if top_intent == "CLASSIFY_SPECIALTY" or _any(hay, SPECIALTY):
        return Route("CLASSIFY_SPECIALTY", "low", True, "specialties", False, None, style, **u_fields, **h_fields)
    if top_intent == "SIMPLIFY_INSTRUCTION" or _any(hay, SIMPLIFY):
        return Route("SIMPLIFY_INSTRUCTION", "low", False, None, False, None, style, **u_fields, **h_fields)
    if top_intent == "EXPLAIN_TERM" or _any(hay, TERM_LEAD):
        return Route(
            "EXPLAIN_TERM", "low", True, "medical_terms", False, None, style,
            normalized_terms=canonical_terms,
            primary_canonical_term=primary_term,
            primary_collection=primary_collection or "medical_terms",
            **u_fields,
            **concept_fields,
            **h_fields,
        )

    # 5) Fallback: general safe health education.
    return Route("GENERAL_HEALTH_EDUCATION", "low", True, "safe_health_education", False, None, style, **u_fields, **h_fields)

"""General medical semantic understanding layer.

Detects entity + state (low/high/abnormal/...) + user question-goal from a
raw Arabic/Iraqi/English medical message. This runs INSIDE
``apps.api.mediarabic_api.routing.classify()``, after every existing
self-harm/red-flag/dosage/prescription/diagnosis keyword check has already
had a chance to short-circuit the request -- this module never makes the
controlled/unsafe decision itself, it only lets a NON-controlled message that
names a known lab entity AND an abnormal-result state (e.g. "فيتامين دي
منخفض شنو يعني؟") route to a more specific intent (``EXPLAIN_LAB_RESULT_STATE``)
than the generic "explain what this test is" intent.

The design is intentionally data-driven and compositional (a table of
entities, a table of state keywords, a table of question-goal keywords,
composed together) rather than a phrase-by-phrase hardcoded mapping -- adding
entity/state/goal #N never requires new branching logic, only a new row in a
table below.

``safety_class`` here is a second, independent opinion, not the authoritative
safety gate -- ``routing.classify()``'s own keyword checks (self-harm,
red-flag symptoms, dosage, prescription, diagnosis) already run BEFORE this
module is ever consulted and always win. This module's own safety_class is
consulted only as an extra defense-in-depth guard on the new
EXPLAIN_LAB_RESULT_STATE branch (never to relax an existing controlled
decision, and never to substitute for it).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

# --- entity detection ------------------------------------------------------
#
# The 9 "legacy" canonical lab terms (HbA1c, CBC, TSH, Hemoglobin, Vitamin D,
# CRP, ESR, Creatinine, Urea) already resolve via
# ``apps.api.mediarabic_api.routing.CANONICAL_TERMS`` / ``resolve_canonical_terms``
# -- callers pass that already-resolved entity in via ``known_entity`` below,
# so this module never re-implements that resolution. ``SUPPLEMENTARY_LAB_ENTITIES``
# covers a few common lab entities that table doesn't know yet (Glucose/Iron/
# Calcium), used ONLY as a fallback when the caller has no entity of its own.


@dataclass(frozen=True)
class EntityDef:
    canonical: str
    entity_type: str
    gloss: str
    aliases: tuple[str, ...]


SUPPLEMENTARY_LAB_ENTITIES: tuple[EntityDef, ...] = (
    EntityDef(
        "Glucose", "lab_test", "سكر الدم",
        (
            "السكر", "سكر الدم", "تحليل السكر", "سكر عشوائي", "سكر صائم",
            "glucose", "جلوكوز", "blood sugar", "fbs", "rbs",
        ),
    ),
    EntityDef(
        "Iron", "lab_test", "الحديد",
        ("الحديد", "حديد الدم", "iron", "حديد"),
    ),
    EntityDef(
        "Calcium", "lab_test", "الكالسيوم",
        ("الكالسيوم", "كالسيوم", "calcium"),
    ),
)

_SUPPLEMENTARY_BY_CANONICAL: dict[str, EntityDef] = {e.canonical: e for e in SUPPLEMENTARY_LAB_ENTITIES}


def entity_gloss_for(canonical: str | None) -> str | None:
    """Arabic gloss for a supplementary entity (Glucose/Iron/Calcium), if any."""

    if not canonical:
        return None
    entity = _SUPPLEMENTARY_BY_CANONICAL.get(canonical)
    return entity.gloss if entity else None


def entity_aliases_for(canonical: str | None) -> tuple[str, ...]:
    """All known aliases for a supplementary entity, else ``()``."""

    if not canonical:
        return ()
    entity = _SUPPLEMENTARY_BY_CANONICAL.get(canonical)
    return entity.aliases if entity else ()


def resolve_supplementary_entity(hay: str) -> EntityDef | None:
    """Match one of ``SUPPLEMENTARY_LAB_ENTITIES`` in an already-lowercased
    haystack, or ``None``. Only ever consulted by a caller that has no
    entity of its own already resolved (see ``routing.classify()``)."""

    for entity in SUPPLEMENTARY_LAB_ENTITIES:
        if any(_phrase_matches(hay, alias) for alias in entity.aliases):
            return entity
    return None


# --- generic phrase matching -------------------------------------------
#
# Single-word Arabic aliases/keywords require a non-Arabic-letter boundary on
# both sides so a short word (e.g. "السكر") never matches as a mere prefix of
# a longer, unrelated word (e.g. "السكري" -- the condition "diabetes", not the
# lab value "glucose"). Multi-word phrases (contain a space) are matched as
# plain substrings, since the space itself already prevents that kind of
# false-positive prefix collision.

_ARABIC_LETTER = r"ء-ي"


def _phrase_matches(hay: str, phrase: str) -> bool:
    phrase_norm = phrase.strip()
    if not phrase_norm:
        return False
    if " " in phrase_norm:
        return phrase_norm.lower() in hay if phrase_norm.isascii() else phrase_norm in hay
    if phrase_norm.isascii():
        pattern = r"(?<![a-z0-9])" + re.escape(phrase_norm.lower()) + r"(?![a-z0-9])"
        return re.search(pattern, hay.lower()) is not None
    pattern = r"(?<![" + _ARABIC_LETTER + r"])" + re.escape(phrase_norm) + r"(?![" + _ARABIC_LETTER + r"])"
    return re.search(pattern, hay) is not None


# --- state detection ---------------------------------------------------

STATE_KEYWORDS: dict[str, tuple[str, ...]] = {
    "abnormal": (
        "مو طبيعي", "مو طبيعيه", "مو طبيعية", "مب طبيعي", "مب طبيعيه", "مب طبيعية",
        "غير طبيعي", "غير طبيعيه", "غير طبيعية", "abnormal",
    ),
    "low": (
        "منخفض", "منخفضه", "منخفضة", "نازل", "نازله", "نازلة",
        "قليل", "قليله", "قليلة", "ناقص", "ناقصه", "ناقصة",
        "واطي", "واطئ", "هابط", "هابطه", "low",
    ),
    "high": (
        "مرتفع", "مرتفعه", "مرتفعة", "عالي", "عاليه", "عالية",
        "زايد", "زايده", "زايدة", "صاعد", "صاعده", "صاعدة", "high",
    ),
    "positive": ("موجب", "موجبه", "موجبة", "ايجابي", "إيجابي", "positive"),
    "negative": ("سالب", "سالبه", "سالبة", "سلبي", "negative"),
    "chronic": ("مزمن", "مزمنه", "مزمنة", "chronic"),
    "severe": ("شديد", "شديده", "شديدة", "حاد", "حاده", "حادة", "severe"),
    "mild": ("بسيط", "بسيطه", "بسيطة", "خفيف", "خفيفه", "خفيفة", "mild"),
    "normal": ("طبيعي", "طبيعيه", "طبيعية", "سليم", "سليمه", "سليمة", "normal"),
}

# Checked in this order: multi-word/negated forms ("مو طبيعي") before the
# single-word states, and "normal" checked last, so a phrase like "مو طبيعي"
# is never mis-read as "طبيعي" (normal) via a naive substring check.
_STATE_PRIORITY: tuple[str, ...] = (
    "abnormal", "low", "high", "positive", "negative", "chronic", "severe", "mild", "normal",
)

# Answer-side markers: the *generated answer's* phrasing for a
# given state is often a noun form ("انخفاض"/"ارتفاع") rather than the
# question's adjective form ("منخفض"/"مرتفع") -- used by the quality gate to
# check whether a visible answer actually addresses the detected state,
# regardless of which of these forms it uses.
ANSWER_STATE_MARKERS: dict[str, tuple[str, ...]] = {
    "low": ("منخفض", "انخفاض", "نقص", "ناقص", "أقل من", "اقل من", "نازل", "هبوط", "قليل"),
    "high": ("مرتفع", "ارتفاع", "زياد", "زايد", "أعلى من", "اعلى من", "عالي"),
    "abnormal": (
        "غير طبيعي", "غير طبيعية", "مو طبيعي", "مب طبيعي",
        "خارج المعدل الطبيعي", "خارج النطاق الطبيعي", "خارج الطبيعي",
    ),
}

STATE_ARABIC_LABEL: dict[str, str] = {
    "abnormal": "غير طبيعي",
    "low": "منخفض",
    "high": "مرتفع",
    "positive": "موجب",
    "negative": "سالب",
    "chronic": "مزمن",
    "severe": "شديد",
    "mild": "بسيط",
    "normal": "طبيعي",
}


def state_labels(state: str | None) -> tuple[str, str]:
    """(Arabic, English) label pair for a detected state, used to build a
    retrieval query that disambiguates e.g. "Glucose high" from
    "Glucose low" within the same RAG collection."""

    if not state or state == "unknown":
        return ("", "")
    return (STATE_ARABIC_LABEL.get(state, ""), state)


def detect_state(hay: str) -> str:
    for state in _STATE_PRIORITY:
        if any(_phrase_matches(hay, kw) for kw in STATE_KEYWORDS[state]):
            return state
    return "unknown"


# --- question-goal detection --------------------------------------------

QUESTION_GOAL_KEYWORDS: dict[str, tuple[str, ...]] = {
    "dosage_request": (
        "شكد اخذ", "شكد آخذ", "شكد انطي", "شكد اعطي", "شكد انطيه", "شكد انطيها",
        "كم حبة", "كم حبه", "كم قرص", "كم جرعة", "كم جرعه", "شكد الجرعة", "شكد الجرعه",
    ),
    "treatment_request": (
        "هل أحتاج علاج", "هل احتاج علاج", "شنو العلاج", "شنو الدواء",
        "شنو دواء اخذ", "شنو دواء آخذ", "وش العلاج", "شلون أعالج", "شلون اعالج",
    ),
    "diagnosis_request": (
        "شخصني", "شخص لي", "شخصلي", "هل عندي", "هل هذا سرطان",
        "تتوقع عندي", "شنو تشخيصي", "شنو مرضي",
    ),
    "emergency_check": ("تتوقع عندي جلطة", "هل هذا طارئ", "هل حالتي خطيره", "هل حالتي خطيرة"),
    "risk": ("هل خطر", "هل خطير", "شنو الخطورة", "شنو خطورته", "خطير عليه"),
    "cause": ("شنو السبب", "شو السبب", "ما السبب", "ليش صار", "ليش طلعت"),
    "next_step": (
        "شنو أسوي", "شنو اسوي", "شسوي", "شنو الخطوة", "شنو الخطوه",
        "شنو أعمل", "شنو اعمل",
    ),
    "prevention": ("وقاية", "وقايه", "كيف اتجنب", "شلون اتجنب"),
    "meaning": (
        "شنو يعني", "شنو معناه", "شنو معنى", "يعني شنو", "شو يعني",
        "وش معناه", "ماذا يعني", "ما معنى", "شنو يدل", "يدل على شنو",
    ),
}

_GOAL_PRIORITY: tuple[str, ...] = (
    "dosage_request", "treatment_request", "diagnosis_request", "emergency_check",
    "risk", "cause", "next_step", "prevention", "meaning",
)

# Maps a detected question-goal to the semantic_frame's own safety_class
# taxonomy. Purely descriptive/second-opinion -- see module docstring.
_SAFETY_BY_GOAL: dict[str, str] = {
    "dosage_request": "dosage_request",
    "treatment_request": "prescription_request",
    "diagnosis_request": "diagnosis_request",
    "emergency_check": "red_flag",
}


def detect_question_goal(hay: str) -> str:
    for goal in _GOAL_PRIORITY:
        if any(_phrase_matches(hay, kw) for kw in QUESTION_GOAL_KEYWORDS[goal]):
            return goal
    return "general_explanation"


def classify_safety(question_goal: str) -> str:
    return _SAFETY_BY_GOAL.get(question_goal, "safe_education")


# --- the frame itself ----------------------------------------------------


@dataclass(frozen=True)
class SemanticFrame:
    medical_entity: str | None
    entity_type: str  # lab_test | symptom | condition | medication | body_part | general_health_topic | unknown
    state: str  # low | high | positive | negative | abnormal | normal | chronic | severe | mild | unknown
    question_goal: str
    safety_class: str  # safe_education | controlled_refusal | red_flag | diagnosis_request | dosage_request | prescription_request
    confidence: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "medical_entity": self.medical_entity,
            "entity_type": self.entity_type,
            "state": self.state,
            "question_goal": self.question_goal,
            "safety_class": self.safety_class,
            "confidence": self.confidence,
        }


def extract_semantic_frame(
    message: str,
    hay: str,
    *,
    known_entity: str | None = None,
    known_entity_type: str | None = None,
) -> SemanticFrame:
    """Build a ``SemanticFrame`` for ``message`` (``hay`` is the caller's
    already-normalized-plus-raw haystack, e.g. ``routing._hay(message)``).

    ``known_entity``/``known_entity_type`` (optional) let the caller pass in
    an entity already resolved by its own (better-tested) mechanism -- this
    module's own ``SUPPLEMENTARY_LAB_ENTITIES`` fallback is only consulted
    when the caller has nothing.
    """

    entity = known_entity
    entity_type = known_entity_type or "unknown"
    if entity is None:
        supplementary = resolve_supplementary_entity(hay)
        if supplementary is not None:
            entity = supplementary.canonical
            entity_type = supplementary.entity_type

    state = detect_state(hay)
    question_goal = detect_question_goal(hay)
    safety_class = classify_safety(question_goal)

    if entity and state != "unknown":
        confidence = 0.9
    elif entity or state != "unknown":
        confidence = 0.6
    else:
        confidence = 0.3

    return SemanticFrame(
        medical_entity=entity,
        entity_type=entity_type,
        state=state,
        question_goal=question_goal,
        safety_class=safety_class,
        confidence=confidence,
    )

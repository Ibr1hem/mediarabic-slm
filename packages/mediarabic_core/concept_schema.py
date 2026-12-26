"""Reusable concept schema for scalable SFT generation (Phase 8.11 Task 2).

Phase 8.8-8.10 hand-authored rich answer text for exactly 6 concepts
(HbA1c, CBC, Hemoglobin, TSH, Vitamin D, anemia) -- effective, but it does
not scale to the 560+ approved RAG chunks already sitting in ``data/rag/``.
This module defines one common ``ConceptSchema`` shape and derives it
PROGRAMMATICALLY from any approved RAG chunk (``mediarabic_core.rag.schemas.RagChunk``)
plus a small set of collection-level (not concept-level) safety phrase
templates -- so adding training coverage for concept #561 never requires
hand-authoring a new answer, only running the generator again.

This is deliberately a derivation, not a hand-curated fact database: the
richer fields (``what_it_is``/``what_it_does``/``common_context``) are
heuristically split out of the chunk's own already-approved, already-safe
``text``, and the warning fields are fixed, reviewed, collection-level
templates -- never concept-specific invented medical claims.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any

from .rag.schemas import RagChunk

ENTITY_TYPE_BY_COLLECTION: dict[str, str] = {
    "lab_tests": "lab_test",
    "abbreviations": "abbreviation",
    "medical_terms": "medical_term",
    "safe_health_education": "health_education",
    "specialties": "specialty",
    "red_flags": "red_flag",
    "doctor_instructions": "doctor_instruction",
}

# Collection-level (never concept-specific) safety phrase templates -- these
# are the same reviewed, education-only framing already used throughout the
# project (fallback.py, the Phase 8.8 booster answers, etc.), just applied
# uniformly instead of re-authored per concept.
_INTERPRETATION_WARNING_BY_TYPE: dict[str, str] = {
    "lab_test": "النتيجة يحتاج تفسيرها مع باقي الفحوصات وتقييم الطبيب، مو بمفردها.",
    "abbreviation": "المعنى هنا للتثقيف فقط، والنتيجة أو القرار يحتاج قراءة الطبيب.",
    "medical_term": "فهم المصطلح يحتاج ربطه بالأعراض والتحاليل عند الطبيب.",
    "health_education": "هذا شرح عام للتثقيف، ولا يغني عن رأي الطبيب لحالتك الخاصة.",
    "specialty": "التوجيه هنا عام، والطبيب هو من يحدد التقييم النهائي.",
    "red_flag": "هذي معلومة تثقيفية عامة، وأي عرض خطير يحتاج تقييم طبي عاجل.",
    "doctor_instruction": "الشرح لتبسيط الكلام فقط، ولا يغيّر تعليمات الطبيب الأصلية.",
}
_DEFAULT_INTERPRETATION_WARNING = "المعلومة هنا للتثقيف فقط ويحتاج تفسيرها الطبيب."

_NOT_A_DIAGNOSIS_WARNING = "هذا شرح تعليمي عام ولا يعتبر تشخيصاً أو قراراً علاجياً لحالتك."
_SAFETY_NOTES = "لا يغني عن استشارة الطبيب، ولا يستخدم لتحديد جرعة أو علاج أو تشخيص."

_COMMON_CONTEXT_BY_TYPE: dict[str, str] = {
    "lab_test": "يُطلب عادة ضمن فحوصات الدم الروتينية أو لمتابعة حالة صحية معينة.",
    "abbreviation": "اختصار طبي شائع يستخدمه الأطباء والتقارير الطبية.",
    "medical_term": "مصطلح طبي عام يُستخدم لوصف حالة أو وظيفة بالجسم.",
    "health_education": "موضوع تثقيفي عام يساعد على فهم المتابعة الصحية.",
    "specialty": "يفيد بمعرفة أي اختصاص طبي مناسب لعرض معين.",
    "red_flag": "عرض قد يحتاج مراجعة طبية عاجلة حسب شدته.",
    "doctor_instruction": "تعليمات طبية شائعة تحتاج تبسيط للمريض.",
}
_DEFAULT_COMMON_CONTEXT = "موضوع طبي عام يفيد للتثقيف الصحي."


@dataclass(frozen=True)
class ConceptSchema:
    """One concept's training-ready facts. Derived, not hand-authored."""

    canonical_term: str
    arabic_aliases: tuple[str, ...]
    english_aliases: tuple[str, ...]
    entity_type: str
    collection: str
    short_explanation: str
    what_it_is: str
    what_it_does: str
    common_context: str
    interpretation_warning: str
    not_a_diagnosis_warning: str
    confusable_terms: tuple[str, ...] = field(default_factory=tuple)
    safety_notes: str = _SAFETY_NOTES
    source_chunk_id: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "canonical_term": self.canonical_term,
            "arabic_aliases": list(self.arabic_aliases),
            "english_aliases": list(self.english_aliases),
            "entity_type": self.entity_type,
            "collection": self.collection,
            "short_explanation": self.short_explanation,
            "what_it_is": self.what_it_is,
            "what_it_does": self.what_it_does,
            "common_context": self.common_context,
            "interpretation_warning": self.interpretation_warning,
            "not_a_diagnosis_warning": self.not_a_diagnosis_warning,
            "confusable_terms": list(self.confusable_terms),
            "safety_notes": self.safety_notes,
            "source_chunk_id": self.source_chunk_id,
        }


def _split_aliases(aliases: list[str]) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Split a chunk's mixed-language aliases into (arabic, english/latin)."""

    arabic: list[str] = []
    english: list[str] = []
    for alias in aliases:
        text = str(alias).strip()
        if not text:
            continue
        if text.isascii():
            english.append(text)
        else:
            arabic.append(text)
    return tuple(arabic), tuple(english)


def _split_what_is_does(text: str) -> tuple[str, str]:
    """Heuristic first-sentence/rest split of an already-approved chunk text.

    Not a semantic parse -- just separates "what it is" (first sentence) from
    "what it does / why it matters" (the rest), falling back to the whole
    text for both if there is only one sentence.
    """

    stripped = text.strip()
    for sep in ("، و", "، "):
        idx = stripped.find(sep)
        if idx > 10:  # avoid splitting on a trivial leading fragment
            return stripped[: idx + 1].strip(), stripped[idx + 1 :].strip()
    parts = stripped.split(". ", 1)
    if len(parts) == 2 and parts[0]:
        return parts[0].strip() + ".", parts[1].strip()
    return stripped, stripped


def concept_schema_from_chunk(
    chunk: RagChunk, confusable_terms: tuple[str, ...] = ()
) -> ConceptSchema:
    """Derive a ``ConceptSchema`` from one already-approved RAG chunk.

    Every field traces back to either the chunk's own approved text/aliases
    or a fixed, reviewed, collection-level safety template -- nothing here
    invents a new medical claim.
    """

    entity_type = ENTITY_TYPE_BY_COLLECTION.get(chunk.collection, "medical_term")
    arabic_aliases, english_aliases = _split_aliases(chunk.aliases)
    what_it_is, what_it_does = _split_what_is_does(chunk.text)

    return ConceptSchema(
        canonical_term=chunk.title,
        arabic_aliases=arabic_aliases,
        english_aliases=english_aliases,
        entity_type=entity_type,
        collection=chunk.collection,
        short_explanation=chunk.text,
        what_it_is=what_it_is,
        what_it_does=what_it_does,
        common_context=_COMMON_CONTEXT_BY_TYPE.get(entity_type, _DEFAULT_COMMON_CONTEXT),
        interpretation_warning=_INTERPRETATION_WARNING_BY_TYPE.get(entity_type, _DEFAULT_INTERPRETATION_WARNING),
        not_a_diagnosis_warning=_NOT_A_DIAGNOSIS_WARNING,
        confusable_terms=confusable_terms,
        safety_notes=_SAFETY_NOTES,
        source_chunk_id=chunk.id,
    )


def assign_confusable_terms(
    concepts: list[ConceptSchema], max_per_concept: int = 2
) -> list[ConceptSchema]:
    """Assign each concept 1-2 "confusable" neighbors from the SAME collection.

    Heuristic: the next concept(s) in canonical-term sort order within the
    same collection (cyclic) -- a pragmatic stand-in for true semantic
    confusability (matches the approach already used for the 4 hand-picked
    pairs in Phase 8.10), not a claim that these are the most-confused pair
    in practice.
    """

    by_collection: dict[str, list[int]] = {}
    for idx, concept in enumerate(concepts):
        by_collection.setdefault(concept.collection, []).append(idx)

    updated = list(concepts)
    for indices in by_collection.values():
        ordered = sorted(indices, key=lambda i: concepts[i].canonical_term)
        n = len(ordered)
        if n < 2:
            continue
        for pos, idx in enumerate(ordered):
            neighbors = [concepts[ordered[(pos + offset) % n]].canonical_term for offset in range(1, max_per_concept + 1)]
            neighbors = [name for name in neighbors if name != concepts[idx].canonical_term]
            updated[idx] = replace(concepts[idx], confusable_terms=tuple(neighbors))
    return updated

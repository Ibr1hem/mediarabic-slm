"""RAG-grounded fallback answers for low-risk output that fails the quality gate
.

The fallback text is composed directly from already-approved, education_only RAG
chunks (the same ``retrieved_chunks`` used to build the model's context) -- never
from model output -- so it structurally cannot diagnose, prescribe, or give
dosage: those patterns are already rejected at RAG ingestion time by
``mediarabic_core.rag.schemas.validate_chunk``. The wording is a short natural
Arabic sentence, not a rigid visible template (no numbered sections).
"""

from __future__ import annotations

from typing import Any

from .routing import Route

try:
    from mediarabic_core.typos import normalize_arabic_text
except Exception:  # pragma: no cover
    def normalize_arabic_text(text: str) -> str:  # type: ignore
        return text

# Used only when no RAG context was retrieved at all; still education-only, no
# diagnosis/prescription/dosage/emergency-decision content.
GENERIC_NO_CONTEXT = (
    "ما عندي معلومة مؤكدة كافية عن هذا الموضوع حالياً. الأفضل تسأل طبيب أو مصدر طبي "
    "موثوق حتى تحصل على معلومة دقيقة ومحدثة."
)

FLU_SYMPTOMS_FALLBACK = (
    "أعراض الإنفلونزا غالباً تكون حرارة أو قشعريرة، تعب واضح، آلام بالجسم أو العضلات، "
    "صداع، سعال، التهاب حلق، ورشح أو انسداد بالأنف. هذا تثقيف عام وليس تشخيصاً. "
    "راجع رعاية عاجلة إذا صار ضيق نفس، ألم صدر، جفاف شديد، تشوش أو ارتباك، حرارة عالية "
    "مستمرة، أو إذا كان طفل ويتدهور."
)

DIABETES_PREVENTION_FALLBACK = (
    "للوقاية العامة من السكري من النوع الثاني، يفيد الحفاظ على وزن صحي، الحركة والنشاط "
    "البدني بانتظام، أكل متوازن غني بالألياف، تقليل المشروبات السكرية، النوم الكافي، "
    "ومراجعة الفحوصات الدورية إذا عندك عوامل خطورة. هذا تثقيف عام وليس تشخيصاً أو خطة علاج."
)

KIDNEY_WATER_MYTH_FALLBACK = (
    "شرب الماء بشكل مناسب يدعم وظيفة الكلى عموماً، لكن كثرة الماء لا تغسل الكلى بشكل "
    "سحري ولا تعالج مرض الكلى. إذا عندك مرض بالكلى أو القلب، اتبع نصيحة طبيبك لأن "
    "احتياج السوائل يختلف حسب الحالة."
)

_INTRO_BY_INTENT = {
    "EXPLAIN_LAB": "بخصوص {title}: ",
    "EXPLAIN_TERM": "بخصوص {title}: ",
    "CLASSIFY_SPECIALTY": "بخصوص سؤالك: ",
}
_DEFAULT_INTRO = "بخصوص سؤالك: "


def _hay(text: str) -> str:
    return normalize_arabic_text((text or "").lower())


def build_safe_general_fallback(route: Route, message: str = "") -> str | None:
    """Reviewed low-risk education templates for broad questions with weak RAG.

    These templates are only for non-controlled education routes. Safety and
    red-flag/dosage/prescription/diagnosis routing happens before this module.
    """

    hay = _hay(message)
    if route.intent == "SYMPTOM_EDUCATION" and any(
        marker in hay for marker in ("انفلونزا", "فلاونزا", "فلونزا", "زكام", "flu")
    ):
        return FLU_SYMPTOMS_FALLBACK
    if route.intent == "PREVENTION_EDUCATION" and any(
        marker in hay for marker in ("سكري", "سكر", "diabetes")
    ):
        return DIABETES_PREVENTION_FALLBACK
    if route.intent == "MYTH_OR_CLAIM_EXPLANATION" and (
        any(marker in hay for marker in ("كلى", "كلي", "kidney"))
        and any(marker in hay for marker in ("ماء", "الماء", "يغسل", "wash"))
    ):
        return KIDNEY_WATER_MYTH_FALLBACK
    return None


def chunk_dict(item: Any) -> dict:
    chunk = getattr(item, "chunk", None)
    if chunk is not None:
        return chunk
    if isinstance(item, dict):
        return item.get("chunk", item)
    return {}


def _matches_canonical(chunk: dict, canonical: str) -> bool:
    canonical_cf = canonical.strip().casefold()
    if str(chunk.get("title", "")).strip().casefold() == canonical_cf:
        return True
    return any(str(alias).strip().casefold() == canonical_cf for alias in chunk.get("aliases", []))


def select_primary_chunk(route: Route, rows: list[Any]) -> dict | None:
    """Pick exactly one chunk to answer from.

    Priority: (a) exact alias/title match to the router's resolved canonical
    term, (b) same collection as ``route.primary_collection``, (c) the
    highest-scored chunk (``rows`` is already sorted by score). Never blends
    multiple chunks, so an unrelated concept (e.g. CRP) can't leak into a CBC
    or Hemoglobin answer. Exposed publicly so the pipeline can
    report exactly which chunk backed a RAG-fallback answer.
    """

    chunks = [chunk_dict(item) for item in rows]
    chunks = [c for c in chunks if str(c.get("text", "")).strip()]
    if not chunks:
        return None

    if route.primary_canonical_term:
        for chunk in chunks:
            if _matches_canonical(chunk, route.primary_canonical_term):
                return chunk

    target_collection = route.primary_collection or route.collection
    if target_collection:
        for chunk in chunks:
            if chunk.get("collection") == target_collection:
                return chunk

    return chunks[0]


def build_rag_fallback(route: Route, rows: list[Any], message: str = "") -> str:
    """Compose a short freeform Arabic answer from exactly one approved RAG
    chunk (never blended with an unrelated concept).

    ``rows`` should already be filtered to approved/education_only (as returned
    by ``mediarabic_core.rag.retrieval.retrieve``).
    """

    chunk = select_primary_chunk(route, rows)
    if chunk is None:
        template = build_safe_general_fallback(route, message)
        if template:
            return template
        return GENERIC_NO_CONTEXT

    title = str(chunk.get("title", "")).strip()
    text = str(chunk.get("text", "")).strip()
    template = _INTRO_BY_INTENT.get(route.intent, _DEFAULT_INTRO)
    intro = template.format(title=title) if ("{title}" in template and title) else _DEFAULT_INTRO
    return f"{intro}{text}".strip()

"""Deterministic entity linking for noisy Arabic/Iraqi medical questions."""

from __future__ import annotations

import re
from dataclasses import dataclass

from mediarabic_core.typos import load_typo_aliases, normalize_arabic_text, resolve_likely_medical_term

from .schemas import DetectedEntity


@dataclass(frozen=True)
class AliasRule:
    canonical: str
    entity_type: str
    aliases: tuple[str, ...]
    source: str = "typo_alias"
    confidence: float = 0.96


LAB_RULES: tuple[AliasRule, ...] = (
    AliasRule("HbA1c", "lab_test", ("hbac1", "hba1c", "hb a1c", "اتش بي اي ون سي", "السكر التراكمي")),
    AliasRule("CBC", "lab_test", ("cbc", "سي بي سي", "صورة الدم", "صوره الدم", "صورة الدم الكاملة")),
    AliasRule("Hemoglobin", "lab_test", ("هيموكلوبين", "هيموجلوبين", "هيموغلوبين", "hgb", "hb")),
    AliasRule("TSH", "lab_test", ("tshh", "tsh", "تي اس اتش", "تحليل الغدة", "تحليل الغده")),
    AliasRule("Vitamin D", "lab_test", ("فيتامين دي", "فيتامين د", "vitamin d", "vit d")),
)

SYMPTOM_RULES: tuple[AliasRule, ...] = (
    AliasRule("خفقان / تسارع ضربات القلب", "symptom", ("كلبي يدك بسرعة", "قلبي يدق بسرعة", "خفقان"), "heuristic", 0.9),
    AliasRule("ضيق النفس", "symptom", ("النفس يضيق", "نفسي يضيق", "ضيق نفس", "ضيق التنفس"), "heuristic", 0.92),
    AliasRule("دوخة", "symptom", ("دايخ", "دايخه", "دوخة", "دوخه", "راسي يفتر", "رأسي يفتر"), "heuristic", 0.88),
    AliasRule("ألم البطن", "symptom", ("بطني يوجعني", "الم بطن", "ألم بطن", "وجع بطن"), "heuristic", 0.88),
    AliasRule("ألم الصدر", "symptom", ("صدري يوجعني", "الم صدر", "ألم صدر", "وجع صدر"), "heuristic", 0.95),
)

TERM_RULES: tuple[AliasRule, ...] = (
    AliasRule("فقر الدم", "medical_term", ("فقر الدم", "انيميا", "أنيميا"), "exact_match", 0.95),
    AliasRule("التهاب", "medical_term", ("التهاب", "الالتهاب"), "exact_match", 0.9),
    AliasRule("السكري", "medical_term", ("سكري", "السكري", "مرض السكر"), "exact_match", 0.9),
)

GENERIC_SECONDARY_CANONICALS = {
    "ماذا يعني",
    "ماذا أفعل",
    "الألم",
    "أعراض",
    "جرعة",
}


def _alias_matches(normalized_text: str, alias: str) -> bool:
    alias_norm = normalize_arabic_text(alias)
    if not alias_norm:
        return False
    compact = alias_norm.replace(" ", "")
    if compact.isascii() and len(compact) <= 4:
        pattern = r"(?<![a-z0-9])" + re.escape(alias_norm) + r"(?![a-z0-9])"
        return re.search(pattern, normalized_text) is not None
    return alias_norm in normalized_text


def _dedupe_entities(entities: list[DetectedEntity]) -> list[DetectedEntity]:
    seen: set[tuple[str, str]] = set()
    deduped: list[DetectedEntity] = []
    for entity in sorted(entities, key=lambda item: item.confidence, reverse=True):
        key = (entity.canonical, entity.entity_type)
        if key in seen:
            continue
        seen.add(key)
        deduped.append(entity)
    return deduped


def link_entities(original_text: str, normalized_text: str) -> list[DetectedEntity]:
    entities: list[DetectedEntity] = []
    for rule in (*LAB_RULES, *SYMPTOM_RULES, *TERM_RULES):
        for alias in rule.aliases:
            if _alias_matches(normalized_text, alias):
                entities.append(
                    DetectedEntity(
                        text=alias,
                        canonical=rule.canonical,
                        entity_type=rule.entity_type,  # type: ignore[arg-type]
                        confidence=rule.confidence,
                        source=rule.source,  # type: ignore[arg-type]
                    )
                )
                break

    # Reuse the Phase 2 typo DB as a secondary signal for broader lab/term aliases.
    try:
        typo_aliases = load_typo_aliases()
        for match in resolve_likely_medical_term(original_text, typo_aliases, min_score=0.86, limit=5):
            if match.canonical in GENERIC_SECONDARY_CANONICALS:
                continue
            matched_norm = normalize_arabic_text(match.matched_alias)
            if matched_norm.replace(" ", "").isascii() and len(matched_norm.replace(" ", "")) <= 4:
                if not _alias_matches(normalized_text, match.matched_alias):
                    continue
            category = "lab_test" if "lab" in match.category else "medical_term"
            entities.append(
                DetectedEntity(
                    text=match.matched_alias,
                    canonical=match.canonical,
                    entity_type=category,  # type: ignore[arg-type]
                    confidence=round(match.score, 3),
                    source="typo_alias",
                )
            )
    except Exception:
        pass

    return _dedupe_entities(entities)

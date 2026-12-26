"""Normalization and light language-style detection for Arabic questions."""

from __future__ import annotations

from mediarabic_core.typos import normalize_arabic_text

IRAQI_MARKERS = (
    "شنو",
    "شكد",
    "شلون",
    "اشلون",
    "هسه",
    "هسا",
    "اكو",
    "ماكو",
    "دايخ",
    "كلبي",
    "بطني",
    "صدري",
    "اسوي",
    "چم",
)

MSA_MARKERS = (
    "ما معنى",
    "ماذا يعني",
    "كيف",
    "هل",
    "أريد",
    "اريد",
    "لدي",
)


def normalize_question(text: str) -> str:
    return normalize_arabic_text(text)


def detect_language_style(original_text: str, normalized_text: str) -> str:
    has_iraqi = any(marker in normalized_text for marker in IRAQI_MARKERS)
    has_msa = any(normalize_arabic_text(marker) in normalized_text for marker in MSA_MARKERS)
    has_latin = any("a" <= char.lower() <= "z" for char in original_text)
    if has_iraqi and (has_latin or has_msa):
        return "mixed"
    if has_latin and not has_iraqi:
        return "mixed"
    if has_iraqi:
        return "iraqi"
    if has_msa:
        return "msa"
    return "unknown"

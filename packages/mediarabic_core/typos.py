"""Arabic medical typo and alias utilities."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_TYPO_DIR = REPO_ROOT / "data" / "typos"
DIACRITICS_RE = re.compile(r"[\u0610-\u061A\u064B-\u065F\u0670\u06D6-\u06ED]")
TATWEEL = "\u0640"

ARABIC_NORMALIZATION_TABLE = str.maketrans(
    {
        "أ": "ا",
        "إ": "ا",
        "آ": "ا",
        "ٱ": "ا",
        "ى": "ي",
        "ئ": "ي",
        "ؤ": "و",
        "ة": "ه",
    }
)

ARABIC_KEYBOARD_NEIGHBORS: dict[str, str] = {
    "ا": "س",
    "ب": "ل",
    "ت": "ن",
    "ث": "ق",
    "ج": "ح",
    "ح": "ج",
    "خ": "ح",
    "د": "ج",
    "ذ": "د",
    "ر": "ز",
    "ز": "ر",
    "س": "ش",
    "ش": "س",
    "ص": "ض",
    "ض": "ص",
    "ط": "ظ",
    "ظ": "ط",
    "ع": "غ",
    "غ": "ع",
    "ف": "ق",
    "ق": "ف",
    "ك": "ل",
    "ل": "ك",
    "م": "ن",
    "ن": "م",
    "ه": "ة",
    "و": "ؤ",
    "ي": "ى",
}


@dataclass(frozen=True)
class TypoAliasEntry:
    canonical: str
    aliases: tuple[str, ...]
    category: str
    english_name: str
    arabic_name: str
    notes: str
    risk_level: str
    examples: tuple[str, ...]


@dataclass(frozen=True)
class CandidateMatch:
    canonical: str
    matched_alias: str
    category: str
    score: float
    risk_level: str


def normalize_arabic_text(text: str) -> str:
    """Normalize Arabic text and Arabic-English lab strings for matching."""

    normalized = DIACRITICS_RE.sub("", text)
    normalized = normalized.replace(TATWEEL, "")
    normalized = normalized.translate(ARABIC_NORMALIZATION_TABLE)
    normalized = normalized.lower()
    normalized = re.sub(r"[\u200f\u200e]", "", normalized)
    normalized = re.sub(r"[^\w\s\u0600-\u06FF]", " ", normalized)
    normalized = re.sub(r"(.)\1{2,}", r"\1\1", normalized)
    normalized = re.sub(r"\s+", " ", normalized).strip()
    return normalized


def _dedupe(items: list[str]) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for item in items:
        clean = item.strip()
        if clean and clean not in seen:
            seen.add(clean)
            result.append(clean)
    return result


def generate_orthographic_variants(term: str) -> list[str]:
    variants = [term]
    replacements = (
        ("أ", "ا"),
        ("إ", "ا"),
        ("آ", "ا"),
        ("ة", "ه"),
        ("ه", "ة"),
        ("ى", "ي"),
        ("ي", "ى"),
        ("ؤ", "و"),
        ("ئ", "ي"),
    )
    for old, new in replacements:
        if old in term:
            variants.append(term.replace(old, new))
    normalized = normalize_arabic_text(term)
    if normalized != term:
        variants.append(normalized)
    return _dedupe(variants)


def generate_keyboard_like_typos(term: str, max_variants: int = 5) -> list[str]:
    variants: list[str] = []
    for index, char in enumerate(term):
        replacement = ARABIC_KEYBOARD_NEIGHBORS.get(char)
        if not replacement:
            continue
        variants.append(term[:index] + replacement + term[index + 1 :])
        if len(variants) >= max_variants:
            break
    return _dedupe(variants)


def generate_spacing_variants(term: str) -> list[str]:
    variants = [term]
    if " " in term:
        variants.append(term.replace(" ", ""))
        variants.append(re.sub(r"\s+", " ", term))
    if re.search(r"[A-Za-z]", term):
        variants.append(" ".join(term))
    return _dedupe(variants)


def generate_repeated_letter_variants(term: str) -> list[str]:
    variants: list[str] = []
    for index, char in enumerate(term):
        if char.isspace():
            continue
        variants.append(term[:index] + char + term[index:])
        if len(variants) >= 5:
            break
    return _dedupe(variants)


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def load_alias_entries(typo_dir: Path = DEFAULT_TYPO_DIR) -> list[TypoAliasEntry]:
    entries: list[TypoAliasEntry] = []
    for path in sorted(typo_dir.glob("*_aliases.jsonl")) + sorted(typo_dir.glob("*_variants.jsonl")):
        if path.name == "generated_typo_pairs.jsonl":
            continue
        for row in _read_jsonl(path):
            entries.append(
                TypoAliasEntry(
                    canonical=str(row["canonical"]),
                    aliases=tuple(str(alias) for alias in row.get("aliases", [])),
                    category=str(row.get("category", "")),
                    english_name=str(row.get("english_name", "")),
                    arabic_name=str(row.get("arabic_name", "")),
                    notes=str(row.get("notes", "")),
                    risk_level=str(row.get("risk_level", "low")),
                    examples=tuple(str(example) for example in row.get("examples", [])),
                )
            )
    return entries


def load_typo_aliases(typo_dir: Path = DEFAULT_TYPO_DIR) -> dict[str, dict[str, Any]]:
    """Load aliases keyed by canonical term."""

    aliases: dict[str, dict[str, Any]] = {}
    for entry in load_alias_entries(typo_dir):
        current = aliases.setdefault(
            entry.canonical,
            {
                "canonical": entry.canonical,
                "aliases": set(),
                "category": entry.category,
                "english_name": entry.english_name,
                "arabic_name": entry.arabic_name,
                "notes": entry.notes,
                "risk_level": entry.risk_level,
                "examples": set(),
            },
        )
        current["aliases"].update(entry.aliases)
        current["aliases"].add(entry.canonical)
        current["examples"].update(entry.examples)
    for item in aliases.values():
        item["aliases"] = sorted(item["aliases"])
        item["examples"] = sorted(item["examples"])
    return aliases


def _score(query_norm: str, alias_norm: str) -> float:
    if not query_norm or not alias_norm:
        return 0.0
    if query_norm == alias_norm:
        return 1.0
    if alias_norm in query_norm or query_norm in alias_norm:
        return 0.92
    if query_norm.replace(" ", "") == alias_norm.replace(" ", ""):
        return 0.9
    return SequenceMatcher(None, query_norm, alias_norm).ratio()


def resolve_likely_medical_term(
    query: str,
    aliases: dict[str, dict[str, Any]],
    min_score: float = 0.78,
    limit: int = 5,
) -> list[CandidateMatch]:
    """Resolve a messy query to likely canonical medical/lab terms."""

    query_norm = normalize_arabic_text(query)
    candidates: list[CandidateMatch] = []
    for canonical, entry in aliases.items():
        for alias in entry["aliases"]:
            alias_norm = normalize_arabic_text(str(alias))
            score = _score(query_norm, alias_norm)
            if score >= min_score:
                candidates.append(
                    CandidateMatch(
                        canonical=canonical,
                        matched_alias=str(alias),
                        category=str(entry.get("category", "")),
                        score=score,
                        risk_level=str(entry.get("risk_level", "low")),
                    )
                )
    candidates.sort(key=lambda candidate: candidate.score, reverse=True)
    deduped: list[CandidateMatch] = []
    seen: set[str] = set()
    for candidate in candidates:
        if candidate.canonical in seen:
            continue
        seen.add(candidate.canonical)
        deduped.append(candidate)
        if len(deduped) >= limit:
            break
    return deduped


def generated_variants_for_term(term: str) -> list[str]:
    variants = [term]
    variants.extend(generate_orthographic_variants(term))
    variants.extend(generate_spacing_variants(term))
    variants.extend(generate_repeated_letter_variants(term))
    variants.extend(generate_keyboard_like_typos(term))
    return _dedupe(variants)


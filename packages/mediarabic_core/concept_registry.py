"""Runtime concept registry.

Phase 8.11 built ``ConceptSchema``/``scripts/build_concept_family_sft_v1.py``
to generate training data uniformly across 227 approved RAG concepts, but
routing/quality at RUNTIME still only recognized the original 9 hardcoded
``apps/api/mediarabic_api/routing.CANONICAL_TERMS`` -- so the quality gate's
``missing_expected_term`` check (which needs an `expected_terms` tuple to
check against) was silently a no-op for the other 218 concepts, letting a
generic non-answer pass the gate simply because routing never recognized
what concept was actually being asked about. This module is the shared,
cached source of truth so routing/quality/training-data generation all
derive concepts the same way -- adding concept #228 never requires updating
a second hardcoded table.

Cached at module scope: the RAG seed files are static within a process
lifetime, and re-parsing ~560 chunks on every chat request would be wasteful.
"""

from __future__ import annotations

import json
import re
from dataclasses import replace
from pathlib import Path

from .concept_schema import ConceptSchema, assign_confusable_terms, concept_schema_from_chunk
from .rag.schemas import validate_chunk

REPO_ROOT = Path(__file__).resolve().parents[2]
RAG_DIR = REPO_ROOT / "data" / "rag"
DEFAULT_RAG_FILES: tuple[Path, ...] = (
    RAG_DIR / "lab_tests.jsonl",
    RAG_DIR / "medical_terms.jsonl",
    RAG_DIR / "abbreviations.jsonl",
    RAG_DIR / "safe_health_education.jsonl",
)

_REGISTRY_CACHE: dict[str, ConceptSchema] | None = None


def load_concepts(rag_files: tuple[Path, ...] = DEFAULT_RAG_FILES) -> list[ConceptSchema]:
    """Load one ``ConceptSchema`` per UNIQUE canonical term (approved,
    education-only chunks only).

    The seed RAG data has real duplicate rows (identical title+text under a
    different chunk id -- e.g. "HbA1c" appears 5 times across
    ``lab_tests.jsonl``/``abbreviations.jsonl``, discovered in Phase 8.11).
    Without deduping, a name could independently land on both sides of any
    held-out/trainable split and be over-represented in generated data.
    Other fields (text/license/etc.) come from the first occurrence (sorted
    by collection, then chunk id) deterministically, same as before.

    Phase 8.15 Part B fix: earlier phases DISCARDED every alias from every
    chunk but the first one -- for a title appearing in both
    ``abbreviations.jsonl`` (a short, curated alias list) and
    ``lab_tests.jsonl`` (a much richer typo/alias list, e.g. HbA1c's
    ``hbac1``/``hba1c``/``hb a1c``/``hba1``), ``abbreviations`` sorts first
    alphabetically, so the registry was silently serving the SPARSER alias
    list for every concept seeded into both files -- found via this phase's
    own audit when a
    resolver relying on the registry failed to recognize ``hbac1`` for
    HbA1c even though it is a long-standing, already-approved alias.
    Aliases from every chunk sharing a title are now merged (deduped,
    first-seen order preserved) instead of discarded -- this can only ADD
    already-approved alias strings, never invent new ones or change any
    concept's canonical term/count.
    """

    chunks = []
    for path in rag_files:
        if not path.exists():
            continue
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                chunk = validate_chunk(row)
                if chunk.review_status == "approved" and chunk.allowed_use == "education_only":
                    chunks.append(chunk)

    by_title: dict[str, list] = {}
    for chunk in sorted(chunks, key=lambda c: (c.collection, c.id)):
        by_title.setdefault(chunk.title, []).append(chunk)

    merged_chunks = []
    for title in sorted(by_title):
        group = by_title[title]
        primary = group[0]
        merged_aliases = list(primary.aliases)
        seen_aliases = {(a.strip().lower() if a.isascii() else a.strip()) for a in merged_aliases if a.strip()}
        for other in group[1:]:
            for alias in other.aliases:
                key = alias.strip().lower() if alias.isascii() else alias.strip()
                if key and key not in seen_aliases:
                    seen_aliases.add(key)
                    merged_aliases.append(alias)
        if merged_aliases != list(primary.aliases):
            primary = replace(primary, aliases=merged_aliases)
        merged_chunks.append(primary)

    concepts = [concept_schema_from_chunk(chunk) for chunk in merged_chunks]
    return assign_confusable_terms(concepts)


def get_registry(
    rag_files: tuple[Path, ...] = DEFAULT_RAG_FILES, *, force_reload: bool = False
) -> dict[str, ConceptSchema]:
    """Cached ``canonical_term -> ConceptSchema`` map for the whole process."""

    global _REGISTRY_CACHE
    if _REGISTRY_CACHE is None or force_reload:
        _REGISTRY_CACHE = {concept.canonical_term: concept for concept in load_concepts(rag_files)}
    return _REGISTRY_CACHE


def _alias_matches(hay: str, alias: str) -> bool:
    """Substring match, except short Latin aliases (<=4 chars, e.g. "hb", "tsh")
    which require a token boundary so "hb" doesn't false-match inside "hbac1".
    Mirrors ``routing._alias_matches``/``entity_linker._alias_matches`` (kept
    as a small local copy rather than a cross-layer import, since this module
    lives in ``mediarabic_core`` and must not depend on ``apps/api``)."""

    alias_norm = alias.strip().lower()
    if not alias_norm:
        return False
    compact = alias_norm.replace(" ", "")
    if compact.isascii() and len(compact) <= 4:
        pattern = r"(?<![a-z0-9])" + re.escape(alias_norm) + r"(?![a-z0-9])"
        return re.search(pattern, hay) is not None
    return alias_norm in hay


def _concept_aliases(concept: ConceptSchema) -> tuple[str, ...]:
    return (concept.canonical_term, *concept.arabic_aliases, *concept.english_aliases)


def resolve_concept_in_text(
    hay: str, rag_files: tuple[Path, ...] = DEFAULT_RAG_FILES
) -> ConceptSchema | None:
    """Return the registry concept whose LONGEST matching alias/name is
    longest overall among all matches in ``hay`` (already lowercased), or
    None if nothing matches.

    "Longest match wins" is a simple, cheap heuristic to reduce (not
    eliminate) short-alias collisions across 227 concepts' worth of aliases
    -- e.g. a bare "hb" alias should not out-rank a longer, more specific
    match elsewhere in the same text. Not a semantic disambiguation.
    """

    registry = get_registry(rag_files)
    best: tuple[int, ConceptSchema] | None = None
    for concept in registry.values():
        for alias in _concept_aliases(concept):
            if _alias_matches(hay, alias):
                length = len(alias)
                if best is None or length > best[0]:
                    best = (length, concept)
                break
    return best[1] if best else None


def expected_terms_for(concept: ConceptSchema) -> tuple[str, ...]:
    """Terms an answer about ``concept`` should mention at least one of.

    Includes the canonical term plus every known alias (Arabic and English) --
    deliberately broad so a correct answer phrased with a different-but-valid
    alias is never penalized; the quality gate only needs to detect a
    completely generic non-answer, not enforce one exact phrasing.
    """

    terms = [concept.canonical_term, *concept.arabic_aliases, *concept.english_aliases]
    return tuple(dict.fromkeys(term for term in terms if term))

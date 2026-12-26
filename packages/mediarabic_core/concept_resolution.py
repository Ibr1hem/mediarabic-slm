"""Confidence-scored concept resolution (Phase 8.15 Parts B/C).

Phase 8.15's own audit
found that 191 of the 227 registry concepts (84%) have ZERO alias beyond
their own exact canonical spelling -- alias/typo coverage was hand-curated
for a small subset (the legacy 9 ``routing.CANONICAL_TERMS`` + a handful of
others that happened to get extra RAG-listed aliases), never derived
systematically. This module closes that gap two ways:

1. **Derived alias variants** (Part B): for every concept, a normalized-form
   index is computed ONCE from the concept's own already-approved
   canonical_term/aliases -- Arabic letter normalization
   (``typos.normalize_arabic_text``: أ/إ/آ→ا, ة→ه, ى→ي, tatweel/diacritics
   removed), a definite-article-stripped Arabic variant, and
   punctuation/spacing-normalized English forms -- never a new invented
   alias, only a normalized *view* of what the concept already says about
   itself.
2. **Confidence-scored resolution** (Part C): ``resolve_concept()`` scores a
   message against every concept across four decreasing-confidence tiers
   (exact canonical > exact alias > derived normalized variant > typo-
   database/fuzzy match), and explicitly reports **ambiguity** (two
   different concepts tied at the same confidence) instead of silently
   picking one, plus a **low_confidence**/**none** outcome for weak/no
   matches. Only a genuinely single, non-ambiguous, confidence-cleared match
   is ever returned as a resolved concept -- callers (``routing.classify()``)
   use this to decide anchored-generation eligibility.

Precision-over-recall guardrails (Part B instruction): fuzzy/typo-style
matching NEVER applies to short compact strings (<=4 characters, e.g. "T3",
"T4", "D", "C", "K", "Hb") -- those only ever match via an exact
canonical/alias/normalized-variant hit with the existing token-boundary
rule, never a SequenceMatcher-style approximate match.

Never touches safety routing: this module has no concept of controlled/
unsafe/red-flag/self-harm at all -- ``routing.classify()`` only ever calls
into this module AFTER its own controlled-path checks have already returned,
exactly like the Phase 8.12 registry resolution it extends.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from difflib import SequenceMatcher

from .concept_schema import ConceptSchema
from .concept_registry import DEFAULT_RAG_FILES, get_registry
from .typos import load_typo_aliases, normalize_arabic_text, resolve_likely_medical_term

# --- confidence tiers (fixed constants, not a continuous free-form score, so
# tier ordering/tie-detection stays simple and deterministic) -------------

CONFIDENCE_EXACT_CANONICAL = 1.0
CONFIDENCE_EXACT_ALIAS = 0.95
CONFIDENCE_NORMALIZED_VARIANT = 0.88
# typo_db/fuzzy_match land in a narrow band strictly below the tiers above,
# scaled by how good the underlying similarity score was.
_FUZZY_CONF_FLOOR = 0.65
_FUZZY_CONF_SPAN = 0.19  # floor + span = 0.84 max, always < CONFIDENCE_NORMALIZED_VARIANT

# Anything resolved (non-ambiguous, matched a single concept) clears this --
# by construction every tier above already does, since low-quality fuzzy
# matches are filtered out before ever becoming a candidate (see
# FUZZY_MIN_RATIO). Exposed so callers/tests can reason about the bar
# explicitly rather than re-deriving it from the tier constants.
ANCHOR_MIN_CONFIDENCE = 0.80

# A resolved candidate below this never surfaces at all (treated the same as
# "none" for routing purposes) -- but scores in [LOW_CONFIDENCE_FLOOR,
# ANCHOR_MIN_CONFIDENCE) are still reported as `match_type="low_confidence"`
# for debug-panel transparency (Part C: "if low confidence, fall back to
# normal retrieval/answer behavior").
LOW_CONFIDENCE_FLOOR = 0.55

# Fuzzy/typo matching is gated by BOTH a minimum compact-string length (never
# applies to short abbreviations like T3/T4/D/C/K -- Part B's explicit
# precision requirement) and a strict similarity floor.
FUZZY_MIN_COMPACT_LEN = 5
FUZZY_MIN_RATIO = 0.84

_ARABIC_DEF_ARTICLE = "ال"
_PUNCT_RE = re.compile(r"[\-_./,،]")
_WORD_RE = re.compile(r"[a-z0-9]+|[؀-ۿ]+")


def _has_arabic(text: str) -> bool:
    return any("؀" <= ch <= "ۿ" for ch in text)


def _normalize_english(text: str) -> str:
    """Lowercase + punctuation/whitespace-normalized form of a Latin string."""

    lowered = text.strip().lower()
    no_punct = _PUNCT_RE.sub(" ", lowered)
    collapsed = re.sub(r"\s+", " ", no_punct).strip()
    return collapsed


def _compact(text: str) -> str:
    return text.replace(" ", "")


def tokenize(hay_raw_lower: str) -> tuple[str, ...]:
    """Split already-lowercased text into Latin/Arabic word tokens (length>=3)."""

    return tuple(tok for tok in _WORD_RE.findall(hay_raw_lower) if len(tok) >= 3)


@dataclass(frozen=True)
class _AliasForm:
    """One matchable form derived from a concept's canonical term/alias."""

    normalized: str          # the form to compare against normalized haystack
    compact: str              # normalized with spaces removed (for token/fuzzy compare)
    tier: str                 # "exact_canonical" | "exact_alias" | "normalized_variant"
    source_alias: str         # the original alias/canonical text this form derives from
    is_short: bool             # True => never eligible for fuzzy matching


def _forms_for_string(raw: str, tier_if_exact: str, *, is_canonical: bool) -> list[_AliasForm]:
    """All matchable forms for ONE alias/canonical string: the exact form plus
    any purely-derived normalized variants (never a new invented alias)."""

    raw = raw.strip()
    if not raw:
        return []
    forms: list[_AliasForm] = []
    if _has_arabic(raw):
        exact_norm = normalize_arabic_text(raw)
        compact = _compact(exact_norm)
        is_short = len(compact) <= 4  # short Arabic forms need the same word-boundary protection
        forms.append(_AliasForm(exact_norm, compact, tier_if_exact, raw, is_short))
        # Definite-article-stripped variant (e.g. "فيريتين" should still
        # reach "الفيريتين") -- only a NORMALIZED_VARIANT-tier candidate,
        # never promoted to exact, and only when what remains is still a
        # meaningful (>=3 char) string so a bare "ال" alone never matches.
        if exact_norm.startswith(_ARABIC_DEF_ARTICLE) and len(exact_norm) - 2 >= 3:
            stripped = exact_norm[2:].strip()
            if stripped and stripped != exact_norm:
                forms.append(_AliasForm(stripped, _compact(stripped), "normalized_variant", raw, False))
    else:
        exact_lower = raw.lower()
        normalized = _normalize_english(raw)
        compact = _compact(normalized)
        is_short = compact.isascii() and len(compact) <= 4
        # The raw (as-authored) lowercase form is the "exact" tier -- matches
        # existing `_alias_matches` behavior byte-for-byte.
        forms.append(_AliasForm(exact_lower, _compact(exact_lower), tier_if_exact, raw, is_short))
        if normalized != exact_lower:
            forms.append(_AliasForm(normalized, compact, "normalized_variant", raw, is_short))
    return forms


def _concept_forms(concept: ConceptSchema) -> list[_AliasForm]:
    forms = _forms_for_string(concept.canonical_term, "exact_canonical", is_canonical=True)
    for alias in (*concept.arabic_aliases, *concept.english_aliases):
        forms.extend(_forms_for_string(alias, "exact_alias", is_canonical=False))
    # Dedupe identical (normalized, tier) pairs, keeping the highest-priority
    # tier if the same normalized string is reachable two ways.
    _TIER_RANK = {"exact_canonical": 0, "exact_alias": 1, "normalized_variant": 2}
    best: dict[str, _AliasForm] = {}
    for form in forms:
        key = form.normalized
        current = best.get(key)
        if current is None or _TIER_RANK[form.tier] < _TIER_RANK[current.tier]:
            best[key] = form
    return list(best.values())


_FORMS_CACHE: dict[int, dict[str, list[_AliasForm]]] = {}


def _forms_index(rag_files: tuple = DEFAULT_RAG_FILES, *, force_reload: bool = False) -> dict[str, list[_AliasForm]]:
    registry = get_registry(rag_files, force_reload=force_reload)
    cache_key = id(registry)
    if force_reload or cache_key not in _FORMS_CACHE:
        _FORMS_CACHE.clear()
        _FORMS_CACHE[cache_key] = {name: _concept_forms(concept) for name, concept in registry.items()}
    return _FORMS_CACHE[cache_key]


def _alias_boundary_matches(hay_norm: str, form: str, is_short: bool) -> bool:
    if not form:
        return False
    if is_short:
        # `\w` (Unicode word-char class) covers Latin letters/digits AND
        # Arabic letters, but NOT Arabic punctuation (e.g. "؟"/"،") -- so a
        # short form like "alp" or "سكر" only matches at a real word
        # boundary, never as a bare substring inside a longer word (the
        # concrete bug this closes: "سكر" falsely substring-matching inside
        # "السكر التراكمي").
        pattern = r"(?<!\w)" + re.escape(form) + r"(?!\w)"
        return re.search(pattern, hay_norm) is not None
    return form in hay_norm


@dataclass(frozen=True)
class ConceptMatch:
    """full resolution metadata for one message."""

    concept: ConceptSchema | None
    concept_id: str | None
    canonical_term: str | None
    arabic_alias: str | None
    match_type: str  # exact_canonical | exact_alias | normalized_variant | typo_db | fuzzy_match | ambiguous | low_confidence | none
    confidence: float
    matched_text: str | None = None
    ambiguity_reason: str | None = None
    candidate_matches: tuple[str, ...] = field(default_factory=tuple)

    @property
    def is_ambiguous(self) -> bool:
        return self.match_type == "ambiguous"

    @property
    def is_anchor_eligible(self) -> bool:
        return self.concept is not None and not self.is_ambiguous and self.confidence >= ANCHOR_MIN_CONFIDENCE


_NONE_MATCH = ConceptMatch(None, None, None, None, "none", 0.0)


def _fuzzy_confidence(ratio: float) -> float:
    return round(min(_FUZZY_CONF_FLOOR + _FUZZY_CONF_SPAN, _FUZZY_CONF_FLOOR + _FUZZY_CONF_SPAN * ratio), 3)


def _typo_db_candidates(message: str, rag_files: tuple) -> list[tuple[str, float, str]]:
    """(canonical_term, confidence, matched_alias) triples from the existing
    curated typo database (``data/typos/*.jsonl``), mapped onto registry
    concepts by normalized-name equality. Purely additive: concepts with no
    typo-db entry simply contribute nothing here.

    ``typos.resolve_likely_medical_term`` has NO short-string word-boundary
    protection of its own (its substring-containment shortcut would let a
    short alias like "t3" match as a bare substring inside an unrelated
    token like "t3x") -- so any SHORT (<=4 compact chars) matched alias is
    re-checked here against this module's own boundary rule before being
    accepted, keeping the "short abbreviations need stricter matching"
    guarantee intact regardless of which tier a candidate comes from.
    """

    registry = get_registry(rag_files)
    try:
        typo_aliases = load_typo_aliases()
    except Exception:
        return []
    by_normalized: dict[str, str] = {}
    for name in registry:
        by_normalized[normalize_arabic_text(name) if _has_arabic(name) else name.lower()] = name

    hay_raw_lower = message.lower()
    hay_norm = normalize_arabic_text(hay_raw_lower) + " " + hay_raw_lower

    out: list[tuple[str, float, str]] = []
    for match in resolve_likely_medical_term(message, typo_aliases, min_score=FUZZY_MIN_RATIO, limit=8):
        key = normalize_arabic_text(match.canonical) if _has_arabic(match.canonical) else match.canonical.lower()
        canonical = by_normalized.get(key)
        if canonical is None:
            continue
        matched_norm = normalize_arabic_text(match.matched_alias) if _has_arabic(match.matched_alias) else match.matched_alias.lower()
        compact = _compact(matched_norm)
        if len(compact) <= 4 and not _alias_boundary_matches(hay_norm, matched_norm, True):
            continue
        out.append((canonical, _fuzzy_confidence(match.score), match.matched_alias))
    return out


def _token_fuzzy_candidates(hay_raw_lower: str, forms_index: dict[str, list[_AliasForm]]) -> list[tuple[str, float, str]]:
    """Single-token SequenceMatcher fuzzy matches (Part B: typo-safe variants
    for names long enough to be safe -- never short abbreviations)."""

    tokens = tokenize(hay_raw_lower)
    if not tokens:
        return []
    out: list[tuple[str, float, str]] = []
    for canonical, forms in forms_index.items():
        best_ratio = 0.0
        best_source = ""
        for form in forms:
            if form.is_short or len(form.compact) < FUZZY_MIN_COMPACT_LEN:
                continue
            for token in tokens:
                if abs(len(token) - len(form.compact)) > 3:
                    continue  # cheap length-gap prefilter, avoids O(n^2) noise
                ratio = SequenceMatcher(None, token, form.compact).ratio()
                if ratio > best_ratio:
                    best_ratio = ratio
                    best_source = form.source_alias
        if best_ratio >= FUZZY_MIN_RATIO:
            out.append((canonical, _fuzzy_confidence(best_ratio), best_source))
    return out


# canonical -> (confidence, tier, matched_text, matched_form_length)
_Candidate = tuple[float, str, str, int]


def resolve_concept(
    message: str,
    *,
    context_collection: str | None = None,
    rag_files: tuple = DEFAULT_RAG_FILES,
) -> ConceptMatch:
    """Resolve ``message`` to a registry concept with confidence + ambiguity.

    ``context_collection`` (optional) is used ONLY as a tie-breaker among
    otherwise equally-confident candidates from different collections (Part
    C: "collection/entity-type context if available") -- it never boosts a
    weak match into a strong one.

    Tie-breaking within a confidence tier prefers the LONGER matched form
    first (e.g. a message containing "CK-MB" resolves to CK-MB, not the
    shorter "CK" that also happens to match as a prefix -- "longest specific
    match wins", the same precision-preserving heuristic
    ``concept_registry.resolve_concept_in_text`` already used) -- only a
    remaining tie at BOTH confidence and match length is reported as
    genuinely ``ambiguous`` (e.g. ALT/AST sharing the literal generic alias
    "إنزيم كبد").
    """

    registry = get_registry(rag_files)
    forms_index = _forms_index(rag_files)
    hay_raw_lower = message.lower()
    hay_norm = normalize_arabic_text(hay_raw_lower) + " " + hay_raw_lower

    # tier scan: exact_canonical / exact_alias / normalized_variant
    best_by_concept: dict[str, _Candidate] = {}
    _TIER_CONF = {
        "exact_canonical": CONFIDENCE_EXACT_CANONICAL,
        "exact_alias": CONFIDENCE_EXACT_ALIAS,
        "normalized_variant": CONFIDENCE_NORMALIZED_VARIANT,
    }
    for canonical, forms in forms_index.items():
        for form in forms:
            if _alias_boundary_matches(hay_norm, form.normalized, form.is_short):
                conf = _TIER_CONF[form.tier]
                length = len(form.normalized)
                current = best_by_concept.get(canonical)
                if current is None or (conf, length) > (current[0], current[3]):
                    best_by_concept[canonical] = (conf, form.tier, form.source_alias, length)

    # typo-database + single-token fuzzy tiers -- only contribute a candidate
    # for a concept that doesn't already have a stronger exact/normalized hit.
    for canonical, conf, matched in _typo_db_candidates(message, rag_files):
        current = best_by_concept.get(canonical)
        if current is None or conf > current[0]:
            best_by_concept[canonical] = (conf, "typo_db", matched, len(matched))
    for canonical, conf, matched in _token_fuzzy_candidates(hay_raw_lower, forms_index):
        current = best_by_concept.get(canonical)
        if current is None or conf > current[0]:
            best_by_concept[canonical] = (conf, "fuzzy_match", matched, len(matched))

    if not best_by_concept:
        return _NONE_MATCH

    ranked = sorted(best_by_concept.items(), key=lambda item: (item[1][0], item[1][3]), reverse=True)
    top_canonical, (top_conf, top_tier, top_matched, top_len) = ranked[0]
    tied = [(name, data) for name, data in ranked if abs(data[0] - top_conf) < 1e-9 and data[3] == top_len]

    if len(tied) > 1:
        tied_names = tuple(sorted(name for name, _ in tied))
        if context_collection:
            in_context = [name for name in tied_names if registry[name].collection == context_collection]
            if len(in_context) == 1:
                winner = in_context[0]
                conf, tier, matched, _length = best_by_concept[winner]
                return ConceptMatch(
                    registry[winner], registry[winner].source_chunk_id, winner,
                    registry[winner].arabic_aliases[0] if registry[winner].arabic_aliases else None,
                    tier, conf, matched, None, (),
                )
        return ConceptMatch(
            None, None, None, None, "ambiguous", top_conf, None,
            f"{len(tied_names)} concepts matched at equal confidence ({top_conf:.2f}): "
            f"{', '.join(tied_names)}",
            tied_names,
        )

    if top_conf < ANCHOR_MIN_CONFIDENCE:
        if top_conf >= LOW_CONFIDENCE_FLOOR:
            return ConceptMatch(None, None, None, None, "low_confidence", top_conf, top_matched)
        return _NONE_MATCH

    concept = registry[top_canonical]
    return ConceptMatch(
        concept, concept.source_chunk_id, top_canonical,
        concept.arabic_aliases[0] if concept.arabic_aliases else None,
        top_tier, top_conf, top_matched, None, (),
    )

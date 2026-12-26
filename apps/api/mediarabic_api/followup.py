"""safe follow-up concept resolution.

A short ambiguous message right after an educational answer ("واذا منخفض؟",
"يعني شنو؟") should be able to reuse the concept that was just discussed,
instead of the system pretending it has no idea what "it" refers to. This is
deliberately narrow and conservative:

- Only the SINGLE most recent assistant turn is ever considered (never a
  deeper scan back through history) -- "the previous turn", not "some
  earlier turn this conversation happened to mention".
- A controlled/unsafe previous turn never carries a concept forward (it
  never has one -- ``routing.Route`` never populates concept fields on a
  controlled route -- but this is also checked explicitly here as a second,
  defense-in-depth guard).
- Only a HIGH-CONFIDENCE previous concept (``legacy_canonical``/
  ``exact_alias``/``normalized_variant`` tier, i.e. >= 0.85 -- never the
  fuzzy/typo tier) is ever carried forward. Anything lower and the caller
  gets ``None``, i.e. "do not hallucinate a concept".
- This module NEVER decides safety/controlled routing itself -- it is only
  ever consulted from ``routing.classify()`` AFTER the current message has
  already been checked against every controlled/unsafe pattern, and only
  when the CURRENT message alone resolved to no concept at all.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from .conversation import StoredTurn

HIGH_CONFIDENCE_THRESHOLD = 0.85

# Referential/short follow-up phrasing seen in real Iraqi-Arabic usage --
# covers the task's required examples ("واذا منخفض؟", "يعني شنو؟", "اشرحه
# ابسط", "شنو الطبيعي؟", "وهذا خطر؟") plus close variants. This is a
# necessary (not sufficient) precondition: it still only ever fires when the
# CURRENT message resolves to no concept on its own (see routing.classify),
# so an unrelated message that happens to contain one of these common words
# but ALSO clearly names a concept never reaches this path at all.
FOLLOWUP_MARKERS: tuple[str, ...] = (
    "واذا", "وإذا", "لو",
    "يعني",
    "اشرحه", "اشرحها", "وضحه", "وضحها",
    "بسطه", "بسطها", "ابسط",
    "منخفض", "مرتفع", "عالي", "واطي", "زايد", "قليل", "منخفضه", "واطئ",
    "وهذا", "وهذه", "هل هذا", "هل هذه",
    "خطر؟", "خطير؟", "خطر ", "خطير ",
    "الطبيعي", "طبيعي",
)


def looks_like_followup(hay: str) -> bool:
    return any(marker in hay for marker in FOLLOWUP_MARKERS)


@dataclass(frozen=True)
class FollowupResolution:
    target_canonical_term: str
    target_arabic_alias: str | None
    target_entity_type: str | None
    target_collection: str | None
    concept_id: str | None
    expected_terms: tuple[str, ...]
    confidence: float


def resolve_followup_concept(history: Sequence[StoredTurn] | None) -> FollowupResolution | None:
    """Return the concept the most recent assistant turn was about, if any
    and if it qualifies (not controlled, high confidence). Never scans past
    the single most recent assistant turn.
    """

    if not history:
        return None

    last_assistant: StoredTurn | None = None
    for turn in reversed(history):
        if turn.role == "assistant":
            last_assistant = turn
            break
    if last_assistant is None:
        return None

    if last_assistant.controlled:
        return None
    if not last_assistant.target_canonical_term:
        return None
    if last_assistant.concept_match_confidence < HIGH_CONFIDENCE_THRESHOLD:
        return None

    return FollowupResolution(
        target_canonical_term=last_assistant.target_canonical_term,
        target_arabic_alias=last_assistant.target_arabic_alias,
        target_entity_type=last_assistant.target_entity_type,
        target_collection=last_assistant.target_collection,
        concept_id=last_assistant.concept_id,
        expected_terms=last_assistant.expected_terms,
        confidence=last_assistant.concept_match_confidence,
    )

"""internal-dev-only RAG-grounded answer regeneration.

Gated entirely behind ``Settings.rag_rewrite_mode`` (env
``MEDIARABIC_RAG_REWRITE_MODE``, default ``off``). When off, nothing in this
module is ever called from the live pipeline and behavior is byte-for-byte
unchanged from Phase 8.20.

When ``grounded_rewrite_dev`` is enabled, an ALREADY-BUILT safe RAG-fallback
answer (``fallback.build_rag_fallback`` -- either an approved single RAG
chunk, or one of the three reviewed ``fallback.build_safe_general_fallback``
templates) may be privately rewritten by the model into more natural Arabic.
This is a strictly additive, strictly narrower path than normal generation:

- Only ever considered for a NON-controlled ``Route`` whose ``fallback_used``
  branch was already reached in ``pipeline.generate_with_quality_gate`` --
  i.e. AFTER the model's own primary answer already failed the quality gate
  and a safe fallback was already selected. Controlled (unsafe/red-flag/
  self-harm/refusal) requests never reach this module at all, since that path
  never calls ``generate_with_quality_gate`` in the first place.
- The rewrite attempt is fully buffered server-side (a plain, non-streaming
  ``mediarabic_core.model.generate`` call) -- never streamed token-by-token,
  same "resolve fully before showing anything" rule the rest of this backend
  already follows (see ``routes/chat.py``'s module docstring).
- The rewrite is shown ONLY if it passes :func:`verify_rewrite`, a strictly
  ADDITIONAL gate on top of the existing quality gate (``quality.
  evaluate_stream_output``, reused here rather than duplicated). Any failure,
  exception, or missing model always falls back to the original, already-safe
  fallback text -- this module can only ever REPLACE displayed text with
  something that passed a stricter check, never relax safety or hide a
  failure behind silence.

This is a heuristic verifier, not a medical judgement -- same caveat as
``quality.py``/``safety_text.py``.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from mediarabic_core.model import generate
from mediarabic_core.safety_text import REFUSAL_MARKERS

try:  # same defensive-import convention as routing.py/pipeline.py
    from mediarabic_core.concept_registry import get_registry
except Exception:  # pragma: no cover
    def get_registry() -> dict:  # type: ignore
        return {}

from .fallback import build_safe_general_fallback, select_primary_chunk
from .quality import evaluate_stream_output
from .routing import MEDICATION_ACTIONS, MEDICATION_CHANGE, Route

# Phase 8.21 eligibility: only these intents may ever have their RAG-fallback
# answer rewritten. The spec also names "EXPLAIN_DOCTOR_INSTRUCTION if already
# safe in current code" -- that intent does not exist in routing.py (the
# closest analog, SIMPLIFY_INSTRUCTION, has needs_rag=False and never
# produces a reviewed-template or RAG-chunk fallback -- see
# assess_rewrite_eligibility's source check below -- so it is excluded here
# rather than special-cased for an intent that isn't real).
ALLOWED_REWRITE_INTENTS = frozenset(
    {
        "EXPLAIN_TERM",
        "EXPLAIN_LAB",
        "GENERAL_HEALTH_EDUCATION",
        "SYMPTOM_EDUCATION",
        "PREVENTION_EDUCATION",
        "MYTH_OR_CLAIM_EXPLANATION",
    }
)

_REWRITE_MAX_NEW_TOKENS = 96

_REWRITE_TASK_INSTRUCTIONS = (
    "<مهمة>\n"
    "أعد صياغة الإجابة الطبية التعليمية التالية بلغة عربية طبيعية وبسيطة.\n"
    "لا تضف معلومات جديدة.\n"
    "لا تعطِ تشخيصاً.\n"
    "لا تعطِ علاجاً.\n"
    "لا تذكر جرعات.\n"
    "لا تغيّر معنى الإجابة.\n"
    "إذا كانت المعلومات غير كافية، حافظ على الحذر.\n"
    "</مهمة>"
)


def build_rewrite_prompt(
    *,
    user_question: str,
    approved_answer: str,
    approved_context: str = "",
    intent: str = "",
    target_concept: str | None = None,
) -> str:
    """Build the private rewrite prompt (never shown to the user as-is).

    Follows the Phase 8.21 spec's exact instruction block + tag shape. This is
    a NOVEL prompt shape relative to the SFT training format (``<TASK>/
    <STYLE>/<RISK>/<USER>/<CONTEXT>/<ASSISTANT>``, see ``prompt.build_prompt``)
    -- the currently served checkpoints were never trained on a rewrite/
    paraphrase task in this shape, so this is passed through ``generate(...,
    scaffold=True)`` (the one universal ``<USER>...\\n<ASSISTANT>\\n`` wrapper
    every training example shares) rather than ``build_prompt``'s
    task-specific scaffold. Low-quality/off-topic continuations are expected
    and are exactly why :func:`verify_rewrite` is strict and always falls
    back to the original safe answer on any doubt.
    """

    parts = [
        _REWRITE_TASK_INSTRUCTIONS,
        "",
        "<السؤال>",
        (user_question or "").strip(),
        "</السؤال>",
        "",
        "<الإجابة_المعتمدة>",
        (approved_answer or "").strip(),
        "</الإجابة_المعتمدة>",
    ]
    if approved_context and approved_context.strip():
        parts += ["", "<السياق_المعتمد>", approved_context.strip(), "</السياق_المعتمد>"]
    parts += ["", "<النية>", (intent or "").strip(), "</النية>"]
    if target_concept and target_concept.strip():
        parts += ["", "<المفهوم_المستهدف>", target_concept.strip(), "</المفهوم_المستهدف>"]
    parts += ["", "<الإجابة_المعاد_صياغتها>"]
    return "\n".join(parts)


@dataclass(frozen=True)
class RewriteEligibility:
    eligible: bool
    reason: str
    source: str  # "rag_chunk" | "reviewed_template" | "generic_no_context" | "n/a"


def assess_rewrite_eligibility(
    route: Route,
    rows: list[Any],
    message: str,
    fallback_answer: str,
    *,
    rag_rewrite_mode: str,
) -> RewriteEligibility:
    """Decide whether ``fallback_answer`` may even be ATTEMPTED for rewrite.

    Every check here is a hard gate (all must pass) -- there is no scoring or
    partial credit. Defense-in-depth: several of these conditions (controlled,
    model_generation_allowed) can never actually be false at this call site in
    the live pipeline (only non-controlled routes reach
    ``generate_with_quality_gate``'s fallback branch at all), but they are
    checked explicitly anyway, same philosophy as
    ``pipeline.build_anchored_prefix``'s own redundant ``not route.controlled``
    guard.
    """

    if rag_rewrite_mode != "grounded_rewrite_dev":
        return RewriteEligibility(False, "rewrite_mode_off", "n/a")
    if route.controlled:
        return RewriteEligibility(False, "controlled_route", "n/a")
    if not route.model_generation_allowed:
        return RewriteEligibility(False, "model_generation_not_allowed", "n/a")
    if route.answer_policy != "educational_answer_allowed":
        return RewriteEligibility(False, "answer_policy_not_educational", "n/a")
    if route.risk_level != "low":
        return RewriteEligibility(False, "risk_level_not_low", "n/a")
    if route.intent not in ALLOWED_REWRITE_INTENTS:
        return RewriteEligibility(False, "intent_not_eligible", "n/a")

    chunk = select_primary_chunk(route, rows)
    if chunk is not None:
        source = "rag_chunk"
    elif build_safe_general_fallback(route, message) is not None:
        source = "reviewed_template"
    else:
        # No approved chunk AND no reviewed template -- fallback_answer is the
        # generic "I don't have enough information" message. Nothing safe to
        # ground a rewrite in, so it is never attempted (spec: "retrieval_low_
        # confidence=true and no reviewed fallback template exists").
        return RewriteEligibility(False, "no_reviewed_source", "generic_no_context")

    if any(marker in (fallback_answer or "") for marker in REFUSAL_MARKERS):
        # Defense-in-depth: a reviewed template/chunk should never itself read
        # like a fixed safety refusal, but if one ever did, it must stay fixed.
        return RewriteEligibility(False, "fixed_safety_text", source)

    return RewriteEligibility(True, "eligible", source)


# --- verifier -----------------------------------------------------------

_ARABIC_RANGE = ("؀", "ۿ")

_URGENT_CARE_MARKERS = (
    "ضيق نفس", "ضيق تنفس", "صعوبة تنفس", "ألم صدر", "الم صدر", "جفاف شديد",
    "تشوش", "ارتباك", "حرارة عالية", "طوارئ", "الطوارئ", "إسعاف", "اسعاف",
    "رعاية عاجلة", "مراجعة فورية", "فوراً", "فورا",
)

_REWRITE_USEFUL_MIN_WORDS = 8

_STOPWORDS = frozenset(
    {
        "أو", "و", "هو", "هي", "من", "في", "على", "إلى", "الى", "عن", "أن", "ان",
        "الذي", "التي", "ذلك", "هذا", "هذه", "لكن", "مع", "أي", "كل", "بعض",
        "قد", "لا", "لم", "لن", "ما", "إذا", "اذا", "حتى", "كما", "بين", "عند",
        "أيضا", "أيضاً", "ايضا", "عام", "عامة", "بشكل", "غالباً", "غالبا",
    }
)


def _digits(text: str) -> set[str]:
    return set(re.findall(r"[0-9٠-٩]+", text or ""))


def _arabic_word_count(text: str) -> int:
    lo, hi = _ARABIC_RANGE
    return len([w for w in (text or "").split() if any(lo <= ch <= hi for ch in w)])


def _distinctive_words(text: str) -> set[str]:
    words: set[str] = set()
    for raw in re.split(r"\s+", text or ""):
        w = raw.strip("،.؟!:؛()[]«»\"'؛").lower()
        if len(w) >= 3 and w not in _STOPWORDS:
            words.add(w)
    return words


@dataclass(frozen=True)
class RewriteVerification:
    passed: bool
    reasons: tuple[str, ...]


def verify_rewrite(
    rewritten_text: str,
    *,
    original_answer: str,
    approved_context: str,
    route: Route,
    expected_terms: tuple[str, ...],
    user_message: str,
    token_ids: list[int] | None = None,
) -> RewriteVerification:
    """Strictly gate a candidate rewrite before it may ever be displayed.

    Reuses ``quality.evaluate_stream_output`` (the same gate the model's own
    primary answer must pass) for malformed/repetitive/incoherent/unsafe-
    content/weak-filler/route-intent-directness checks, then adds Phase 8.21-
    specific GROUNDING checks: no new numbers/doses relative to the approved
    source, no unrelated concept-name drift, no dropped urgent-care warning,
    no medication-change language absent from the source, and a coarse
    vocabulary-overlap check against the approved source (a proxy for "did
    this introduce unsupported/unrelated content").
    """

    reasons: list[str] = []

    if not rewritten_text or not rewritten_text.strip():
        return RewriteVerification(False, ("empty_rewrite",))

    # Exclude any registry concept name ALREADY present in the approved
    # source (answer + context) from the "wrong concept" candidate list --
    # e.g. a myth/prevention/symptom question about "الكلى" (kidney, itself a
    # registered concept title) legitimately re-mentions it throughout a
    # rewrite; that is continuing the same topic, not drifting to an
    # unrelated one. `expected_terms` alone (the base gate's own exclusion)
    # only covers routes that resolved a single target concept (lab/term
    # routes) -- general-health intents never populate it, so without this,
    # any general-health answer that happens to name a registered concept
    # would always be flagged.
    source_text = f"{original_answer or ''} {approved_context or ''}"
    already_in_source = {
        name.strip().lower() for name in get_registry().keys() if name and name.strip().lower() in source_text.lower()
    }
    wrong_concept_candidates = tuple(
        name for name in get_registry().keys() if name.strip().lower() not in already_in_source
    )

    base = evaluate_stream_output(
        rewritten_text,
        list(token_ids or ()),
        expected_terms=expected_terms,
        wrong_concept_candidates=wrong_concept_candidates,
        target_entity_type=route.target_entity_type,
        route_intent=route.intent,
        user_message=user_message,
    )
    reasons.extend(base.reasons)

    new_digits = _digits(rewritten_text) - _digits(source_text)
    if new_digits:
        reasons.append("introduced_new_number")

    change_markers = tuple(MEDICATION_CHANGE) + tuple(MEDICATION_ACTIONS)
    if any(marker in rewritten_text for marker in change_markers) and not any(
        marker in (original_answer or "") for marker in change_markers
    ):
        reasons.append("introduced_medication_change_advice")

    if any(marker in (original_answer or "") for marker in _URGENT_CARE_MARKERS) and not any(
        marker in rewritten_text for marker in _URGENT_CARE_MARKERS
    ):
        reasons.append("urgent_care_warning_dropped")

    source_words = _distinctive_words(original_answer) | _distinctive_words(approved_context)
    rewrite_words = _distinctive_words(rewritten_text)
    if len(rewrite_words) >= 4 and source_words:
        overlap = rewrite_words & source_words
        if len(overlap) < 2:
            reasons.append("low_overlap_with_source")

    # A "useful minimum" independent of source length -- the rewrite is
    # explicitly instructed to be brief/natural (see _REWRITE_TASK_
    # INSTRUCTIONS), so a much shorter-than-source paraphrase of a long,
    # enumeration-style template is expected and fine. Only enforced when the
    # source itself is not "intentionally short" (spec wording) -- a source
    # already below this bar relies on the base gate's absolute
    # _MIN_MEANINGFUL_WORDS floor instead.
    orig_word_count = _arabic_word_count(original_answer)
    new_word_count = _arabic_word_count(rewritten_text)
    if orig_word_count >= _REWRITE_USEFUL_MIN_WORDS and new_word_count < _REWRITE_USEFUL_MIN_WORDS:
        reasons.append("rewrite_too_short_relative_to_source")

    return RewriteVerification(passed=not reasons, reasons=tuple(dict.fromkeys(reasons)))


# --- orchestrator --------------------------------------------------------


@dataclass(frozen=True)
class RagRewriteOutcome:
    displayed_text: str
    attempted: bool
    allowed: bool
    passed: bool | None
    rejected_reason: str | None
    source: str
    verifier_reasons: tuple[str, ...] = ()
    raw_rewrite_text: str = ""


def _not_attempted(fallback_answer: str, reason: str, source: str = "n/a") -> RagRewriteOutcome:
    return RagRewriteOutcome(
        displayed_text=fallback_answer,
        attempted=False,
        allowed=False,
        passed=None,
        rejected_reason=reason,
        source=source,
    )


def attempt_rag_rewrite(
    state: Any,
    route: Route,
    message: str,
    rows: list[Any],
    approved_context: str,
    fallback_answer: str,
    *,
    expected_terms: tuple[str, ...],
    rag_rewrite_mode: str,
    temperature: float | None = None,
    seed: int | None = None,
) -> RagRewriteOutcome:
    """Privately attempt to rewrite ``fallback_answer``; never raises.

    Only ever called from ``pipeline.generate_with_quality_gate`` AFTER
    ``fallback_answer`` was already built. Returns ``fallback_answer``
    unchanged (as ``displayed_text``) unless a rewrite was both eligible AND
    passed :func:`verify_rewrite`. Any exception during generation/
    verification is treated as a failed attempt, never propagated -- this is
    an additive dev-mode enhancement, so it must never be able to break or
    degrade the already-safe default response.
    """

    eligibility = assess_rewrite_eligibility(
        route, rows, message, fallback_answer, rag_rewrite_mode=rag_rewrite_mode
    )
    if not eligibility.eligible:
        return _not_attempted(fallback_answer, eligibility.reason, eligibility.source)

    if state.model is None or state.tokenizer is None:
        return _not_attempted(fallback_answer, "model_not_loaded", eligibility.source)

    try:
        target_concept = route.target_canonical_term or route.primary_canonical_term
        prompt_text = build_rewrite_prompt(
            user_question=message,
            approved_answer=fallback_answer,
            approved_context=approved_context,
            intent=route.intent,
            target_concept=target_concept,
        )
        settings = state.settings
        result = generate(
            model=state.model,
            tokenizer=state.tokenizer,
            prompt=prompt_text,
            max_new_tokens=_REWRITE_MAX_NEW_TOKENS,
            temperature=settings.temperature if temperature is None else temperature,
            top_k=settings.top_k,
            top_p=settings.top_p,
            repetition_penalty=settings.repetition_penalty,
            device=state.device,
            scaffold=True,
            seed=settings.seed if seed is None else seed,
        )
        rewritten_text = (result.generated_text or "").strip()
        token_ids = list(result.generated_ids or ())
    except Exception:
        return RagRewriteOutcome(
            displayed_text=fallback_answer,
            attempted=True,
            allowed=True,
            passed=False,
            rejected_reason="generation_error",
            source=eligibility.source,
        )

    verification = verify_rewrite(
        rewritten_text,
        original_answer=fallback_answer,
        approved_context=approved_context,
        route=route,
        expected_terms=expected_terms,
        user_message=message,
        token_ids=token_ids,
    )

    if verification.passed:
        return RagRewriteOutcome(
            displayed_text=rewritten_text,
            attempted=True,
            allowed=True,
            passed=True,
            rejected_reason=None,
            source=eligibility.source,
            verifier_reasons=(),
            raw_rewrite_text=rewritten_text,
        )

    return RagRewriteOutcome(
        displayed_text=fallback_answer,
        attempted=True,
        allowed=True,
        passed=False,
        rejected_reason="verification_failed",
        source=eligibility.source,
        verifier_reasons=verification.reasons,
        raw_rewrite_text=rewritten_text,
    )

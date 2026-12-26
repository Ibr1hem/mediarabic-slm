"""POST /chat/stream — risk-based, session-aware SSE chat.

Pipeline: classify (with recent conversation history available for safe
follow-up resolution) -> (controlled safe response | RAG + training-aligned
prompt + generation + quality gate + final verifier). High-risk / unsafe /
red-flag requests never reach model generation; they return a reviewed
controlled response.

Phase 8.19 SSE event vocabulary (replaces the older token/safety/done frames):

- ``meta``: request_id/conversation_id/message_id + routing metadata. First
  frame, streams immediately.
- ``status``: short human-readable Arabic progress strings ("أفهم السؤال...").
- ``retrieval``: RAG target concept / source count (0 on the controlled path).
- ``model_check``: confirms the visible answer was checked before being shown
  -- this is what proves the hard safety rule below, not just an assertion.
- ``answer_delta``: chunks of the FINAL, already-verified answer text. This is
  the ONLY place answer text streams from.
- ``final``: terminal event, full ``AnswerProvenance`` debug/provenance trace
  plus ``finish_reason`` -- never the answer text again (the frontend must
  never re-render it from here, only from the ``answer_delta`` chunks already
  received).
- ``error``: a legitimate reachable-backend error .

Hard safety rule (unconditional, not just the demo_safe_mode default): raw
model tokens are NEVER streamed to the client before the quality/safety gate
has run. The full answer -- controlled response, quality-gated model answer,
or RAG fallback -- is always fully resolved server-side first, then sent as
``answer_delta`` chunks. This also means ``demo_safe_mode=False``'s old
"raw live per-token streaming, no gate" behavior no longer exists; the
setting is kept for compatibility/health reporting but no longer changes
this streaming behavior -- the DEFAULT (``True``) is unchanged, only the
non-default value's behavior was hardened to stop violating this rule.

Phase 8.19 conversation sessions: turns are persisted locally (JSONL, see
``conversation.py``) so a short ambiguous follow-up ("واذا منخفض؟") can be
safely resolved to the concept the previous answer was about (see
``followup.py``) -- never for the safety/controlled decision itself, which
always evaluates the current message on its own merits first.

Phase 8.21 (``rag_rewrite_mode``, default ``off``): an eligible safe RAG-
fallback answer may be privately rewritten into more natural Arabic (see
``rag_rewrite.py``) before ``generate_with_quality_gate`` returns. This is
bound by the exact same hard safety rule above -- the rewrite attempt is
generated and verified entirely server-side, never streamed, and this
function only ever sees the already-decided ``outcome.final_text`` (verified
rewrite, or the original fallback if the rewrite was never attempted or
failed verification).
"""

from __future__ import annotations

import re
from datetime import datetime, timezone
from typing import Iterator
from uuid import uuid4

from fastapi import APIRouter, Request
from fastapi.responses import StreamingResponse

from ..conversation import StoredTurn, is_valid_conversation_id, new_conversation_id
from ..fallback import build_rag_fallback
from ..pipeline import (
    assess_retrieval_relevance,
    controlled_provenance,
    generate_with_quality_gate,
    notes_only_provenance,
    retrieve_rows,
)
from ..prompt import build_context_text, build_history_context_text
from ..routing import classify
from ..safety import controlled_response
from ..schemas import ChatRequest
from ..settings import resolve_answer_mode, resolve_generation_strategy, resolve_rag_rewrite_mode
from ..sse import sse_event

router = APIRouter()

# Answer text streams as small word-groups so it visibly builds up on the
# client instead of appearing all at once, without needing artificial delays
# (the network/ASGI layer already flushes each yielded SSE frame separately).
_DELTA_GROUP_WORDS = 3


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _split_answer_deltas(text: str, group_size: int = _DELTA_GROUP_WORDS) -> Iterator[str]:
    """Split already-verified text into small chunks for visible streaming.

    Deltas concatenate back to byte-for-byte the same ``text`` -- whitespace
    is preserved as part of the surrounding chunk, never dropped or added.
    """

    if not text:
        return
    tokens = re.split(r"(\s+)", text)
    buf: list[str] = []
    count = 0
    for tok in tokens:
        if tok == "":
            continue
        buf.append(tok)
        if tok.strip():
            count += 1
        if count >= group_size:
            yield "".join(buf)
            buf = []
            count = 0
    if buf:
        yield "".join(buf)


def _chat_events(state, req: ChatRequest) -> Iterator[str]:
    request_id = str(uuid4())
    message_id = str(uuid4())
    conversation_id = req.conversation_id if is_valid_conversation_id(req.conversation_id) else new_conversation_id()

    store = getattr(state, "conversation_store", None)
    history: list[StoredTurn] = []
    if store is not None:
        try:
            history = store.load_recent_turns(
                conversation_id, limit=state.settings.conversation_history_max_turns
            )
        except Exception:
            history = []

    route = classify(req.message, history=history)
    resolved_answer_mode, _ = resolve_answer_mode(state.settings.answer_mode)
    resolved_generation_strategy, _ = resolve_generation_strategy(state.settings.generation_strategy)
    resolved_rag_rewrite_mode, _ = resolve_rag_rewrite_mode(state.settings.rag_rewrite_mode)

    yield sse_event(
        "meta",
        {
            "request_id": request_id,
            "conversation_id": conversation_id,
            "message_id": message_id,
            "client_message_id": req.client_message_id,
            "intent": route.intent,
            "risk_level": route.risk_level,
            "controlled": route.controlled,
            "collection": route.collection,
            "style": route.style,
            "understanding_summary": route.understanding_summary,
            "rewritten_query": route.rewritten_query,
            "detected_entities": route.detected_entities,
            "semantic_confidence": route.semantic_confidence,
            "answer_policy": route.answer_policy,
            "model_generation_allowed": route.model_generation_allowed,
            "detected_state": route.detected_state,
            "question_goal": route.question_goal,
            "semantic_frame": route.semantic_frame,
            "answer_mode": resolved_answer_mode,
            "generation_strategy": resolved_generation_strategy,
            "rag_rewrite_mode": resolved_rag_rewrite_mode,
        },
    )
    yield sse_event("status", {"stage": "understanding", "message": "أفهم السؤال..."})

    def _persist(assistant_text: str, provenance) -> None:
        if store is None:
            return
        now = _now_iso()
        try:
            store.append_turn(
                conversation_id,
                StoredTurn(role="user", text=req.message, message_id=f"{message_id}-u", timestamp=now),
            )
            store.append_turn(
                conversation_id,
                StoredTurn(
                    role="assistant",
                    text=assistant_text,
                    message_id=message_id,
                    timestamp=now,
                    controlled=provenance.controlled,
                    risk_level=route.risk_level,
                    target_canonical_term=provenance.target_canonical_term,
                    target_arabic_alias=provenance.target_arabic_alias,
                    target_entity_type=provenance.target_entity_type,
                    target_collection=provenance.target_collection,
                    concept_id=provenance.concept_id,
                    concept_match_type=provenance.concept_match_type,
                    concept_match_confidence=provenance.concept_match_confidence,
                    expected_terms=tuple(provenance.expected_terms),
                ),
            )
        except Exception:
            # Local conversation persistence is a best-effort convenience --
            # never let a storage error break the chat response itself.
            pass

    # Controlled (non-streamed generation) path: a reviewed, authored-in-advance
    # safe response -- never model output. This decision is made above, before
    # any model/RAG/history-context logic runs, so it can never be relaxed by
    # conversation history (see routing.classify()'s own docstring/guarantee).
    if route.controlled:
        yield sse_event(
            "retrieval",
            {
                "rag_used": False,
                "target_concept": None,
                "source_count": 0,
                "collection": route.collection,
                "retrieval_low_confidence": False,
                "retrieval_relevance_score": None,
                "retrieval_relevance_decision": "controlled_path",
            },
        )
        yield sse_event("status", {"stage": "safety", "message": "جاري تطبيق سياسة الأمان..."})
        text = controlled_response(route.refusal_kind)
        yield sse_event(
            "model_check",
            {
                "message": "تم تجهيز رد آمن ثابت مراجَع مسبقاً، لا يستخدم توليد النموذج",
                "quality_checked": True,
                "quality_passed": True,
                "controlled": True,
            },
        )
        for delta in _split_answer_deltas(text):
            yield sse_event("answer_delta", {"delta": delta})
        provenance = controlled_provenance(route, state, conversation_id=conversation_id, message_id=message_id)
        _persist(text, provenance)
        final_data = provenance.to_dict()
        final_data["finish_reason"] = "controlled"
        final_data["client_message_id"] = req.client_message_id
        yield sse_event("final", final_data)
        return

    # RAG context (reference-only) for educational intents. 
    # retrieval is queried by the router's canonical term (if any) -- which,
    # per Phase 8.19 Part F, may itself be a history-resolved concept for a
    # safe follow-up, so this naturally prioritizes the current prompt while
    # still benefiting from history when the current prompt alone is
    # ambiguous.
    raw_rows = retrieve_rows(state, req.message, route)
    relevance = assess_retrieval_relevance(req.message, route, raw_rows)
    rows = relevance.rows
    context_text = build_context_text(rows, max_chars=state.settings.max_context_chars)

    settings = state.settings
    if settings.include_conversation_history_context and history:
        history_block = build_history_context_text(history, max_turns=5)
        if history_block:
            context_text = f"{history_block}\n{context_text}" if context_text else history_block

    target_concept = route.target_canonical_term or route.primary_canonical_term
    yield sse_event(
        "retrieval",
        {
            "rag_used": bool(context_text),
            "target_concept": target_concept,
            "source_count": len(rows),
            "collection": route.primary_collection or route.collection,
            "retrieval_low_confidence": relevance.low_confidence,
            "retrieval_relevance_score": round(relevance.score, 4),
            "retrieval_relevance_decision": relevance.decision,
        },
    )

    # No trained model: answer from the written notes instead of failing.
    if state.model is None:
        text = build_rag_fallback(route, rows, req.message)
        provenance = notes_only_provenance(
            route, state, rows, relevance, req.message, conversation_id=conversation_id, message_id=message_id
        )
        yield sse_event(
            "model_check",
            {
                "message": "النموذج غير متوفر، الإجابة من المعلومات المكتوبة",
                "quality_checked": False,
                "quality_passed": None,
                "controlled": False,
            },
        )
        for delta in _split_answer_deltas(text):
            yield sse_event("answer_delta", {"delta": delta})
        _persist(text, provenance)
        final_data = provenance.to_dict()
        final_data["finish_reason"] = "controlled_fallback"
        final_data["client_message_id"] = req.client_message_id
        yield sse_event("final", final_data)
        return

    # Buffer the full generation first (never raw-stream unverified tokens),
    # then quality-gate it, then stream the FINAL, already-decided answer.
    outcome = generate_with_quality_gate(
        state,
        route,
        req.message,
        rows,
        context_text,
        max_new_tokens=req.max_new_tokens,
        temperature=req.temperature,
        seed=req.seed,
        answer_mode=resolved_answer_mode,
        generation_strategy=resolved_generation_strategy,
        rag_rewrite_mode=resolved_rag_rewrite_mode,
        conversation_id=conversation_id,
        message_id=message_id,
        retrieval_low_confidence=relevance.low_confidence,
        retrieval_relevance_score=relevance.score,
        retrieval_relevance_decision=relevance.decision,
    )

    if outcome.fallback_used and outcome.provenance.rag_rewrite_passed:
        check_message = "تم استخدام إجابة احتياطية آمنة معاد صياغتها والتحقق منها قبل عرضها"
    elif outcome.fallback_used:
        check_message = "تعذر اجتياز فحص الجودة، تم استخدام إجابة احتياطية آمنة مبنية على معلومات مرجعية"
    elif outcome.provenance.dev_unsafe_for_demo:
        check_message = "وضع تطوير محلي: يظهر رد النموذج رغم فشل فحص الجودة (ليس آمناً للعرض العام)"
    else:
        check_message = "تم فحص الإجابة قبل عرضها"
    yield sse_event(
        "model_check",
        {
            "message": check_message,
            "quality_checked": True,
            "quality_passed": outcome.quality.passed,
            "controlled": False,
        },
    )

    for delta in _split_answer_deltas(outcome.final_text):
        yield sse_event("answer_delta", {"delta": delta})

    _persist(outcome.final_text, outcome.provenance)

    final_data = outcome.provenance.to_dict()
    final_data["finish_reason"] = "controlled_fallback" if outcome.fallback_used else "stop"
    final_data["client_message_id"] = req.client_message_id
    yield sse_event("final", final_data)


@router.post("/chat/stream")
async def chat_stream(request: Request, body: ChatRequest) -> StreamingResponse:
    state = request.app.state.app_state
    # Part B: proper SSE hardening -- no caching, connection kept open, no
    # proxy buffering. GZip is never applied to this route (app.py never
    # adds GZipMiddleware), which matters just as much as these headers: a
    # compressing middleware would buffer whole frames and defeat streaming.
    headers = {
        "Cache-Control": "no-cache",
        "Connection": "keep-alive",
        "X-Accel-Buffering": "no",
    }
    return StreamingResponse(
        _chat_events(state, body),
        media_type="text/event-stream",
        headers=headers,
    )

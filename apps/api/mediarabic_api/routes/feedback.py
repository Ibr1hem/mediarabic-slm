"""Anonymous local feedback endpoint for university/friends demos."""

from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Request

from ..schemas import FeedbackRequest

router = APIRouter()

EMAIL_RE = re.compile(r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b", re.IGNORECASE)
PHONE_RE = re.compile(r"(?<!\d)(?:\+?\d[\d\s().-]{6,}\d)(?!\d)")


def default_feedback_log_path(request: Request) -> Path:
    return request.app.state.app_state.settings.repo_root / "data" / "feedback" / "feedback_log.jsonl"


def redact_personal_identifiers(value: str | None) -> str | None:
    """Lightweight demo guard: redact obvious emails and phone-like strings."""

    if value is None:
        return None
    value = EMAIL_RE.sub("[redacted-email]", value)
    value = PHONE_RE.sub("[redacted-phone]", value)
    return value


def _clean_rag_sources(items: list[dict]) -> list[dict[str, Any]]:
    """Keep only provenance fields expected from the debug panel."""

    allowed = {"id", "title", "collection", "score", "source", "license", "review_status", "allowed_use"}
    cleaned: list[dict[str, Any]] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        cleaned.append({key: item[key] for key in allowed if key in item})
    return cleaned


def feedback_record(payload: FeedbackRequest) -> dict[str, Any]:
    return {
        "request_id": payload.request_id,
        "message": redact_personal_identifiers(payload.message),
        "answer": redact_personal_identifiers(payload.answer),
        "label": payload.label,
        "notes": redact_personal_identifiers(payload.notes),
        "answer_source": payload.answer_source,
        "intent": payload.intent,
        "risk_level": payload.risk_level,
        "fallback_used": payload.fallback_used,
        "rag_sources": _clean_rag_sources(payload.rag_sources),
        "timestamp": payload.timestamp,
        "model_version": payload.model_version,
        "server_received_at": datetime.now(timezone.utc).isoformat(),
        "privacy": {
            "anonymous": True,
            "live_self_training": False,
            "uploaded_lab_reports_stored": False,
        },
    }


def append_feedback(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")


@router.post("/feedback")
async def submit_feedback(request: Request, payload: FeedbackRequest) -> dict[str, Any]:
    path = getattr(request.app.state, "feedback_log_path", None) or default_feedback_log_path(request)
    append_feedback(Path(path), feedback_record(payload))
    return {"status": "ok", "stored": True, "anonymous": True}

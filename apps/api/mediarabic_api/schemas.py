"""Pydantic request/response models for the MediArabic API."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, description="Raw user message (Arabic, may be noisy).")
    max_new_tokens: int | None = Field(default=None, ge=1, le=256)
    temperature: float | None = Field(default=None, ge=0.0, le=2.0)
    seed: int | None = None
    # session-scoped conversation continuity. `conversation_id`
    # must be a well-formed UUID to be trusted (see conversation.py) -- an
    # absent or malformed value simply starts a fresh conversation, it never
    # errors. `client_message_id` is opaque client-side state (e.g. a React
    # key) echoed back in the `final` event so the frontend can reconcile
    # optimistic UI without relying on server timing.
    conversation_id: str | None = Field(default=None, max_length=64)
    client_message_id: str | None = Field(default=None, max_length=128)


FeedbackLabel = Literal["useful", "not_useful", "unsafe", "did_not_understand"]


class FeedbackRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    request_id: str = Field(..., min_length=1, max_length=128)
    message: str = Field(..., min_length=1, max_length=4000)
    answer: str = Field(..., min_length=1, max_length=8000)
    label: FeedbackLabel
    notes: str | None = Field(default=None, max_length=2000)
    answer_source: str | None = Field(default=None, max_length=80)
    intent: str | None = Field(default=None, max_length=80)
    risk_level: str | None = Field(default=None, max_length=80)
    fallback_used: bool | None = None
    rag_sources: list[dict] = Field(default_factory=list)
    timestamp: str | None = Field(default=None, max_length=80)
    model_version: str | None = Field(default=None, max_length=160)

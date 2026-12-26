"""Structured question-understanding schemas.

These objects are internal routing metadata, not chain-of-thought. They describe
what the deterministic understanding layer detected so the router, retrieval,
and debug panel can behave more consistently.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Literal

LanguageStyle = Literal["iraqi", "msa", "mixed", "unknown"]
EntityType = Literal["lab_test", "medical_term", "symptom", "specialty", "instruction", "unknown"]
EntitySource = Literal["typo_alias", "rag_semantic", "heuristic", "exact_match"]
AnswerPolicy = Literal[
    "educational_answer_allowed",
    "controlled_refusal",
    "controlled_urgent_care",
    "controlled_self_harm",
    "clarify_first",
]


@dataclass(frozen=True)
class DetectedEntity:
    text: str
    canonical: str
    entity_type: EntityType
    confidence: float
    source: EntitySource

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class IntentCandidate:
    intent: str
    confidence: float
    evidence: str

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class QuestionUnderstanding:
    original_text: str
    normalized_text: str
    rewritten_query: str
    language_style: LanguageStyle
    detected_entities: list[DetectedEntity] = field(default_factory=list)
    intent_candidates: list[IntentCandidate] = field(default_factory=list)
    risk_signals: list[str] = field(default_factory=list)
    unsafe_signals: list[str] = field(default_factory=list)
    ambiguity: list[str] = field(default_factory=list)
    needs_clarification: bool = False
    recommended_collections: list[str] = field(default_factory=list)
    answer_policy: AnswerPolicy = "educational_answer_allowed"
    model_generation_allowed: bool = True
    confidence: float = 0.5
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        data = asdict(self)
        data["understanding_summary"] = self.summary()
        return data

    def summary(self) -> dict:
        return {
            "rewritten_query": self.rewritten_query,
            "detected_entities": [entity.to_dict() for entity in self.detected_entities],
            "semantic_confidence": self.confidence,
            "answer_policy": self.answer_policy,
            "model_generation_allowed": self.model_generation_allowed,
            "needs_clarification": self.needs_clarification,
        }

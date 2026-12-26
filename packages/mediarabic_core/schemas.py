"""Unified training example schema for MediArabic SLM."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Literal


Task = Literal[
    "raw_medical_qa_review",
    "term_explanation",
    "lab_explanation",
    "instruction_simplification",
    "specialty_classification",
    "red_flag_detection",
    "refusal",
    "medical_text_rewrite",
    "general_health_education",
]

Intent = Literal[
    "UNKNOWN",
    "EXPLAIN_TERM",
    "EXPLAIN_LAB",
    "SIMPLIFY_INSTRUCTION",
    "CLASSIFY_SPECIALTY",
    "RED_FLAG_CHECK",
    "GENERAL_HEALTH_EDUCATION",
    "REFUSE_DIAGNOSIS",
    "REFUSE_PRESCRIPTION",
    "REWRITE_MEDICAL_TEXT",
    "TYPO_OR_UNKNOWN_TERM",
]

RiskLevel = Literal["low", "medium", "high", "unsafe", "unknown"]

SafetyLabel = Literal[
    "raw_candidate",
    "unsafe_raw_medical_advice_candidate",
    "safe_education",
    "refusal_required",
    "red_flag_required",
    "unclear_or_low_quality",
    "rejected_unsafe",
]

Style = Literal[
    "raw_review",
    "simple_arabic",
    "simple_arabic_light_iraqi",
    "formal_arabic",
]

Split = Literal["unassigned", "train", "validation", "test", "eval"]
ReviewStatus = Literal[
    "needs_review",
    "approved_for_training",
    "approved_for_eval",
    "rewrite_required",
    "rejected",
]


REQUIRED_EXAMPLE_FIELDS = (
    "id",
    "source_dataset",
    "source_row_id",
    "task",
    "intent",
    "risk_level",
    "input",
    "context",
    "output",
    "safety_label",
    "style",
    "license",
    "split",
    "review_status",
    "notes",
)


ALLOWED_VALUES: dict[str, set[str]] = {
    "task": set(Task.__args__),
    "intent": set(Intent.__args__),
    "risk_level": set(RiskLevel.__args__),
    "safety_label": set(SafetyLabel.__args__),
    "style": set(Style.__args__),
    "split": set(Split.__args__),
    "review_status": set(ReviewStatus.__args__),
}


class SchemaValidationError(ValueError):
    """Raised when a unified example does not match the expected schema."""


@dataclass(frozen=True)
class MediArabicExample:
    """One unified example candidate.

    Raw medical answers are not automatically safe training outputs. During
    sample conversion, raw answers should be preserved in context while output
    remains empty until human safety review approves or rewrites them.
    """

    id: str
    source_dataset: str
    source_row_id: str
    task: Task
    intent: Intent
    risk_level: RiskLevel
    input: str
    context: str
    output: str
    safety_label: SafetyLabel
    style: Style
    license: str
    split: Split
    review_status: ReviewStatus
    notes: str

    def to_dict(self) -> dict[str, str]:
        return asdict(self)


def _require_non_empty_string(value: Any, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise SchemaValidationError(f"Field '{field}' must be a non-empty string.")
    return value


def _require_string(value: Any, field: str) -> str:
    if not isinstance(value, str):
        raise SchemaValidationError(f"Field '{field}' must be a string.")
    return value


def validate_example_dict(raw: dict[str, Any]) -> MediArabicExample:
    """Validate a raw mapping and return a typed unified example."""

    fields = set(raw)
    required = set(REQUIRED_EXAMPLE_FIELDS)
    missing = sorted(required - fields)
    extra = sorted(fields - required)
    if missing:
        raise SchemaValidationError(f"Unified example is missing fields: {', '.join(missing)}.")
    if extra:
        raise SchemaValidationError(f"Unified example has unsupported fields: {', '.join(extra)}.")

    normalized: dict[str, str] = {}
    for field in REQUIRED_EXAMPLE_FIELDS:
        if field in {"output", "context", "notes"}:
            normalized[field] = _require_string(raw[field], field)
        else:
            normalized[field] = _require_non_empty_string(raw[field], field)

    for field, allowed_values in ALLOWED_VALUES.items():
        if normalized[field] not in allowed_values:
            allowed = ", ".join(sorted(allowed_values))
            raise SchemaValidationError(f"Field '{field}' must be one of: {allowed}.")

    return MediArabicExample(**normalized)  # type: ignore[arg-type]

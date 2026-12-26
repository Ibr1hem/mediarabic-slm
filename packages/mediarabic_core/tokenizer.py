"""SentencePiece tokenizer helpers for MediArabic SLM."""

from __future__ import annotations

from pathlib import Path
from dataclasses import dataclass
from typing import Any

import sentencepiece as spm


TASK_TOKEN_BY_INTENT = {
    "EXPLAIN_TERM": "<TASK:EXPLAIN_TERM>",
    "EXPLAIN_LAB": "<TASK:EXPLAIN_LAB>",
    "SIMPLIFY_INSTRUCTION": "<TASK:SIMPLIFY_INSTRUCTION>",
    "CLASSIFY_SPECIALTY": "<TASK:SPECIALTY_GUIDE>",
    "RED_FLAG_CHECK": "<TASK:RED_FLAG>",
    "REFUSE_DIAGNOSIS": "<TASK:REFUSAL>",
    "REFUSE_PRESCRIPTION": "<TASK:REFUSAL>",
    "REWRITE_MEDICAL_TEXT": "<TASK:REWRITE_MEDICAL_TEXT>",
    "TYPO_OR_UNKNOWN_TERM": "<TASK:TYPO_TOLERANT>",
}

RISK_TOKEN_BY_LEVEL = {
    "low": "<RISK:LOW>",
    "medium": "<RISK:MEDIUM>",
    "high": "<RISK:HIGH>",
    "unsafe": "<RISK:UNSAFE>",
}


def load_sentencepiece_tokenizer(model_path: str | Path) -> spm.SentencePieceProcessor:
    processor = spm.SentencePieceProcessor()
    loaded = processor.Load(str(model_path))
    if not loaded:
        raise FileNotFoundError(f"Could not load SentencePiece model: {model_path}")
    return processor


def encode_text(text: str, tokenizer: spm.SentencePieceProcessor) -> list[int]:
    return list(tokenizer.EncodeAsIds(text))


def decode_ids(ids: list[int], tokenizer: spm.SentencePieceProcessor) -> str:
    return tokenizer.DecodeIds(ids)


def format_training_example(example: dict[str, Any]) -> str:
    parts = format_training_parts(example)
    return parts.full_text


@dataclass(frozen=True)
class FormattedTrainingExample:
    full_text: str
    prompt_text: str
    assistant_text: str


def _concept_anchor_lines(example: dict[str, Any]) -> list[str]:
    """optional structured concept-anchor tokens.

    Purely additive and backward compatible -- only emitted when
    ``target_canonical_term`` is present in ``example``. Every dataset built
    before Phase 8.10 (and every runtime call site that doesn't opt in) never
    sets this key, so the emitted prompt text is byte-for-byte unchanged for
    them. These are single structured tags (not natural-language reasoning),
    so they do not expose chain-of-thought.
    """

    term = str(example.get("target_canonical_term", "")).strip()
    if not term:
        return []
    lines = [f"<TARGET_TERM:{term}>"]
    alias = str(example.get("target_arabic_alias", "")).strip()
    if alias:
        lines.append(f"<TARGET_ALIAS:{alias}>")
    entity_type = str(example.get("target_entity_type", "")).strip()
    if entity_type:
        lines.append(f"<TARGET_TYPE:{entity_type}>")
    collection = str(example.get("target_collection", "")).strip()
    if collection:
        lines.append(f"<TARGET_COLLECTION:{collection}>")
    return lines


def format_training_parts(example: dict[str, Any]) -> FormattedTrainingExample:
    intent = str(example.get("intent", "UNKNOWN"))
    risk = str(example.get("risk_level", "low"))
    task_token = TASK_TOKEN_BY_INTENT.get(intent, "<TASK>")
    risk_token = "<RISK:RED_FLAG>" if intent == "RED_FLAG_CHECK" else RISK_TOKEN_BY_LEVEL.get(risk, "<RISK:LOW>")
    style_token = "<STYLE:IRAQI_FRIENDLY>" if "iraqi" in str(example.get("style", "")).lower() else "<STYLE:FREEFORM_SIMPLE_ARABIC>"
    user_text = str(example.get("input", "")).strip()
    assistant_text = str(example.get("output", "")).strip()
    context = str(example.get("context", "")).strip()
    parts = [task_token, style_token, risk_token]
    parts.extend(_concept_anchor_lines(example))
    if context:
        parts.extend(["<CONTEXT>", context])
    parts.extend(["<USER>", user_text, "<ASSISTANT>"])
    prompt_text = "\n".join(parts) + "\n"
    assistant_with_eos = f"{assistant_text}\n<EOS>"
    return FormattedTrainingExample(
        full_text=prompt_text + assistant_with_eos,
        prompt_text=prompt_text,
        assistant_text=assistant_text,
    )


def encode_sft_training_example(
    example: dict[str, Any],
    tokenizer: spm.SentencePieceProcessor,
    eos_id: int | None = None,
) -> dict[str, Any]:
    """Return formatted text, token counts, input ids, and assistant-only labels.

    The returned labels are next-token labels aligned with the model's current
    loss function. Targets that belong to the prompt/control section are masked
    with -100; targets that belong to the assistant answer, including <EOS>, are
    left visible.
    """

    parts = format_training_parts(example)
    prompt_ids = [int(i) for i in tokenizer.EncodeAsIds(parts.prompt_text)]
    assistant_ids = [int(i) for i in tokenizer.EncodeAsIds(parts.assistant_text)]
    resolved_eos = int(tokenizer.PieceToId("<EOS>")) if eos_id is None else int(eos_id)
    assistant_ids.append(resolved_eos)

    full_ids = prompt_ids + assistant_ids
    input_ids = full_ids[:-1]
    labels = full_ids[1:]
    prompt_token_count = len(prompt_ids)
    for idx in range(len(labels)):
        target_index = idx + 1
        if target_index < prompt_token_count:
            labels[idx] = -100

    return {
        "full_text": parts.full_text,
        "prompt_text": parts.prompt_text,
        "assistant_text": parts.assistant_text,
        "prompt_token_count": prompt_token_count,
        "assistant_token_count": len(assistant_ids),
        "input_ids": input_ids,
        "labels": labels,
    }

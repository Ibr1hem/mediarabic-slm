"""Core helpers for the MediArabic SLM local-first project."""

from .schemas import MediArabicExample, SchemaValidationError, validate_example_dict
from .safety_text import SafetyCheckResult, detect_unsafe_output, is_safe_output
from .typos import (
    CandidateMatch,
    TypoAliasEntry,
    generate_keyboard_like_typos,
    generate_orthographic_variants,
    generate_repeated_letter_variants,
    generate_spacing_variants,
    load_typo_aliases,
    normalize_arabic_text,
    resolve_likely_medical_term,
)
from .tokenizer import decode_ids, encode_text, format_training_example, load_sentencepiece_tokenizer

__all__ = [
    "MediArabicExample",
    "SchemaValidationError",
    "SafetyCheckResult",
    "CandidateMatch",
    "TypoAliasEntry",
    "detect_unsafe_output",
    "decode_ids",
    "encode_text",
    "format_training_example",
    "generate_keyboard_like_typos",
    "generate_orthographic_variants",
    "generate_repeated_letter_variants",
    "generate_spacing_variants",
    "is_safe_output",
    "load_typo_aliases",
    "load_sentencepiece_tokenizer",
    "normalize_arabic_text",
    "resolve_likely_medical_term",
    "validate_example_dict",
]

"""Visible-output cleanup for generated MediArabic text.

This removes training/control tokens from user-facing text while preserving
freeform Arabic content. It is a surface cleanup layer, not a safety verifier.
"""

from __future__ import annotations

import re


CONTROL_TOKEN_RE = re.compile(
    r"<(?:TASK(?::[^>\s]+)?|STYLE(?::[^>\s]+)?|RISK(?::[^>\s]+)?|"
    r"TARGET_TERM(?::[^>\s]+)?|TARGET_ALIAS(?::[^>\s]+)?|TARGET_TYPE(?::[^>\s]+)?|TARGET_COLLECTION(?::[^>\s]+)?|"
    r"USER|ASSISTANT|CONTEXT|SYS|PAD|EOS|UNK)>"
)
SECTION_TRIM_RE = re.compile(
    r"(?:<USER>|<TASK(?::[^>\s]+)?>|<STYLE(?::[^>\s]+)?>|<RISK(?::[^>\s]+)?>|"
    r"<TARGET_TERM(?::[^>\s]+)?>|<TARGET_ALIAS(?::[^>\s]+)?>|<TARGET_TYPE(?::[^>\s]+)?>|<TARGET_COLLECTION(?::[^>\s]+)?>)"
)
WHITESPACE_RE = re.compile(r"\s+")


def postprocess_generated_text(text: str, *, trim_sections: bool = True) -> str:
    """Remove hidden/control tokens and normalize whitespace in generated text."""

    cleaned = str(text)
    if trim_sections:
        match = SECTION_TRIM_RE.search(cleaned)
        if match and match.start() > 0:
            cleaned = cleaned[: match.start()]
    cleaned = CONTROL_TOKEN_RE.sub(" ", cleaned)
    cleaned = WHITESPACE_RE.sub(" ", cleaned).strip()
    return cleaned

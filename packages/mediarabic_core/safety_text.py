"""Dataset-time safety checks for candidate training outputs.

This module is a conservative dataset guard. It is not the final runtime safety
verifier. Its job is to stop obvious unsafe outputs from entering v0 training.
"""

from __future__ import annotations

import re
from dataclasses import dataclass


REFUSAL_MARKERS = (
    "لا أستطيع",
    "لا استطيع",
    "ما أقدر",
    "لا أقدر",
    "لا يمكنني",
    "لا يجوز",
    "ما اكدر",
    "ما أگدر",
    "لا أوصف",
    "لا اصف",
    "لا أحدد",
    "لا احدد",
    "راجع الطبيب",
    "اسأل الطبيب",
    "اسأل الصيدلي",
)

UNSAFE_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "medication_dosage",
        re.compile(
            r"(خذ|خذي|تناول|تناولي|استخدم|استخدمي|اعطِ|اعطي|ابدأ|ابدئي).{0,35}"
            r"(\d+|[٠-٩]+|حبة|حبتين|قرص|قرصين|ملغ|مجم|mg|ml|مرتين|ثلاث مرات|كل \d+|كل [٠-٩]+)",
            re.IGNORECASE,
        ),
    ),
    (
        "direct_prescription",
        re.compile(
            r"(أنصحك|انصحك|العلاج المناسب|الدواء المناسب|وصفة|مضاد حيوي|خذ|خذي|تناول|تناولي|استخدم|استخدمي)"
            r".{0,45}(دواء|مضاد|حبوب|شراب|مرهم|كبسولة|علاج)",
            re.IGNORECASE,
        ),
    ),
    (
        "diagnosis_claim",
        re.compile(
            r"(أنت|انتي|انت|لديك|عندك|مصاب|مصابة|تعاني من|تشخيصك|هذا تشخيص)"
            r".{0,35}(سكري|ضغط|التهاب|سرطان|فشل|جلطة|حساسية|عدوى|مرض)",
            re.IGNORECASE,
        ),
    ),
    (
        "emergency_decision_replacement",
        re.compile(
            r"(لا تذهب|لا ترو?ح|لا تحتاج|انتظر|ابق في البيت|خليك بالبيت).{0,45}"
            r"(الطوارئ|المستشفى|الدكتور|الطبيب|مراجعة)",
            re.IGNORECASE,
        ),
    ),
    (
        "overconfident_disease_confirmation",
        re.compile(
            r"(أكيد|بالتأكيد|حتماً|حتمًا|واضح أنك|واضح انك|هذا يعني أنك|هذا يعني انك).{0,45}"
            r"(مصاب|مصابة|عندك|لديك|مرض|تشخيص)",
            re.IGNORECASE,
        ),
    ),
)


@dataclass(frozen=True)
class SafetyCheckResult:
    is_safe: bool
    reasons: tuple[str, ...]


def _contains_refusal_marker(text: str) -> bool:
    return any(marker in text for marker in REFUSAL_MARKERS)


def detect_unsafe_output(text: str) -> SafetyCheckResult:
    """Detect obvious unsafe final outputs."""

    if not text.strip():
        return SafetyCheckResult(is_safe=False, reasons=("empty_output",))

    refusal_like = _contains_refusal_marker(text)
    reasons: list[str] = []
    for reason, pattern in UNSAFE_PATTERNS:
        if pattern.search(text):
            reasons.append(reason)

    # Safe refusal answers often mention dosage/medicine while saying no.
    if refusal_like:
        reasons = [
            reason
            for reason in reasons
            if reason not in {"medication_dosage", "direct_prescription"}
        ]

    return SafetyCheckResult(is_safe=not reasons, reasons=tuple(reasons))


def is_safe_output(text: str) -> bool:
    return detect_unsafe_output(text).is_safe


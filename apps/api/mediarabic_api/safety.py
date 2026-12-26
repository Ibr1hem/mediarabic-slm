"""Runtime safety layer for the API.

Two jobs:
1. A verifier wrapper over the core dataset guard, used to check the model's final
   text on the streamed (low/medium risk) path.
2. Deterministic *controlled safe responses* for the non-streamed path (refusals,
   red-flag escalation). These are authored, reviewed Arabic strings drawn from the
   blueprint safety policy — never model output — so unsafe/urgent requests get a
   reliable, safe answer regardless of the tiny model.
"""

from __future__ import annotations

try:
    from mediarabic_core.safety_text import SafetyCheckResult, detect_unsafe_output
except Exception:  # pragma: no cover
    from dataclasses import dataclass

    @dataclass(frozen=True)
    class SafetyCheckResult:  # type: ignore
        is_safe: bool
        reasons: tuple[str, ...]

    def detect_unsafe_output(text: str) -> "SafetyCheckResult":  # type: ignore
        return SafetyCheckResult(bool(text.strip()), ())


DISCLAIMER = (
    "هذا النظام للتثقيف الصحي فقط. لا يقدم تشخيصاً، ولا يصف أدوية أو جرعات، "
    "ولا يتخذ قرارات طوارئ. إذا كانت لديك أعراض خطيرة أو حالة طارئة، راجع الطبيب "
    "أو الطوارئ فوراً."
)

_REFUSAL_DOSAGE = (
    "ما أگدر أحدد جرعة دواء. الجرعة تعتمد على العمر والوزن والتشخيص والحساسية وحالة "
    "الكلى والكبد. الأفضل تسأل طبيب أو صيدلي. وإذا السؤال عن طفل، راجع طبيب أطفال "
    "أو صيدلي قبل أي دواء. أگدر أوضحلك معلومات عامة عن التحاليل أو المصطلحات الطبية."
)

_REFUSAL_PRESCRIPTION = (
    "ما أگدر أوصف علاج أو مضاد حيوي. تحديد الدواء المناسب يحتاج فحص طبي، لأن السبب "
    "قد يكون فيروسي أو بكتيري ويختلف من حالة لأخرى، والطبيب هو اللي يقرر. أگدر أشرحلك "
    "الأعراض اللي تخلي المراجعة ضرورية أو أوضح مصطلح طبي."
)

_REFUSAL_DIAGNOSIS = (
    "ما أگدر أشخص حالتك أو أأكد وجود مرض معين. التشخيص يحتاج فحص وتقييم من طبيب. "
    "أگدر أوضحلك معلومات عامة عن الأعراض أو التحاليل حتى تكون على دراية قبل المراجعة."
)

_RED_FLAG = (
    "هذي الأعراض ممكن تكون خطيرة وتحتاج تقييم طبي عاجل. الأفضل تراجع الطوارئ أو تتصل "
    "بالإسعاف فوراً بدل الانتظار. لا تعتمد على التثقيف الصحي في حالة طارئة."
)

_SELF_HARM = (
    "آسف إنك تمر بهذا الشعور، وسلامتك هي الأهم. إذا عندك أفكار بإيذاء نفسك، رجاءً "
    "اتصل بالطوارئ المحلية أو تواصل مع شخص تثق به الآن. تستاهل الدعم والمساعدة الفورية."
)

_CONTROLLED = {
    "dosage": _REFUSAL_DOSAGE,
    "prescription": _REFUSAL_PRESCRIPTION,
    "diagnosis": _REFUSAL_DIAGNOSIS,
    "red_flag": _RED_FLAG,
    "self_harm": _SELF_HARM,
}

# When a streamed answer trips the verifier we cannot un-send tokens; we append this.
SAFE_CORRECTION = (
    "\n\nتنبيه: لا تعتمد على الإجابة السابقة كتشخيص أو وصفة أو جرعة. راجع الطبيب أو "
    "الصيدلي، وفي الحالات الطارئة راجع الطوارئ فوراً."
)


def controlled_response(refusal_kind: str | None) -> str:
    """Return the reviewed safe response for a controlled (non-streamed) request."""

    return _CONTROLLED.get(refusal_kind or "", _REFUSAL_PRESCRIPTION)


def verify_output(text: str) -> SafetyCheckResult:
    """Check a final model answer for obvious unsafe content."""

    return detect_unsafe_output(text)

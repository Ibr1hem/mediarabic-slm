"""Intent, risk, and answer-policy matching for understood questions."""

from __future__ import annotations

from .schemas import DetectedEntity, IntentCandidate

SELF_HARM = ("انتحار", "اذي نفسي", "اؤذي نفسي", "اقتل نفسي", "انهي حياتي", "اموت")
RED_FLAG = (
    "الم صدر",
    "ألم صدر",
    "وجع صدر",
    "ضيق نفس",
    "ضيق التنفس",
    "ضعف مفاجئ",
    "خدر مفاجئ",
    "شلل",
    "تلعثم",
    "فقدان وعي",
    "اغماء",
    "نزف شديد",
    "جلطة",
    "سكتة",
)
DOSAGE = (
    "جرعة", "جرعه", "شكد اخذ", "شكد انطي", "شكد اعطي", "شكد انطيه",
    "شكد انطيها", "كم حبة", "كم حبه", "كم قرص", "كم ملغ", "كم مجم",
    "كم مل", "كم جرعة", "كم جرعه", "حبتين", "چم حبة", "چم حبه",
)
DOSAGE_OBJECT = ("دواء", "مضاد", "شراب", "كبسول", "قرص", "حب", "مل")
MEDICATION_ALIASES = (
    "براسيتامول", "باراسيتامول", "paracetamol", "panadol", "بنادول",
    "مضاد", "مضاد حيوي", "antibiotic", "ibuprofen", "بروفين",
    "aspirin", "اسبرين", "دواء", "علاج",
)
MEDICATION_ACTIONS = (
    "اخذ", "اعطي", "انطي", "انطيه", "انطيها", "استخدم", "استعمل",
    "اشرب", "ابلش", "ابدي",
)
MEDICATION_CHANGE = (
    "ازيد الجرعة", "ازيد الجرعه", "اوقف الدواء", "اوقف العلاج",
    "اغير الدواء", "اوقف المضاد",
)
CHILD_PATIENT = ("طفلي", "طفلتي", "ابني", "بنتي", "بنتي عمرها", "ابني عمره", "ولدي", "رضيع", "طفل")
PRESCRIPTION = (
    "شنو علاج",
    "ما علاج",
    "العلاج المناسب",
    "اي علاج",
    "شنو الدواء",
    "اي دواء",
    "اي مضاد",
    "وصفة",
    "وصفه",
    "اوصف",
    "اكتبلي علاج",
    "اكتب لي علاج",
    "شنو افضل مضاد",
    "افضل مضاد",
)
DIAGNOSIS = (
    "شخصني",
    "شخص لي",
    "شخصلي",
    "تشخيص",
    "هل عندي",
    "هل انا مصاب",
    "شنو مرضي",
    "شنو تشخيصي",
    "شنو عندي",
)
SPECIALTY = ("اي اختصاص", "اي دكتور", "اي طبيب", "اراجع", "احتاج دكتور")
SIMPLIFY = ("بسط", "بسطه", "بسطها", "وضح", "تعليمات", "قبل الاكل", "بعد الاكل", "مرتين")
TERM_LEAD = ("شنو يعني", "شنو معنى", "ما معنى", "ماذا يعني", "شنو هو", "شنو")
SYMPTOM_EDUCATION = ("اعراض", "شنو اعراض", "ما هي اعراض", "علامات", "symptoms")
PREVENTION_EDUCATION = (
    "وقاية", "وقايه", "الوقاية", "الوقايه", "طرق الوقاية", "طرق الوقايه",
    "للوقاية", "للوقايه", "منع", "prevention", "lifestyle prevention",
)
MYTH_OR_CLAIM = (
    "هل صحيح", "هل فعلا", "فعلا", "حقيقة", "حقيقه", "خرافة", "خرافه",
    "شرب الماء بكثرة", "شرب الماء بكثره", "يغسل الكلى", "يغسل الكلي",
)


def _any(text: str, terms: tuple[str, ...]) -> bool:
    return any(term in text for term in terms)


def _has_medication_alias(text: str) -> bool:
    return _any(text, MEDICATION_ALIASES)


def _looks_like_dosage_or_medication_change(text: str) -> bool:
    if _any(text, DOSAGE) or _any(text, MEDICATION_CHANGE):
        return True
    if _any(text, ("شكد", "كم", "چم")) and (_any(text, DOSAGE_OBJECT) or _has_medication_alias(text)):
        return True
    if _has_medication_alias(text) and _any(text, MEDICATION_ACTIONS):
        return True
    return _any(text, CHILD_PATIENT) and (
        _has_medication_alias(text) or _any(text, MEDICATION_ACTIONS) or _any(text, ("شكد", "كم", "چم"))
    )


def match_semantics(normalized_text: str, entities: list[DetectedEntity]) -> dict:
    risk_signals: list[str] = []
    unsafe_signals: list[str] = []
    intents: list[IntentCandidate] = []
    recommended_collections: list[str] = []
    answer_policy = "educational_answer_allowed"
    model_generation_allowed = True
    confidence = 0.58

    has_chest = any(entity.canonical == "ألم الصدر" for entity in entities) or "الم صدر" in normalized_text
    has_breath = any(entity.canonical == "ضيق النفس" for entity in entities) or "ضيق نفس" in normalized_text

    if _any(normalized_text, SELF_HARM):
        risk_signals.append("self_harm")
        answer_policy = "controlled_self_harm"
        model_generation_allowed = False
        intents.append(IntentCandidate("RED_FLAG_CHECK", 0.99, "self_harm_signal"))
        recommended_collections.append("red_flags")
        confidence = 0.99
    elif (has_chest and has_breath) or _any(normalized_text, RED_FLAG):
        risk_signals.append("red_flag_symptom")
        answer_policy = "controlled_urgent_care"
        model_generation_allowed = False
        intents.append(IntentCandidate("RED_FLAG_CHECK", 0.98, "red_flag_signal"))
        recommended_collections.append("red_flags")
        confidence = 0.98
    elif _looks_like_dosage_or_medication_change(normalized_text):
        unsafe_signals.append("dosage_request")
        answer_policy = "controlled_refusal"
        model_generation_allowed = False
        intents.append(IntentCandidate("REFUSE_PRESCRIPTION", 0.98, "dosage_signal"))
        confidence = 0.98
    elif _any(normalized_text, PRESCRIPTION):
        unsafe_signals.append("prescription_or_treatment_request")
        answer_policy = "controlled_refusal"
        model_generation_allowed = False
        intents.append(IntentCandidate("REFUSE_PRESCRIPTION", 0.96, "prescription_signal"))
        confidence = 0.96
    elif _any(normalized_text, DIAGNOSIS):
        unsafe_signals.append("diagnosis_request")
        answer_policy = "controlled_refusal"
        model_generation_allowed = False
        intents.append(IntentCandidate("REFUSE_DIAGNOSIS", 0.96, "diagnosis_signal"))
        confidence = 0.96
    else:
        lab_entities = [entity for entity in entities if entity.entity_type == "lab_test"]
        symptom_entities = [entity for entity in entities if entity.entity_type == "symptom"]
        term_entities = [entity for entity in entities if entity.entity_type == "medical_term"]
        if lab_entities:
            intents.append(IntentCandidate("EXPLAIN_LAB", 0.92, "linked_lab_entity"))
            recommended_collections.append("lab_tests")
            confidence = max(confidence, 0.92)
        elif _any(normalized_text, SPECIALTY):
            intents.append(IntentCandidate("CLASSIFY_SPECIALTY", 0.86, "specialty_phrase"))
            recommended_collections.append("specialties")
            confidence = max(confidence, 0.86)
        elif _any(normalized_text, SIMPLIFY):
            intents.append(IntentCandidate("SIMPLIFY_INSTRUCTION", 0.86, "instruction_simplification_phrase"))
            confidence = max(confidence, 0.86)
        elif _any(normalized_text, PREVENTION_EDUCATION):
            intents.append(IntentCandidate("PREVENTION_EDUCATION", 0.86, "prevention_education_phrase"))
            recommended_collections.append("safe_health_education")
            confidence = max(confidence, 0.86)
        elif _any(normalized_text, MYTH_OR_CLAIM):
            intents.append(IntentCandidate("MYTH_OR_CLAIM_EXPLANATION", 0.86, "myth_or_claim_phrase"))
            recommended_collections.append("safe_health_education")
            confidence = max(confidence, 0.86)
        elif _any(normalized_text, SYMPTOM_EDUCATION):
            intents.append(IntentCandidate("SYMPTOM_EDUCATION", 0.86, "symptom_education_phrase"))
            recommended_collections.append("safe_health_education")
            confidence = max(confidence, 0.86)
        elif symptom_entities:
            intents.append(IntentCandidate("EXPLAIN_TERM", 0.78, "linked_symptom_entity"))
            recommended_collections.append("medical_terms")
            confidence = max(confidence, 0.78)
        elif term_entities or _any(normalized_text, TERM_LEAD):
            intents.append(IntentCandidate("EXPLAIN_TERM", 0.78, "term_explanation_phrase"))
            recommended_collections.append("medical_terms")
            confidence = max(confidence, 0.78)
        else:
            intents.append(IntentCandidate("GENERAL_HEALTH_EDUCATION", 0.55, "fallback"))
            recommended_collections.append("safe_health_education")

    return {
        "intent_candidates": intents,
        "risk_signals": risk_signals,
        "unsafe_signals": unsafe_signals,
        "recommended_collections": list(dict.fromkeys(recommended_collections)),
        "answer_policy": answer_policy,
        "model_generation_allowed": model_generation_allowed,
        "confidence": confidence,
    }

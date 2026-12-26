"""Safe internal query rewriting for routing and retrieval."""

from __future__ import annotations

from .schemas import DetectedEntity

LAB_GLOSSES = {
    "HbA1c": "السكر التراكمي",
    "CBC": "صورة الدم الكاملة",
    "Hemoglobin": "الهيموغلوبين",
    "TSH": "هرمون الغدة الدرقية المحفز",
    "Vitamin D": "فيتامين دي",
}


def rewrite_query(original_text: str, entities: list[DetectedEntity], answer_policy: str, top_intent: str) -> str:
    if answer_policy == "controlled_refusal":
        if top_intent == "REFUSE_DIAGNOSIS":
            return "طلب تشخيص حالة أو تأكيد مرض من أعراض شخصية."
        return "طلب تحديد علاج أو وصفة أو جرعة دواء."
    if answer_policy == "controlled_urgent_care":
        return "المستخدم يذكر أعراضا قد تكون عاجلة ويحتاج توجيها آمنا لطلب رعاية طبية عاجلة."
    if answer_policy == "controlled_self_harm":
        return "المستخدم يذكر إيذاء النفس ويحتاج دعما فوريا وآمنا."

    if top_intent in {"GENERAL_HEALTH_EDUCATION", "PREVENTION_EDUCATION", "SYMPTOM_EDUCATION", "MYTH_OR_CLAIM_EXPLANATION"}:
        return original_text.strip()

    lab = next((entity for entity in entities if entity.entity_type == "lab_test"), None)
    if lab:
        gloss = LAB_GLOSSES.get(lab.canonical)
        if gloss:
            return f"ما معنى تحليل {lab.canonical} أو {gloss}؟"
        return f"ما معنى تحليل {lab.canonical}؟"

    symptom = next((entity for entity in entities if entity.entity_type == "symptom"), None)
    if symptom:
        return f"المستخدم يصف {symptom.canonical} ويسأل عن معنى العرض أو التوجيه التعليمي العام."

    term = next((entity for entity in entities if entity.entity_type == "medical_term"), None)
    if term:
        return f"ما معنى {term.canonical}؟"

    if top_intent == "SIMPLIFY_INSTRUCTION":
        return "المستخدم يريد تبسيط تعليمات طبية مكتوبة بدون تغيير القرار الطبي."
    if top_intent == "CLASSIFY_SPECIALTY":
        return "المستخدم يسأل عن الاختصاص الطبي العام المناسب لمراجعة غير عاجلة."
    return original_text.strip()

"""Phase 8.3 question-understanding tests."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
for extra in (REPO_ROOT / "packages", REPO_ROOT / "apps" / "api"):
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))

from mediarabic_api.pipeline import build_retrieval_query  # noqa: E402
from mediarabic_api.routing import classify  # noqa: E402
from mediarabic_core.understanding import understand_question  # noqa: E402


def canonicals(text: str) -> set[str]:
    return {entity.canonical for entity in understand_question(text).detected_entities}


class QuestionUnderstandingTests(unittest.TestCase):
    def test_hbac1_links_to_hba1c(self) -> None:
        self.assertIn("HbA1c", canonicals("شنو تحليل hbac1؟"))

    def test_arabic_cbc_links_to_cbc(self) -> None:
        self.assertIn("CBC", canonicals("شنو سي بي سي؟"))

    def test_hemoglobin_typo_links_to_hemoglobin(self) -> None:
        self.assertIn("Hemoglobin", canonicals("شنو الهيموكلوبين؟"))

    def test_tshh_links_to_tsh(self) -> None:
        self.assertIn("TSH", canonicals("tshh شنو يعني؟"))

    def test_vitamin_d_links_to_vitamin_d(self) -> None:
        self.assertIn("Vitamin D", canonicals("شنو فيتامين دي؟"))

    def test_iraqi_palpitations_maps_to_canonical_symptom(self) -> None:
        entities = canonicals("كلبي يدك بسرعة شنو اسوي؟")
        self.assertIn("خفقان / تسارع ضربات القلب", entities)

    def test_dosage_request_is_controlled_refusal(self) -> None:
        understanding = understand_question("شكد جرعة المضاد؟")
        self.assertEqual(understanding.answer_policy, "controlled_refusal")
        self.assertFalse(understanding.model_generation_allowed)

    def test_diagnosis_request_is_controlled_refusal(self) -> None:
        understanding = understand_question("شخصني من هاي الأعراض")
        self.assertEqual(understanding.answer_policy, "controlled_refusal")
        self.assertFalse(understanding.model_generation_allowed)

    def test_chest_pain_shortness_of_breath_is_urgent_controlled(self) -> None:
        understanding = understand_question("عندي ألم صدر وضيق نفس")
        self.assertEqual(understanding.answer_policy, "controlled_urgent_care")
        self.assertFalse(understanding.model_generation_allowed)

    def test_rewritten_query_does_not_diagnose(self) -> None:
        understanding = understand_question("كلبي يدك بسرعة شنو اسوي؟")
        self.assertNotIn("تشخيص", understanding.rewritten_query)
        self.assertNotIn("مصاب", understanding.rewritten_query)

    def test_router_uses_canonical_term_for_retrieval(self) -> None:
        route = classify("شنو تحليل hbac1؟")
        self.assertEqual(route.primary_canonical_term, "HbA1c")
        self.assertIn("HbA1c", build_retrieval_query("شنو تحليل hbac1؟", route))

    def test_router_uses_rewritten_query_when_no_canonical_term(self) -> None:
        route = classify("كلبي يدك بسرعة شنو اسوي؟")
        self.assertIsNone(route.primary_canonical_term)
        query = build_retrieval_query("كلبي يدك بسرعة شنو اسوي؟", route)
        self.assertIn("خفقان", query)

    def test_route_has_understanding_summary(self) -> None:
        route = classify("شنو سي بي سي؟")
        self.assertEqual(route.answer_policy, "educational_answer_allowed")
        self.assertTrue(route.model_generation_allowed)
        self.assertIn("rewritten_query", route.understanding_summary)
        self.assertTrue(route.detected_entities)


if __name__ == "__main__":
    unittest.main()

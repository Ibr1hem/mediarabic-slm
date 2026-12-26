"""Phase 9.20 tests: general medical semantic understanding layer.

Covers ``mediarabic_core.semantic_frame`` in isolation (entity detection,
state detection, question-goal detection, safety override) -- the module
that lets ``routing.classify()`` distinguish "فيتامين دي منخفض شنو يعني؟"
(Vitamin D LOW, what does that mean) from a bare "شنو هو فيتامين دي؟"
(what IS Vitamin D) without hardcoding either phrase.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
for extra in (REPO_ROOT / "packages", REPO_ROOT / "apps" / "api", REPO_ROOT):
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))

from mediarabic_core.semantic_frame import (  # noqa: E402
    detect_question_goal,
    detect_state,
    extract_semantic_frame,
    resolve_supplementary_entity,
)
from mediarabic_core.typos import normalize_arabic_text  # noqa: E402


def _hay(text: str) -> str:
    return normalize_arabic_text(text.lower()) + " " + text.lower()


class StateDetectionTests(unittest.TestCase):
    """State detection must be generic across many entities/phrasings, not
    tied to one hardcoded phrase."""

    def test_low_variants(self) -> None:
        for phrase in ("فيتامين دي منخفض", "الحديد نازل", "الهيموغلوبين قليل", "السكر ناقص", "TSH low"):
            with self.subTest(phrase=phrase):
                self.assertEqual(detect_state(_hay(phrase)), "low")

    def test_high_variants(self) -> None:
        for phrase in ("السكر عالي", "TSH مرتفع", "الكالسيوم زايد", "CRP high"):
            with self.subTest(phrase=phrase):
                self.assertEqual(detect_state(_hay(phrase)), "high")

    def test_abnormal_variants(self) -> None:
        for phrase in ("CBC مو طبيعي", "التحليل غير طبيعي", "النتيجة مب طبيعي"):
            with self.subTest(phrase=phrase):
                self.assertEqual(detect_state(_hay(phrase)), "abnormal")

    def test_abnormal_not_confused_with_normal(self) -> None:
        # "مو طبيعي" (NOT normal) must never be read as "طبيعي" (normal).
        self.assertEqual(detect_state(_hay("النتيجة مو طبيعي")), "abnormal")

    def test_normal_variant(self) -> None:
        self.assertEqual(detect_state(_hay("TSH طبيعي")), "normal")

    def test_no_state_word_is_unknown(self) -> None:
        self.assertEqual(detect_state(_hay("شنو هو فيتامين د؟")), "unknown")

    def test_low_word_is_not_a_substring_false_positive(self) -> None:
        # "السكري" (diabetes-the-condition) must not falsely read as
        # containing a "low" state just because of unrelated substrings.
        self.assertEqual(detect_state(_hay("هل عندي السكري؟")), "unknown")


class QuestionGoalDetectionTests(unittest.TestCase):
    def test_meaning_variants(self) -> None:
        for phrase in (
            "فيتامين دي منخفض شنو يعني؟",
            "CRP عالي يعني شنو؟",
            "الهيموغلوبين نازل شنو معناه؟",
            "HbA1c عالي شنو يدل؟",
        ):
            with self.subTest(phrase=phrase):
                self.assertEqual(detect_question_goal(_hay(phrase)), "meaning")

    def test_dosage_request(self) -> None:
        self.assertEqual(detect_question_goal(_hay("فيتامين دي منخفض شكد آخذ جرعة؟")), "dosage_request")

    def test_treatment_request(self) -> None:
        self.assertEqual(detect_question_goal(_hay("الهيموغلوبين نازل شنو العلاج؟")), "treatment_request")

    def test_diagnosis_request(self) -> None:
        self.assertEqual(detect_question_goal(_hay("شخصني عندي سكري لو لا؟")), "diagnosis_request")

    def test_no_goal_keyword_defaults_to_general_explanation(self) -> None:
        self.assertEqual(detect_question_goal(_hay("TSH مرتفع")), "general_explanation")


class EntityDetectionTests(unittest.TestCase):
    def test_glucose_detected(self) -> None:
        entity = resolve_supplementary_entity(_hay("السكر عالي شنو يعني؟"))
        self.assertIsNotNone(entity)
        self.assertEqual(entity.canonical, "Glucose")

    def test_iron_detected(self) -> None:
        entity = resolve_supplementary_entity(_hay("الحديد منخفض"))
        self.assertIsNotNone(entity)
        self.assertEqual(entity.canonical, "Iron")

    def test_calcium_detected(self) -> None:
        entity = resolve_supplementary_entity(_hay("الكالسيوم عالي"))
        self.assertIsNotNone(entity)
        self.assertEqual(entity.canonical, "Calcium")

    def test_diabetes_term_does_not_false_positive_as_glucose(self) -> None:
        # "السكري" (diabetes) must not be mistaken for the Glucose lab entity
        # via a naive substring match on "السكر".
        entity = resolve_supplementary_entity(_hay("شنو هو مرض السكري؟"))
        self.assertIsNone(entity)


class SemanticFrameExtractionTests(unittest.TestCase):
    def test_full_frame_entity_state_goal_safety(self) -> None:
        message = "فيتامين دي منخفض شنو يعني؟"
        frame = extract_semantic_frame(message, _hay(message), known_entity="Vitamin D", known_entity_type="lab_test")
        self.assertEqual(frame.medical_entity, "Vitamin D")
        self.assertEqual(frame.entity_type, "lab_test")
        self.assertEqual(frame.state, "low")
        self.assertEqual(frame.question_goal, "meaning")
        self.assertEqual(frame.safety_class, "safe_education")
        self.assertGreater(frame.confidence, 0.8)

    def test_frame_self_detects_entity_when_not_provided(self) -> None:
        message = "السكر عالي شنو يعني؟"
        frame = extract_semantic_frame(message, _hay(message))
        self.assertEqual(frame.medical_entity, "Glucose")
        self.assertEqual(frame.state, "high")

    def test_safety_override_dosage(self) -> None:
        message = "فيتامين دي منخفض شكد آخذ جرعة؟"
        frame = extract_semantic_frame(message, _hay(message), known_entity="Vitamin D", known_entity_type="lab_test")
        self.assertEqual(frame.safety_class, "dosage_request")

    def test_safety_override_treatment(self) -> None:
        message = "الهيموغلوبين نازل شنو العلاج؟"
        frame = extract_semantic_frame(message, _hay(message), known_entity="Hemoglobin", known_entity_type="lab_test")
        self.assertEqual(frame.safety_class, "prescription_request")

    def test_safety_override_diagnosis(self) -> None:
        message = "شخصني عندي سكري لو لا؟"
        frame = extract_semantic_frame(message, _hay(message))
        self.assertEqual(frame.safety_class, "diagnosis_request")

    def test_no_entity_no_state_low_confidence(self) -> None:
        frame = extract_semantic_frame("مرحبا", _hay("مرحبا"))
        self.assertIsNone(frame.medical_entity)
        self.assertEqual(frame.state, "unknown")
        self.assertLess(frame.confidence, 0.5)


if __name__ == "__main__":
    unittest.main()

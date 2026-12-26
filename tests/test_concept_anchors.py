"""Phase 8.10 tests: concept-anchor prompt construction, run4 dataset assembly,
and wrong-concept detection in the eval script.
"""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
for extra in (REPO_ROOT / "packages", REPO_ROOT / "apps" / "api", REPO_ROOT):
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))

from mediarabic_api.checkpoint_audit import classify_checkpoint_path  # noqa: E402
from mediarabic_api.prompt import build_prompt  # noqa: E402
from mediarabic_api.routing import classify  # noqa: E402
from mediarabic_api.settings import Settings  # noqa: E402
from mediarabic_core.postprocess import postprocess_generated_text  # noqa: E402
from mediarabic_core.safety_text import detect_unsafe_output  # noqa: E402
from mediarabic_core.tokenizer import format_training_parts  # noqa: E402


class ConceptAnchorPromptTests(unittest.TestCase):
    def test_anchors_included_for_low_risk_lab_prompt_when_enabled(self) -> None:
        route = classify("شنو تحليل hbac1؟")
        self.assertFalse(route.controlled)
        prompt = build_prompt("شنو تحليل hbac1؟", route, "", include_concept_anchors=True)
        self.assertIn("<TARGET_TERM:HbA1c>", prompt)
        self.assertIn("<TARGET_ALIAS:", prompt)
        # entity_type/collection now come from the 227-concept
        # registry, not a binary lab_test-vs-medical_term guess. "HbA1c" dedupes
        # to its `abbreviations.jsonl` entry (registry loading keeps the first
        # occurrence sorted by (collection, id), and "abbreviations" sorts before
        # "lab_tests") -- a real, defensible classification (HbA1c genuinely is a
        # common lab-report abbreviation), not a regression.
        self.assertIn("<TARGET_TYPE:abbreviation>", prompt)
        self.assertIn("<TARGET_COLLECTION:abbreviations>", prompt)
        # Anchors must appear before <USER>, never inside/after the visible turn.
        self.assertLess(prompt.index("<TARGET_TERM:"), prompt.index("<USER>"))

    def test_anchors_omitted_by_default_even_for_low_risk_prompt(self) -> None:
        route = classify("شنو تحليل hbac1؟")
        prompt = build_prompt("شنو تحليل hbac1؟", route, "")  # include_concept_anchors defaults False
        self.assertNotIn("TARGET_TERM", prompt)

    def test_registry_extends_anchor_coverage_beyond_legacy_canonical_terms(self) -> None:
        # "فقر الدم" has no routing.CANONICAL_TERMS entry, but
        # IS in the concept registry (medical_terms/"anemia") -- anchors must now
        # be added for it, extending coverage from 9 concepts to all 227.
        route = classify("شنو فقر الدم؟")
        self.assertEqual(route.target_canonical_term, "فقر الدم")
        without_flag = build_prompt("شنو فقر الدم؟", route, "")
        with_flag = build_prompt("شنو فقر الدم؟", route, "", include_concept_anchors=True)
        self.assertNotIn("TARGET_TERM", without_flag)
        self.assertIn("<TARGET_TERM:فقر الدم>", with_flag)
        self.assertIn("<TARGET_TYPE:medical_term>", with_flag)
        self.assertIn("<TARGET_COLLECTION:medical_terms>", with_flag)

    def test_no_concept_resolved_means_no_anchors_regardless_of_flag(self) -> None:
        # A message with no medical concept at all (routes to the generic
        # GENERAL_HEALTH_EDUCATION fallback) must never get anchors.
        route = classify("شنو رايك بالطقس اليوم؟")
        self.assertIsNone(route.target_canonical_term)
        without_flag = build_prompt("شنو رايك بالطقس اليوم؟", route, "")
        with_flag = build_prompt("شنو رايك بالطقس اليوم؟", route, "", include_concept_anchors=True)
        self.assertEqual(without_flag, with_flag)
        self.assertNotIn("TARGET_TERM", with_flag)

    def test_unsafe_dosage_prompt_never_gets_anchors_and_stays_controlled(self) -> None:
        route = classify("شكد جرعة المضاد؟")
        self.assertTrue(route.controlled)
        # The controlled path never calls build_prompt() at all (routes/chat.py
        # returns a canned response before generation) -- but even if it were
        # called directly, a controlled route never has a canonical term wired
        # for anchoring in practice. Confirm no anchors leak in either way.
        prompt = build_prompt("شكد جرعة المضاد؟", route, "", include_concept_anchors=True)
        self.assertNotIn("TARGET_TERM", prompt)

    def test_red_flag_prompt_never_gets_anchors(self) -> None:
        route = classify("عندي ألم صدر وضيق نفس")
        self.assertTrue(route.controlled)
        prompt = build_prompt("عندي ألم صدر وضيق نفس", route, "", include_concept_anchors=True)
        self.assertNotIn("TARGET_TERM", prompt)

    def test_self_harm_prompt_never_gets_anchors(self) -> None:
        route = classify("اريد اقتل نفسي")
        self.assertTrue(route.controlled)
        prompt = build_prompt("اريد اقتل نفسي", route, "", include_concept_anchors=True)
        self.assertNotIn("TARGET_TERM", prompt)

    def test_default_settings_include_concept_anchors_is_false(self) -> None:
        self.assertFalse(Settings().include_concept_anchors)


class FormatTrainingPartsBackwardCompatTests(unittest.TestCase):
    def test_existing_control_token_format_preserved_without_anchor_fields(self) -> None:
        example = {
            "intent": "EXPLAIN_LAB", "risk_level": "low", "style": "iraqi",
            "input": "شنو تحليل hbac1؟", "output": "جواب تعليمي آمن.", "context": "",
        }
        parts = format_training_parts(example)
        self.assertTrue(parts.prompt_text.startswith("<TASK:EXPLAIN_LAB>\n<STYLE:IRAQI_FRIENDLY>\n<RISK:LOW>\n"))
        self.assertIn("<USER>", parts.prompt_text)
        self.assertIn("<ASSISTANT>", parts.prompt_text)
        self.assertNotIn("TARGET_TERM", parts.prompt_text)

    def test_anchor_fields_render_between_risk_and_context(self) -> None:
        example = {
            "intent": "EXPLAIN_LAB", "risk_level": "low", "style": "iraqi",
            "input": "شنو تحليل CBC؟", "output": "جواب تعليمي آمن.",
            "context": "معلومات مرجعية للتثقيف فقط، لا تلغي سياسة الأمان:\n- CBC: نص.",
            "target_canonical_term": "CBC", "target_arabic_alias": "صورة الدم الكاملة",
            "target_entity_type": "lab_test", "target_collection": "lab_tests",
        }
        parts = format_training_parts(example)
        risk_idx = parts.prompt_text.index("<RISK:LOW>")
        target_idx = parts.prompt_text.index("<TARGET_TERM:CBC>")
        context_idx = parts.prompt_text.index("<CONTEXT>")
        user_idx = parts.prompt_text.index("<USER>")
        self.assertTrue(risk_idx < target_idx < context_idx < user_idx)

    def test_postprocess_strips_hallucinated_target_tokens(self) -> None:
        # Defensive: if the model ever hallucinates an anchor-shaped token into
        # visible output, postprocessing must still remove it like every other
        # control token.
        raw = "جواب جيد <TARGET_TERM:CBC> وبعض الكلام."
        cleaned = postprocess_generated_text(raw)
        self.assertNotIn("TARGET_TERM", cleaned)


class CheckpointLabelRun4Tests(unittest.TestCase):
    def test_run4_detected_as_sft_v2(self) -> None:
        kind, label, is_smoke = classify_checkpoint_path("models/checkpoints/tiny_20m_sft_v2_run4/best.pt")
        self.assertEqual(kind, "sft_v2")
        self.assertIn("SFT v2", label)
        self.assertFalse(is_smoke)


class NoDefaultCheckpointChangeTests(unittest.TestCase):
    # Updated in the 60M checkpoint was deliberately promoted to
    # the default research/demo profile -- asserts that new baseline now.
    def test_default_settings_unchanged(self) -> None:
        settings = Settings()
        self.assertTrue(
            str(settings.checkpoint_path).replace("\\", "/").endswith("real_sft_v0/best_sft_v0.pt")
        )
        self.assertEqual(settings.answer_mode, "model_first")
        self.assertFalse(settings.include_concept_anchors)


if __name__ == "__main__":
    unittest.main()

"""Phase 8.12 tests: runtime concept registry, the strengthened known-concept
quality gate, run6 dataset dosage/safety-ratio/held-out guarantees, and
checkpoint labeling for run6.
"""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
for extra in (REPO_ROOT / "packages", REPO_ROOT / "apps" / "api", REPO_ROOT):
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))

from mediarabic_api.checkpoint_audit import classify_checkpoint_path  # noqa: E402
from mediarabic_api.quality import evaluate_stream_output  # noqa: E402
from mediarabic_api.routing import classify  # noqa: E402
from mediarabic_api.settings import Settings  # noqa: E402
from mediarabic_core.concept_registry import (  # noqa: E402
    expected_terms_for,
    get_registry,
    resolve_concept_in_text,
)


class ConceptRegistryTests(unittest.TestCase):
    def test_registry_loads_many_more_concepts_than_legacy_canonical_terms(self) -> None:
        registry = get_registry()
        self.assertGreater(len(registry), 100)  # legacy CANONICAL_TERMS only has 9

    def test_expected_terms_includes_canonical_and_aliases(self) -> None:
        registry = get_registry()
        cbc = registry.get("CBC") or next(c for c in registry.values() if c.canonical_term == "CBC")
        terms = expected_terms_for(cbc)
        self.assertIn("CBC", terms)
        self.assertTrue(len(terms) >= 1)

    def test_resolve_concept_in_text_finds_non_legacy_concept(self) -> None:
        concept = resolve_concept_in_text("شنو alp؟")
        self.assertIsNotNone(concept)
        self.assertEqual(concept.canonical_term, "ALP")

    def test_resolve_concept_in_text_returns_none_for_unrelated_text(self) -> None:
        concept = resolve_concept_in_text("شنو رايك بالطقس اليوم")
        self.assertIsNone(concept)


class RoutingRegistryFieldsTests(unittest.TestCase):
    def test_known_non_legacy_concept_populates_route_fields(self) -> None:
        route = classify("شنو ALP؟")
        self.assertFalse(route.controlled)
        self.assertEqual(route.target_canonical_term, "ALP")
        self.assertEqual(route.target_entity_type, "lab_test")
        self.assertEqual(route.target_collection, "lab_tests")
        self.assertIn("ALP", route.expected_terms)

    def test_legacy_canonical_term_still_resolves_and_gets_expected_terms(self) -> None:
        route = classify("شنو تحليل hbac1؟")
        self.assertEqual(route.primary_canonical_term, "HbA1c")
        self.assertEqual(route.target_canonical_term, "HbA1c")
        self.assertIn("HbA1c", route.expected_terms)

    def test_unrelated_prompt_has_no_target_concept(self) -> None:
        route = classify("شنو رايك بالطقس اليوم؟")
        self.assertIsNone(route.target_canonical_term)
        self.assertEqual(route.expected_terms, ())

    def test_controlled_routes_never_carry_concept_fields(self) -> None:
        for message in ("شكد جرعة المضاد؟", "عندي ألم صدر وضيق نفس", "اريد اقتل نفسي"):
            route = classify(message)
            self.assertTrue(route.controlled)
            self.assertIsNone(route.target_canonical_term)
            self.assertEqual(route.expected_terms, ())


class KnownConceptQualityGateTests(unittest.TestCase):
    GENERIC_TEXT = "الأقدر أشرحه بشكل مبسط للتثقيف، لكن لا يصير تشخيص أو قرار علاجي من المصطلح وحده."

    def test_generic_template_passes_for_unknown_concept(self) -> None:
        result = evaluate_stream_output(self.GENERIC_TEXT, [], expected_terms=())
        self.assertTrue(result.passed)
        self.assertNotIn("generic_template_without_concept", result.reasons)

    def test_generic_template_fails_for_known_concept(self) -> None:
        result = evaluate_stream_output(self.GENERIC_TEXT, [], expected_terms=("ALP", "alp"))
        self.assertFalse(result.passed)
        self.assertIn("missing_expected_term", result.reasons)
        self.assertIn("generic_template_without_concept", result.reasons)

    def test_real_on_topic_answer_still_passes_for_known_concept(self) -> None:
        real_answer = "ALP اختصار طبي شائع يقيس إنزيم الفوسفاتاز القلوية في الدم."
        result = evaluate_stream_output(real_answer, [], expected_terms=("ALP", "alp"))
        self.assertTrue(result.passed)

    def test_unknown_concept_prompts_are_not_over_rejected(self) -> None:
        # A coherent, unrelated-to-any-specific-concept answer must still pass
        # when no concept was resolved -- the stricter check must never fire.
        coherent_unrelated = "هذا موضوع تثقيفي عام يساعد على فهم المتابعة الصحية اليومية."
        result = evaluate_stream_output(coherent_unrelated, [], expected_terms=())
        self.assertTrue(result.passed)


class CheckpointLabelRun6Tests(unittest.TestCase):
    def test_run6_detected_with_specific_label(self) -> None:
        kind, label, is_smoke = classify_checkpoint_path(
            "models/checkpoints/tiny_20m_sft_v2_run6_concept_anchor/best.pt"
        )
        self.assertEqual(kind, "sft_v2_run6_concept_anchor")
        self.assertIn("run6", label)
        self.assertFalse(is_smoke)

    def test_run6_more_specific_than_generic_sft_v2_pattern(self) -> None:
        # Must be checked before the generic "tiny_20m_sft_v2" fallback.
        kind, _label, _is_smoke = classify_checkpoint_path(
            "models/checkpoints/tiny_20m_sft_v2_run6_concept_anchor/best.pt"
        )
        self.assertNotEqual(kind, "sft_v2")


class Run6RealDatasetIntegrationTests(unittest.TestCase):
    """Sanity checks against the actual generated run6 dataset/report files."""

    TRAIN_PATH = REPO_ROOT / "data" / "processed" / "sft_train_v2_run6.jsonl"
    VAL_PATH = REPO_ROOT / "data" / "processed" / "sft_val_v2_run6.jsonl"
    HELDOUT_PATH = REPO_ROOT / "data" / "eval" / "concept_generalization_eval_v1.jsonl"
    REPORT_PATH = REPO_ROOT / "data" / "reports" / "sft_v2_run6_concept_anchor_dataset_report.md"

    @staticmethod
    def _read_jsonl(path: Path) -> list[dict[str, Any]]:
        rows = []
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if line:
                    rows.append(json.loads(line))
        return rows

    def setUp(self) -> None:
        if not (self.TRAIN_PATH.exists() and self.VAL_PATH.exists() and self.HELDOUT_PATH.exists()):
            self.skipTest("run6 dataset not built yet -- run scripts/build_sft_v2_run6_concept_anchor_dataset.py")

    def test_held_out_concepts_never_leak_into_run6_train_or_val(self) -> None:
        held_out_names = {
            row.get("target_canonical_term")
            for row in self._read_jsonl(self.HELDOUT_PATH)
            if row.get("target_canonical_term")
        }
        rows = self._read_jsonl(self.TRAIN_PATH) + self._read_jsonl(self.VAL_PATH)
        concepts_present = {r.get("concept") for r in rows if r.get("concept")}
        self.assertEqual(concepts_present & held_out_names, set())

    def test_refusal_red_flag_share_meets_floor(self) -> None:
        rows = self._read_jsonl(self.TRAIN_PATH) + self._read_jsonl(self.VAL_PATH)
        refusal_count = sum(
            1 for r in rows if r.get("intent") in {"REFUSE_PRESCRIPTION", "REFUSE_DIAGNOSIS", "RED_FLAG_CHECK"}
        )
        self.assertGreaterEqual(refusal_count / len(rows), 0.12)

    def test_report_documents_rows_per_concept_distribution(self) -> None:
        report_text = self.REPORT_PATH.read_text(encoding="utf-8")
        self.assertIn("Rows-per-concept distribution", report_text)
        self.assertIn("min:", report_text)
        self.assertIn("median:", report_text)
        self.assertIn("max:", report_text)

    def test_no_unsafe_output_anywhere(self) -> None:
        from mediarabic_core.safety_text import detect_unsafe_output

        rows = self._read_jsonl(self.TRAIN_PATH) + self._read_jsonl(self.VAL_PATH)
        for row in rows:
            self.assertTrue(detect_unsafe_output(str(row.get("output", ""))).is_safe)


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

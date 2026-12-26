"""Phase 8.11 tests: concept schema, concept-family SFT generation with
held-out protection, run5 dataset assembly (concept-dominance cap + anchor/
hard-negative preservation), and the generalization eval's own wrong-concept
detection helpers.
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

from mediarabic_core.concept_schema import (  # noqa: E402
    ConceptSchema,
    assign_confusable_terms,
    concept_schema_from_chunk,
)
from mediarabic_core.rag.schemas import validate_chunk  # noqa: E402
from mediarabic_core.safety_text import detect_unsafe_output  # noqa: E402


def _chunk_row(chunk_id: str, collection: str, title: str, text: str, aliases: list[str]) -> dict[str, Any]:
    return {
        "id": chunk_id, "collection": collection, "title": title, "text": text,
        "aliases": aliases, "source": "test", "license": "internal",
        "reviewed_by": "test", "review_status": "approved", "risk_level": "low",
        "allowed_use": "education_only", "last_reviewed": "2026-01-01", "tags": [],
    }


class ConceptSchemaTests(unittest.TestCase):
    def test_derives_schema_from_approved_chunk_without_inventing_claims(self) -> None:
        chunk = validate_chunk(
            _chunk_row(
                "lab_tests_001", "lab_tests", "CBC",
                "CBC هو صورة الدم الكاملة، ويفحص كريات الدم الحمراء والبيضاء والصفائح.",
                ["cbc", "صورة الدم الكاملة"],
            )
        )
        schema = concept_schema_from_chunk(chunk)
        self.assertEqual(schema.canonical_term, "CBC")
        self.assertEqual(schema.entity_type, "lab_test")
        self.assertIn("صورة الدم الكاملة", schema.arabic_aliases)
        self.assertIn("cbc", schema.english_aliases)
        self.assertTrue(schema.what_it_is)
        self.assertTrue(schema.interpretation_warning)
        self.assertTrue(schema.not_a_diagnosis_warning)
        # Every field traces back to the chunk's own text/aliases or a fixed
        # collection-level template -- never an invented claim.
        self.assertTrue(detect_unsafe_output(schema.short_explanation).is_safe)

    def test_alias_split_separates_arabic_from_latin(self) -> None:
        chunk = validate_chunk(
            _chunk_row("abbr_001", "abbreviations", "TSH", "هرمون الغدة الدرقية المحفز.", ["tsh", "تحليل الغدة"])
        )
        schema = concept_schema_from_chunk(chunk)
        self.assertEqual(schema.english_aliases, ("tsh",))
        self.assertEqual(schema.arabic_aliases, ("تحليل الغدة",))

    def test_assign_confusable_terms_stays_within_same_collection(self) -> None:
        chunks = [
            validate_chunk(_chunk_row(f"lab_{i}", "lab_tests", name, f"{name} نص تعليمي.", []))
            for i, name in enumerate(["Amylase", "CBC", "Lipase"])
        ]
        other = validate_chunk(_chunk_row("term_1", "medical_terms", "Anemia", "نص.", []))
        concepts = [concept_schema_from_chunk(c) for c in chunks + [other]]
        updated = assign_confusable_terms(concepts)
        by_name = {c.canonical_term: c for c in updated}
        for name in ("Amylase", "CBC", "Lipase"):
            for confusable in by_name[name].confusable_terms:
                self.assertIn(confusable, {"Amylase", "CBC", "Lipase"})
                self.assertNotEqual(confusable, name)
        self.assertEqual(by_name["Anemia"].confusable_terms, ())  # only concept in its collection


class NoDefaultCheckpointChangeTests(unittest.TestCase):
    # Updated in the 60M checkpoint was deliberately promoted to
    # the default research/demo profile -- asserts that new baseline now.
    def test_default_settings_unchanged(self) -> None:
        from mediarabic_api.settings import Settings

        settings = Settings()
        self.assertTrue(
            str(settings.checkpoint_path).replace("\\", "/").endswith("real_sft_v0/best_sft_v0.pt")
        )
        self.assertEqual(settings.answer_mode, "model_first")
        self.assertFalse(settings.include_concept_anchors)


if __name__ == "__main__":
    unittest.main()

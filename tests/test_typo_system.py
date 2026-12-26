from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from mediarabic_core.safety_text import detect_unsafe_output
from mediarabic_core.typos import (
    generate_orthographic_variants,
    load_typo_aliases,
    normalize_arabic_text,
    resolve_likely_medical_term,
)
from scripts.build_typo_db import build_typo_db


REPO_ROOT = Path(__file__).resolve().parents[1]


def write_jsonl(path: Path, rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False))
            handle.write("\n")


def read_jsonl(path: Path) -> list[dict[str, str]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


class TypoSystemTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.aliases = load_typo_aliases(REPO_ROOT / "data" / "typos")

    def test_arabic_normalization_works(self) -> None:
        self.assertEqual(normalize_arabic_text("أعراضُ الغُدَّة"), "اعراض الغده")
        self.assertEqual(normalize_arabic_text("دوووخة"), "دووخه")

    def test_hba1c_variants_resolve(self) -> None:
        matches = resolve_likely_medical_term("شنو hbac1؟", self.aliases)
        self.assertEqual(matches[0].canonical, "HbA1c")

    def test_cbc_arabic_resolves(self) -> None:
        matches = resolve_likely_medical_term("سي بي سي", self.aliases)
        self.assertEqual(matches[0].canonical, "CBC")

    def test_hemoglobin_typo_resolves(self) -> None:
        matches = resolve_likely_medical_term("هيموكلوبين", self.aliases)
        self.assertIn(matches[0].canonical, {"Hemoglobin", "الهيموغلوبين"})

    def test_generated_variants_are_deduplicated(self) -> None:
        variants = generate_orthographic_variants("الغدة الدرقية")
        self.assertEqual(len(variants), len(set(variants)))

    def test_build_typo_db_creates_report(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            temp = Path(temp_dir)
            output = temp / "generated_typo_pairs.jsonl"
            report = temp / "typo_db_report.md"

            rows = build_typo_db(REPO_ROOT / "data" / "typos", output, report)

            self.assertTrue(output.exists())
            self.assertTrue(report.exists())
            self.assertGreater(len(rows), 100)
            self.assertIn("Required Lab Coverage", report.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()


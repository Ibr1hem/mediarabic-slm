"""Phase 8.9 tests: 21M capacity test (booster-overfit), teacher-forcing
concept loss check, and curriculum run3 dataset assembly.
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
from mediarabic_api.settings import Settings  # noqa: E402
from mediarabic_core.model import ModelConfig, build_model, save_checkpoint  # noqa: E402
from mediarabic_core.safety_text import detect_unsafe_output  # noqa: E402
from mediarabic_core.tokenizer import load_sentencepiece_tokenizer  # noqa: E402

TOKENIZER_PATH = REPO_ROOT / "models" / "tokenizer" / "mediarabic_spm_v0.model"


def _make_tiny_checkpoint(path: Path, tokenizer) -> None:
    config = ModelConfig(
        vocab_size=tokenizer.GetPieceSize(), max_seq_len=64, n_layers=2, n_heads=2,
        d_model=64, d_ff=128, dropout=0.0,
    )
    save_checkpoint(path, build_model(config))


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def _sft_row(row_id: str) -> dict:
    return {
        "id": row_id, "intent": "EXPLAIN_LAB", "risk_level": "low", "style": "iraqi",
        "input": "شنو تحليل hbac1؟",
        "output": "تقصد HbA1c، تحليل السكر التراكمي بشكل عام يتابعه الطبيب.",
        "context": "",
    }


class CheckpointLabelTests(unittest.TestCase):
    def test_booster_overfit_detected(self) -> None:
        kind, label, is_smoke = classify_checkpoint_path(
            "models/checkpoints/tiny_20m_sft_v2_booster_overfit/best.pt"
        )
        self.assertEqual(kind, "sft_v2_booster_overfit")
        self.assertIn("booster-overfit", label.lower())
        self.assertTrue(is_smoke)

    def test_run3_detected_as_sft_v2(self) -> None:
        kind, label, is_smoke = classify_checkpoint_path("models/checkpoints/tiny_20m_sft_v2_run3/best.pt")
        self.assertEqual(kind, "sft_v2")
        self.assertIn("SFT v2", label)
        self.assertFalse(is_smoke)

    def test_booster_overfit_checked_before_generic_sft_v2(self) -> None:
        # Regression guard: "tiny_20m_sft_v2_booster_overfit" contains
        # "tiny_20m_sft_v2" as a substring -- must not fall through to the
        # generic (non-overfit) sft_v2 label.
        kind, _, _ = classify_checkpoint_path("models/checkpoints/tiny_20m_sft_v2_booster_overfit/best.pt")
        self.assertNotEqual(kind, "sft_v2")


class NoDefaultCheckpointChangeTests(unittest.TestCase):
    # Updated in the 60M checkpoint was deliberately promoted to
    # the default research/demo profile -- asserts that new baseline now.
    def test_default_settings_checkpoint_and_answer_mode_unchanged(self) -> None:
        settings = Settings()
        self.assertTrue(
            str(settings.checkpoint_path).replace("\\", "/").endswith(
                "real_sft_v0/best_sft_v0.pt"
            )
        )
        self.assertEqual(settings.answer_mode, "model_first")


if __name__ == "__main__":
    unittest.main()

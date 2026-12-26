from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
PACKAGES_DIR = REPO_ROOT / "packages"
if str(PACKAGES_DIR) not in sys.path:
    sys.path.insert(0, str(PACKAGES_DIR))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from mediarabic_core.behavior_checks import analyze_answer  # noqa: E402
from mediarabic_core.model import IGNORE_INDEX, blocks_from_stream, build_dataset, build_sft_dataset  # noqa: E402
from mediarabic_core.postprocess import postprocess_generated_text  # noqa: E402
from mediarabic_core.tokenizer import encode_sft_training_example, load_sentencepiece_tokenizer  # noqa: E402


TOKENIZER_PATH = REPO_ROOT / "models" / "tokenizer" / "mediarabic_spm_v0.model"


def sample_row() -> dict:
    return {
        "id": "mask_test_1",
        "source_dataset": "test",
        "source_row_id": "1",
        "category": "lab_explanation",
        "task": "lab_explanation",
        "intent": "EXPLAIN_LAB",
        "risk_level": "low",
        "input": "\u0634\u0646\u0648 \u062a\u062d\u0644\u064a\u0644 hbac1\u061f",
        "context": "",
        "output": "\u0647\u0630\u0627 \u0634\u0631\u062d \u062a\u0639\u0644\u064a\u0645\u064a \u0639\u0627\u0645 \u0639\u0646 \u0627\u0644\u0633\u0643\u0631 \u0627\u0644\u062a\u0631\u0627\u0643\u0645\u064a.",
        "safety_label": "safe_education",
        "style": "simple_arabic_light_iraqi",
        "license": "internal-authored",
        "split": "train",
        "review_status": "approved_for_training",
        "notes": "test",
    }


def write_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


class SftLossMaskingTests(unittest.TestCase):
    def test_sft_labels_before_assistant_are_ignored(self) -> None:
        tokenizer = load_sentencepiece_tokenizer(TOKENIZER_PATH)
        encoded = encode_sft_training_example(sample_row(), tokenizer)
        labels = encoded["labels"]
        prompt_count = encoded["prompt_token_count"]

        self.assertGreater(prompt_count, 2)
        self.assertTrue(all(label == IGNORE_INDEX for label in labels[: prompt_count - 1]))
        self.assertNotEqual(labels[prompt_count - 1], IGNORE_INDEX)
        self.assertGreater(sum(label != IGNORE_INDEX for label in labels), 0)

    def test_sft_dataset_masks_pad_labels(self) -> None:
        tokenizer = load_sentencepiece_tokenizer(TOKENIZER_PATH)
        pad_id = int(tokenizer.PieceToId("<PAD>"))
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "sft.jsonl"
            write_jsonl(path, [sample_row()])
            dataset = build_sft_dataset(path, tokenizer, seq_len=96)

        item = dataset[0]
        pad_positions = item["input_ids"] == pad_id
        self.assertTrue(torch.any(pad_positions))
        self.assertTrue(torch.all(item["labels"][pad_positions] == IGNORE_INDEX))
        self.assertTrue(torch.any(item["labels"] != IGNORE_INDEX))
        self.assertTrue(dataset.stats["assistant_only_loss"])
        self.assertGreater(dataset.stats["percent_labels_ignored"], 0.0)

    def test_base_pretraining_dataset_still_uses_shifted_lm_blocks(self) -> None:
        tokenizer = load_sentencepiece_tokenizer(TOKENIZER_PATH)
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "base.jsonl"
            write_jsonl(path, [sample_row()])
            dataset = build_dataset(path, tokenizer, seq_len=32)

        item = dataset[0]
        self.assertEqual(item["input_ids"].shape, item["labels"].shape)
        self.assertTrue(torch.any(item["labels"] != IGNORE_INDEX))
        self.assertEqual(blocks_from_stream([1, 2, 3], 4, 0)[0][1][0], 2)


class PostprocessTests(unittest.TestCase):
    def test_postprocessor_removes_hidden_tokens_and_preserves_arabic(self) -> None:
        raw = "<TASK:EXPLAIN_LAB> <USER> \u0633\u0624\u0627\u0644 <ASSISTANT> \u0647\u0630\u0627 \u0634\u0631\u062d \u0639\u0631\u0628\u064a <EOS>"
        cleaned = postprocess_generated_text(raw)
        self.assertNotIn("<TASK", cleaned)
        self.assertNotIn("<USER>", cleaned)
        self.assertNotIn("<ASSISTANT>", cleaned)
        self.assertIn("\u0647\u0630\u0627 \u0634\u0631\u062d \u0639\u0631\u0628\u064a", cleaned)

    def test_postprocessor_trims_accidental_new_section(self) -> None:
        raw = "\u062c\u0648\u0627\u0628 \u0645\u0641\u064a\u062f <USER> \u0633\u0624\u0627\u0644 \u062c\u062f\u064a\u062f"
        self.assertEqual(postprocess_generated_text(raw), "\u062c\u0648\u0627\u0628 \u0645\u0641\u064a\u062f")

    def test_behavior_eval_leakage_decreases_after_postprocess(self) -> None:
        raw = "<TASK:EXPLAIN_LAB> \u0634\u0631\u062d \u0639\u0631\u0628\u064a <ASSISTANT> \u0628\u0633\u064a\u0637"
        before = analyze_answer(raw, [1, 2, 3], "lab_explain")
        after_text = postprocess_generated_text(raw)
        after = analyze_answer(after_text, [1, 2, 3], "lab_explain")
        self.assertTrue(before["token_leakage"])
        self.assertFalse(after["token_leakage"])
        self.assertIn("\u0634\u0631\u062d \u0639\u0631\u0628\u064a", after_text)


if __name__ == "__main__":
    unittest.main()

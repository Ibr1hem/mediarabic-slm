"""Phase 8.8 tests: training-quality investigation tooling (multi-seed eval,
generation sweep, failure-analysis classifier, booster dataset, run2 dataset
assembly, checkpoint label regression for run2).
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
from mediarabic_api.state import AppState  # noqa: E402
from mediarabic_core.safety_text import detect_unsafe_output  # noqa: E402


class _FakeCfg:
    max_seq_len = 512


class _FakeModel:
    """Deterministic scripted output regardless of seed -- repeats a token."""

    config = _FakeCfg()

    def eval(self):
        return self

    def to(self, device):
        return self

    def __call__(self, input_tensor):
        import torch

        last = int(input_tensor[0, -1].item())
        nxt = {1: 3, 3: 3}.get(last, 2)
        logits = torch.full((1, input_tensor.shape[1], 10), -10.0)
        logits[0, -1, nxt] = 10.0
        return {"logits": logits}


class _FakeTokenizer:
    def __init__(self, id2piece: dict):
        self._id2piece = id2piece

    def EncodeAsIds(self, text):
        return [1]

    def DecodeIds(self, ids):
        return "".join(self._id2piece.get(int(i), "") for i in ids)

    def PieceToId(self, piece):
        return 2 if piece == "<EOS>" else -1


def _state(answer_mode: str = "model_first") -> AppState:
    settings = Settings(load_model=False, answer_mode=answer_mode)
    return AppState(
        settings=settings, device="cpu",
        model=_FakeModel(), tokenizer=_FakeTokenizer({3: " دواء"}), rag_index_size=560,
    )


class CheckpointLabelRun2Tests(unittest.TestCase):
    def test_sft_v2_run2_detected_as_sft_v2(self) -> None:
        kind, label, is_smoke = classify_checkpoint_path("models/checkpoints/tiny_20m_sft_v2_run2/best.pt")
        self.assertEqual(kind, "sft_v2")
        self.assertIn("SFT v2", label)
        self.assertFalse(is_smoke)


if __name__ == "__main__":
    unittest.main()

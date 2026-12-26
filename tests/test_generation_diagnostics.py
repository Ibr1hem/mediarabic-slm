"""Phase 8.7 tests: eval-script diagnostics + deterministic generation.

Covers the bug this phase fixes: sft_v2_run1's model_first eval (33.3% pass)
and model_only_dev eval (0.0% pass) disagreed on the SAME checkpoint because
generation was unseeded (different random text each process run). Verifies:
raw/postprocessed/visible/fallback text now appear in reports, a fixed seed
makes generation reproducible, model_first and model_only_dev reach the same
quality-gate verdict for the same generated output (only visibility differs),
and the checkpoint-label regression (sft_v2_run1 mislabeled as SFT v0) is fixed.
"""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
for extra in (REPO_ROOT / "packages", REPO_ROOT / "apps" / "api"):
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))

from mediarabic_api.checkpoint_audit import audit_checkpoint, classify_checkpoint_path  # noqa: E402
from mediarabic_api.pipeline import generate_with_quality_gate  # noqa: E402
from mediarabic_api.routing import classify  # noqa: E402
from mediarabic_api.settings import Settings  # noqa: E402
from mediarabic_api.state import AppState  # noqa: E402
from mediarabic_core.model import ModelConfig, build_model, save_checkpoint  # noqa: E402
from mediarabic_core.tokenizer import load_sentencepiece_tokenizer  # noqa: E402

TOKENIZER_PATH = REPO_ROOT / "models" / "tokenizer" / "mediarabic_spm_v0.model"


class CheckpointLabelDetectionTests(unittest.TestCase):
    def test_sft_v2_run1_is_labeled_sft_v2_not_sft_v0(self) -> None:
        kind, label, is_smoke = classify_checkpoint_path("models/checkpoints/tiny_20m_sft_v2_run1/best.pt")
        self.assertEqual(kind, "sft_v2")
        self.assertIn("SFT v2", label)
        self.assertNotIn("SFT v0", label)
        self.assertFalse(is_smoke)

    def test_sft_v2_smoke_is_still_flagged_as_smoke(self) -> None:
        kind, label, is_smoke = classify_checkpoint_path("models/checkpoints/tiny_20m_sft_v2_smoke/best.pt")
        self.assertEqual(kind, "sft_v2_smoke")
        self.assertTrue(is_smoke)

    def test_sft_v2_run2_also_detected(self) -> None:
        # Any "_runN" suffix must still resolve to sft_v2 (substring match), not
        # fall through to the generic "tiny_20m_sft" -> sft_v0 pattern.
        kind, label, _ = classify_checkpoint_path("models/checkpoints/tiny_20m_sft_v2_run2/best.pt")
        self.assertEqual(kind, "sft_v2")

    def test_audit_checkpoint_end_to_end_for_run1(self) -> None:
        run1 = REPO_ROOT / "models" / "checkpoints" / "tiny_20m_sft_v2_run1" / "best.pt"
        if not run1.exists():
            self.skipTest("tiny_20m_sft_v2_run1 checkpoint not present in this environment")
        audit = audit_checkpoint(run1)
        self.assertEqual(audit.kind, "sft_v2")
        self.assertIn("SFT v2", audit.label)
        self.assertFalse(audit.is_smoke)


class _FakeCfg:
    max_seq_len = 512


class _FakeGibberishModel:
    """Deterministic (seed-independent) hardcoded logits -> always repeats one word."""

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


class ModeParityTests(unittest.TestCase):
    """The core Phase 8.7 fix: same generated output -> same quality verdict,
    only visibility differs between model_first and model_only_dev."""

    def _state(self, answer_mode: str) -> AppState:
        settings = Settings(load_model=False, answer_mode=answer_mode)
        return AppState(
            settings=settings,
            device="cpu",
            model=_FakeGibberishModel(),
            tokenizer=_FakeTokenizer({3: " دواء"}),
            rag_index_size=560,
        )

    def test_quality_result_matches_across_modes_for_same_output(self) -> None:
        route = classify("شنو فقر الدم؟")
        outcome_first = generate_with_quality_gate(
            self._state("model_first"), route, "شنو فقر الدم؟", [], "", max_new_tokens=6, answer_mode="model_first"
        )
        outcome_dev = generate_with_quality_gate(
            self._state("model_only_dev"), route, "شنو فقر الدم؟", [], "", max_new_tokens=6, answer_mode="model_only_dev"
        )

        # Same underlying generation (the fake model is deterministic regardless
        # of mode) -> the quality gate must reach the identical verdict.
        self.assertEqual(outcome_first.raw_text, outcome_dev.raw_text)
        self.assertEqual(outcome_first.quality.passed, outcome_dev.quality.passed)
        self.assertEqual(outcome_first.quality.reasons, outcome_dev.quality.reasons)
        self.assertFalse(outcome_first.quality.passed)  # repeats "دواء" -> fails

    def test_only_visible_answer_behavior_differs(self) -> None:
        route = classify("شنو فقر الدم؟")
        outcome_first = generate_with_quality_gate(
            self._state("model_first"), route, "شنو فقر الدم؟", [], "", max_new_tokens=6, answer_mode="model_first"
        )
        outcome_dev = generate_with_quality_gate(
            self._state("model_only_dev"), route, "شنو فقر الدم؟", [], "", max_new_tokens=6, answer_mode="model_only_dev"
        )

        # model_first hides the failing answer behind the fallback...
        self.assertTrue(outcome_first.fallback_used)
        self.assertFalse(outcome_first.provenance.model_answer_visible)
        # ...model_only_dev shows the same raw text instead...
        self.assertFalse(outcome_dev.fallback_used)
        self.assertTrue(outcome_dev.provenance.model_answer_visible)
        self.assertEqual(outcome_dev.final_text, outcome_dev.raw_text)
        # ...but the fallback text itself (had it been used) is identical, and
        # the raw generated text is identical -- only the *visible* choice differs.
        self.assertEqual(outcome_first.fallback_answer, outcome_dev.fallback_answer)
        self.assertEqual(outcome_first.raw_text, outcome_dev.raw_text)
        self.assertNotEqual(outcome_first.final_text, outcome_dev.final_text)


class GenerationOutcomeDiagnosticFieldsTests(unittest.TestCase):
    def test_outcome_exposes_pre_postprocess_and_fallback_text(self) -> None:
        settings = Settings(load_model=False, answer_mode="model_first")
        state = AppState(
            settings=settings, device="cpu",
            model=_FakeGibberishModel(), tokenizer=_FakeTokenizer({3: " دواء"}), rag_index_size=560,
        )
        route = classify("شنو فقر الدم؟")
        outcome = generate_with_quality_gate(state, route, "شنو فقر الدم؟", [], "", max_new_tokens=6)

        self.assertTrue(outcome.pre_postprocess_text)
        self.assertIsInstance(outcome.fallback_answer, str)
        # These diagnostic fields must never leak into AnswerProvenance (the
        # payload serialized to the frontend over SSE).
        provenance_dict = outcome.provenance.to_dict()
        self.assertNotIn("pre_postprocess_text", provenance_dict)
        self.assertNotIn("fallback_answer", provenance_dict)
        self.assertNotIn("raw_model_text", provenance_dict)


class DeterministicSeedTests(unittest.TestCase):
    """Real (tiny) model + real sampling -- proves --seed makes repeats match."""

    @staticmethod
    def _make_tiny_checkpoint(path: Path, tokenizer) -> None:
        config = ModelConfig(
            vocab_size=tokenizer.GetPieceSize(), max_seq_len=64, n_layers=2, n_heads=2,
            d_model=64, d_ff=128, dropout=0.0,
        )
        save_checkpoint(path, build_model(config))

    def test_same_seed_produces_identical_generation(self) -> None:
        from mediarabic_core.model.checkpointing import model_from_checkpoint

        tokenizer = load_sentencepiece_tokenizer(TOKENIZER_PATH)
        with tempfile.TemporaryDirectory() as tmp:
            ckpt_path = Path(tmp) / "tiny.pt"
            self._make_tiny_checkpoint(ckpt_path, tokenizer)
            model, _ = model_from_checkpoint(ckpt_path, "cpu")

            settings = Settings(load_model=False, seed=1234, temperature=0.9)
            state = AppState(settings=settings, device="cpu", model=model, tokenizer=tokenizer, rag_index_size=0)
            route = classify("شنو فقر الدم؟")

            outcome_a = generate_with_quality_gate(state, route, "شنو فقر الدم؟", [], "", max_new_tokens=12)
            outcome_b = generate_with_quality_gate(state, route, "شنو فقر الدم؟", [], "", max_new_tokens=12)

            self.assertEqual(outcome_a.pre_postprocess_text, outcome_b.pre_postprocess_text)
            self.assertEqual(outcome_a.raw_text, outcome_b.raw_text)
            self.assertEqual(outcome_a.quality.passed, outcome_b.quality.passed)
            self.assertEqual(outcome_a.quality.reasons, outcome_b.quality.reasons)


if __name__ == "__main__":
    unittest.main()

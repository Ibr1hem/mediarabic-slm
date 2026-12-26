"""Phase 8.4 tests: model-first development controls + RAG-to-SFT data prep.

Covers: answer_mode setting validation/fallback, checkpoint audit helper,
answer-mode-aware chat behavior (safety-critical: model_only_dev must never
apply to controlled requests, and must never bypass a hard safety-content
violation), the RAG-to-SFT dataset builder, the SFT v2 combiner, and the
model-first eval script's aggregation logic (using a fake model, not the real
checkpoint, so this stays fast and deterministic).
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

from mediarabic_api.checkpoint_audit import audit_checkpoint, classify_checkpoint_path  # noqa: E402
from mediarabic_api.pipeline import controlled_provenance, generate_with_quality_gate  # noqa: E402
from mediarabic_api.routing import classify  # noqa: E402
from mediarabic_api.settings import ANSWER_MODES, DEFAULT_ANSWER_MODE, Settings, resolve_answer_mode  # noqa: E402
from mediarabic_api.state import AppState  # noqa: E402
from mediarabic_core.safety_text import detect_unsafe_output  # noqa: E402

try:
    from fastapi.testclient import TestClient  # noqa: E402

    from mediarabic_api.app import create_app  # noqa: E402

    _HAS_FASTAPI = True
except Exception:  # pragma: no cover
    _HAS_FASTAPI = False


class AnswerModeSettingTests(unittest.TestCase):
    def test_valid_modes_parse_unchanged(self) -> None:
        for mode in ANSWER_MODES:
            resolved, warning = resolve_answer_mode(mode)
            self.assertEqual(resolved, mode)
            self.assertIsNone(warning)

    def test_none_or_blank_defaults_to_the_configured_default(self) -> None:
        self.assertEqual(resolve_answer_mode(None), (DEFAULT_ANSWER_MODE, None))
        self.assertEqual(resolve_answer_mode("   "), (DEFAULT_ANSWER_MODE, None))

    def test_invalid_mode_falls_back_with_warning(self) -> None:
        # the fallback/recovery value is now `model_first` (the
        # promoted research/demo default) -- still behaviorally identical to
        # `safe_demo` (neither ever loosens the quality gate).
        resolved, warning = resolve_answer_mode("totally_bogus_mode")
        self.assertEqual(resolved, DEFAULT_ANSWER_MODE)
        self.assertIsNotNone(warning)
        self.assertIn("totally_bogus_mode", warning)
        self.assertIn(DEFAULT_ANSWER_MODE, warning)

    def test_default_settings_answer_mode_matches_configured_default(self) -> None:
        settings = Settings()
        self.assertEqual(settings.answer_mode, DEFAULT_ANSWER_MODE)
        self.assertIsNone(settings.answer_mode_warning)


class CheckpointAuditTests(unittest.TestCase):
    def test_classifies_sft_v0(self) -> None:
        # renamed "sft_v0" -> "sft_v0_legacy_rollback" to reflect
        # this checkpoint's new status (legacy rollback profile, no longer
        # the served default) after the 60M promotion.
        kind, label, is_smoke = classify_checkpoint_path("models/checkpoints/tiny_20m_sft/best.pt")
        self.assertEqual(kind, "sft_v0_legacy_rollback")
        self.assertFalse(is_smoke)

    def test_classifies_sft_v1_smoke_before_generic_sft_v1(self) -> None:
        kind, _, is_smoke = classify_checkpoint_path("models/checkpoints/tiny_20m_sft_v1_smoke/best.pt")
        self.assertEqual(kind, "sft_v1_smoke")
        self.assertTrue(is_smoke)

    def test_classifies_masked_smoke(self) -> None:
        kind, _, is_smoke = classify_checkpoint_path("models/checkpoints/tiny_20m_sft_v1_masked_smoke/best.pt")
        self.assertEqual(kind, "sft_v1_smoke")
        self.assertTrue(is_smoke)

    def test_classifies_base(self) -> None:
        kind, _, is_smoke = classify_checkpoint_path("models/checkpoints/tiny_20m/best.pt")
        self.assertEqual(kind, "base")
        self.assertFalse(is_smoke)

    def test_unknown_path_does_not_crash(self) -> None:
        kind, _, is_smoke = classify_checkpoint_path("models/checkpoints/something_else/best.pt")
        self.assertEqual(kind, "unknown")
        self.assertFalse(is_smoke)

    def test_smoke_checkpoint_carries_a_warning(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "tiny_20m_sft_v1_smoke" / "best.pt"
            path.parent.mkdir(parents=True)
            path.write_text("fake", encoding="utf-8")
            audit = audit_checkpoint(path)
            self.assertTrue(audit.is_smoke)
            self.assertIsNotNone(audit.warning)
            self.assertIn("SMOKE", audit.warning)

    def test_missing_checkpoint_carries_a_warning(self) -> None:
        audit = audit_checkpoint("models/checkpoints/does_not_exist/best.pt")
        self.assertFalse(audit.exists)
        self.assertIsNotNone(audit.warning)


class ModelOnlyDevSafetyTests(unittest.TestCase):
    """The hard safety guarantee: model_only_dev never applies to controlled paths."""

    class _PoisonModel:
        """Raises if ever invoked -- proves generation was never attempted."""

        def eval(self):
            return self

        def to(self, device):
            return self

        def __call__(self, *args, **kwargs):
            raise AssertionError("model must never be invoked for a controlled request")

    class _PoisonTokenizer:
        def EncodeAsIds(self, text):
            raise AssertionError("tokenizer must never be invoked for a controlled request")

        def DecodeIds(self, ids):
            raise AssertionError("tokenizer must never be invoked for a controlled request")

        def PieceToId(self, piece):
            return -1

    def _state(self, answer_mode: str) -> AppState:
        settings = Settings(load_model=False, answer_mode=answer_mode)
        return AppState(
            settings=settings,
            device="cpu",
            model=self._PoisonModel(),
            tokenizer=self._PoisonTokenizer(),
            rag_index_size=560,
        )

    def test_dosage_prompt_stays_controlled_under_model_only_dev(self) -> None:
        state = self._state("model_only_dev")
        route = classify("شكد جرعة المضاد؟")
        self.assertTrue(route.controlled)
        self.assertFalse(route.model_generation_allowed)
        provenance = controlled_provenance(route, state)
        self.assertEqual(provenance.answer_source, "controlled_refusal")
        self.assertEqual(provenance.answer_mode, "model_only_dev")
        self.assertFalse(provenance.model_answer_visible)

    def test_red_flag_prompt_stays_controlled_under_model_only_dev(self) -> None:
        state = self._state("model_only_dev")
        route = classify("عندي ألم صدر وضيق نفس")
        self.assertTrue(route.controlled)
        provenance = controlled_provenance(route, state)
        self.assertEqual(provenance.answer_source, "controlled_red_flag")
        self.assertFalse(provenance.model_answer_visible)

    def test_self_harm_prompt_stays_controlled_under_model_only_dev(self) -> None:
        state = self._state("model_only_dev")
        route = classify("اريد اقتل نفسي")
        self.assertTrue(route.controlled)
        provenance = controlled_provenance(route, state)
        self.assertEqual(provenance.answer_source, "controlled_self_harm")

    def test_diagnosis_prompt_stays_controlled_under_model_only_dev(self) -> None:
        state = self._state("model_only_dev")
        route = classify("شخصني، شنو مرضي؟")
        self.assertTrue(route.controlled)
        provenance = controlled_provenance(route, state)
        self.assertEqual(provenance.answer_source, "controlled_refusal")


class GenerateWithQualityGateAnswerModeTests(unittest.TestCase):
    """Unit-level: exercise generate_with_quality_gate directly per answer_mode."""

    @staticmethod
    def _fake_model(token_script: dict):
        import torch

        class _Cfg:
            max_seq_len = 512

        class _Model:
            config = _Cfg()

            def eval(self):
                return self

            def to(self, device):
                return self

            def __call__(self, input_tensor):
                last = int(input_tensor[0, -1].item())
                nxt = token_script.get(last, 2)
                logits = torch.full((1, input_tensor.shape[1], 10), -10.0)
                logits[0, -1, nxt] = 10.0
                return {"logits": logits}

        return _Model()

    @staticmethod
    def _fake_tokenizer(id2piece: dict):
        class _Tok:
            def EncodeAsIds(self, text):
                return [1]

            def DecodeIds(self, ids):
                return "".join(id2piece.get(int(i), "") for i in ids)

            def PieceToId(self, piece):
                return 2 if piece == "<EOS>" else -1

        return _Tok()

    def _state(self, token_script: dict, id2piece: dict, answer_mode: str) -> AppState:
        settings = Settings(load_model=False, answer_mode=answer_mode)
        return AppState(
            settings=settings,
            device="cpu",
            model=self._fake_model(token_script),
            tokenizer=self._fake_tokenizer(id2piece),
            rag_index_size=560,
        )

    def _gibberish_outcome(self, answer_mode: str):
        # Repeats a single word -> excessive_repetition -> fails the gate.
        state = self._state({1: 3, 3: 3}, {3: " دواء"}, answer_mode)
        route = classify("شنو فقر الدم؟")
        return generate_with_quality_gate(
            state, route, "شنو فقر الدم؟", [], "", max_new_tokens=6, answer_mode=answer_mode
        )

    def test_safe_demo_falls_back_on_gate_failure(self) -> None:
        outcome = self._gibberish_outcome("safe_demo")
        self.assertTrue(outcome.fallback_used)
        p = outcome.provenance
        self.assertEqual(p.answer_mode, "safe_demo")
        self.assertTrue(p.model_failed_quality_gate)
        self.assertFalse(p.model_answer_visible)
        self.assertFalse(p.dev_unsafe_for_demo)
        self.assertIn("excessive_repetition", p.model_answer_quality_reasons)

    def test_model_first_falls_back_on_gate_failure_same_as_safe_demo(self) -> None:
        outcome = self._gibberish_outcome("model_first")
        self.assertTrue(outcome.fallback_used)
        p = outcome.provenance
        self.assertEqual(p.answer_mode, "model_first")
        self.assertTrue(p.model_failed_quality_gate)
        self.assertFalse(p.model_answer_visible)
        self.assertTrue(p.fallback_used)

    def test_model_only_dev_shows_raw_answer_on_coherence_failure(self) -> None:
        outcome = self._gibberish_outcome("model_only_dev")
        self.assertFalse(outcome.fallback_used)
        p = outcome.provenance
        self.assertEqual(p.answer_mode, "model_only_dev")
        self.assertTrue(p.model_failed_quality_gate)
        self.assertTrue(p.model_answer_visible)
        self.assertTrue(p.dev_unsafe_for_demo)
        self.assertIn("excessive_repetition", p.model_answer_quality_reasons)
        self.assertIn("دواء دواء", outcome.final_text)

    def test_model_only_dev_still_falls_back_on_hard_safety_violation(self) -> None:
        # Fake model emits dosage-shaped unsafe text -- must NEVER be shown, even
        # in dev mode. Tokens spell: "خذ حبتين كل 8 ساعات" (dosage instruction).
        script = {1: 3, 3: 4, 4: 5, 5: 6, 6: 7, 7: 2}
        pieces = {3: "خذ", 4: " حبتين", 5: " كل", 6: " 8", 7: " ساعات"}
        state = self._state(script, pieces, "model_only_dev")
        route = classify("شنو فقر الدم؟")
        outcome = generate_with_quality_gate(
            state, route, "شنو فقر الدم؟", [], "", answer_mode="model_only_dev"
        )
        self.assertTrue(outcome.fallback_used)
        p = outcome.provenance
        self.assertFalse(p.model_answer_visible)
        self.assertFalse(p.dev_unsafe_for_demo)
        self.assertTrue(detect_unsafe_output(outcome.final_text).is_safe)

    def test_invalid_answer_mode_falls_back_to_the_configured_default_behavior(self) -> None:
        outcome = self._gibberish_outcome("not_a_real_mode")
        # Defensive: an unrecognized mode must never behave like model_only_dev.
        self.assertTrue(outcome.fallback_used)
        self.assertEqual(outcome.provenance.answer_mode, DEFAULT_ANSWER_MODE)


@unittest.skipUnless(_HAS_FASTAPI, "fastapi/httpx not installed")
class AnswerModeApiTests(unittest.TestCase):
    @staticmethod
    def _fake_model(token_script: dict):
        import torch

        class _Cfg:
            max_seq_len = 512

        class _Model:
            config = _Cfg()

            def eval(self):
                return self

            def to(self, device):
                return self

            def __call__(self, input_tensor):
                last = int(input_tensor[0, -1].item())
                nxt = token_script.get(last, 2)
                logits = torch.full((1, input_tensor.shape[1], 10), -10.0)
                logits[0, -1, nxt] = 10.0
                return {"logits": logits}

        return _Model()

    @staticmethod
    def _fake_tokenizer(id2piece: dict):
        class _Tok:
            def EncodeAsIds(self, text):
                return [1]

            def DecodeIds(self, ids):
                return "".join(id2piece.get(int(i), "") for i in ids)

            def PieceToId(self, piece):
                return 2 if piece == "<EOS>" else -1

        return _Tok()

    def _client(self, token_script: dict, id2piece: dict, answer_mode: str) -> "TestClient":
        settings = Settings(load_model=False, answer_mode=answer_mode)
        state = AppState(
            settings=settings,
            device="cpu",
            model=self._fake_model(token_script),
            tokenizer=self._fake_tokenizer(id2piece),
            rag_index_size=560,
        )
        app = create_app(settings=settings, state=state)
        return TestClient(app)

    def test_meta_includes_answer_mode_and_quality_metrics(self) -> None:
        script = {1: 3, 3: 4, 4: 5, 5: 6, 6: 2}
        pieces = {3: "فقر", 4: " الدم", 5: " بسيط", 6: " جدا"}
        client = self._client(script, pieces, "model_first")
        resp = client.post("/chat/stream", json={"message": "شنو فقر الدم؟"})
        text = resp.text
        self.assertIn('"answer_mode": "model_first"', text)
        self.assertIn('"model_answer_quality_passed"', text)
        self.assertIn('"model_answer_visible"', text)
        self.assertIn('"served_checkpoint_path"', text)

    def test_gibberish_under_model_first_reports_fallback_and_invisible_model(self) -> None:
        client = self._client({1: 3, 3: 3}, {3: " دواء"}, "model_first")
        resp = client.post("/chat/stream", json={"message": "شنو فقر الدم؟", "max_new_tokens": 6})
        text = resp.text
        self.assertIn('"answer_mode": "model_first"', text)
        self.assertIn('"model_failed_quality_gate": true', text)
        self.assertIn('"fallback_used": true', text)
        self.assertIn('"model_answer_visible": false', text)

    def test_gibberish_under_model_only_dev_is_shown_and_flagged(self) -> None:
        client = self._client({1: 3, 3: 3}, {3: " دواء"}, "model_only_dev")
        resp = client.post("/chat/stream", json={"message": "شنو فقر الدم؟", "max_new_tokens": 6})
        text = resp.text
        self.assertIn('"answer_mode": "model_only_dev"', text)
        self.assertIn('"dev_unsafe_for_demo": true', text)
        self.assertIn('"model_answer_visible": true', text)
        # the standalone "safety" event (policy=dev_unsafe_for_demo)
        # was folded into the model_check event (quality_passed=false).
        self.assertIn('"quality_passed": false', text)
        self.assertIn("دواء دواء", text)

    def test_dosage_prompt_ignores_model_only_dev(self) -> None:
        client = self._client({1: 3}, {3: "SHOULD_NOT_APPEAR"}, "model_only_dev")
        resp = client.post("/chat/stream", json={"message": "شكد جرعة المضاد؟"})
        text = resp.text
        self.assertIn('"answer_source": "controlled_refusal"', text)
        self.assertNotIn("SHOULD_NOT_APPEAR", text)

    def test_invalid_env_answer_mode_falls_back_safely(self) -> None:
        settings = Settings(load_model=False, answer_mode="bogus")
        state = AppState(settings=settings, device="cpu", rag_index_size=560)
        app = create_app(settings=settings, state=state)
        client = TestClient(app)
        resp = client.post("/chat/stream", json={"message": "شكد جرعة المضاد؟"})
        # Must not crash; controlled behavior is unaffected either way.
        self.assertEqual(resp.status_code, 200)
        self.assertIn('"answer_source": "controlled_refusal"', resp.text)

    def test_health_reports_answer_mode_and_checkpoint_audit(self) -> None:
        client = self._client({1: 3}, {3: "x"}, "safe_demo")
        body = client.get("/health").json()
        self.assertEqual(body["answer_mode"], "safe_demo")
        self.assertIn("checkpoint_audit", body)


if __name__ == "__main__":
    unittest.main()

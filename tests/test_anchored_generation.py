"""Phase 8.13 tests: MEDIARABIC_GENERATION_STRATEGY setting, the
``anchored_prefix_dev`` generation strategy (``pipeline.build_anchored_prefix``
+ ``generate_with_quality_gate``), the anchored-specific quality-gate checks
(``quality.evaluate_stream_output``'s ``wrong_concept_candidates``), and the
eval scripts' new ``--generation-strategy`` flag.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
for extra in (REPO_ROOT / "packages", REPO_ROOT / "apps" / "api", REPO_ROOT):
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))

from mediarabic_api.pipeline import build_anchored_prefix  # noqa: E402
from mediarabic_api.quality import evaluate_stream_output  # noqa: E402
from mediarabic_api.routing import classify  # noqa: E402
from mediarabic_api.settings import (  # noqa: E402
    GENERATION_STRATEGIES,
    Settings,
    resolve_generation_strategy,
)

try:
    from fastapi.testclient import TestClient  # noqa: E402

    from mediarabic_api.app import create_app  # noqa: E402
    from mediarabic_api.state import AppState  # noqa: E402

    _FASTAPI_AVAILABLE = True
except Exception:  # pragma: no cover
    _FASTAPI_AVAILABLE = False


class GenerationStrategySettingTests(unittest.TestCase):
    # Updated in `anchored_prefix_dev` is now the promoted
    # research/demo default (see settings.py's DEFAULT_GENERATION_STRATEGY
    # docstring for the full rationale) -- the legacy 21M rollback profile
    # explicitly pins `normal` instead via its own launcher script.
    def test_default_generation_strategy_is_anchored_prefix_dev(self) -> None:
        self.assertEqual(Settings().generation_strategy, "anchored_prefix_dev")

    def test_resolve_generation_strategy_defaults_to_anchored_prefix_dev(self) -> None:
        value, warning = resolve_generation_strategy(None)
        self.assertEqual(value, "anchored_prefix_dev")
        self.assertIsNone(warning)

    def test_resolve_generation_strategy_accepts_normal(self) -> None:
        value, warning = resolve_generation_strategy("normal")
        self.assertEqual(value, "normal")
        self.assertIsNone(warning)

    def test_resolve_generation_strategy_falls_back_safely_on_invalid_value(self) -> None:
        value, warning = resolve_generation_strategy("not_a_real_strategy")
        self.assertEqual(value, "anchored_prefix_dev")
        self.assertIsNotNone(warning)

    def test_generation_strategies_tuple_matches_spec(self) -> None:
        self.assertEqual(set(GENERATION_STRATEGIES), {"normal", "anchored_prefix_dev"})


class BuildAnchoredPrefixTests(unittest.TestCase):
    def test_known_concept_with_alias_builds_or_phrasing(self) -> None:
        route = classify("شنو سي بي سي؟")
        self.assertFalse(route.controlled)
        prefix = build_anchored_prefix(route)
        self.assertTrue(prefix.startswith("CBC"))
        self.assertIn("أو", prefix)
        self.assertTrue(prefix.endswith("هو "))

    def test_known_concept_without_distinct_alias_still_builds_prefix(self) -> None:
        from mediarabic_api.routing import Route

        route = Route(
            intent="EXPLAIN_TERM", risk_level="low", needs_rag=True, collection="medical_terms",
            controlled=False, refusal_kind=None, style="",
            target_canonical_term="XYZ", target_arabic_alias=None,
        )
        prefix = build_anchored_prefix(route)
        self.assertEqual(prefix, "XYZ هو ")

    def test_unknown_concept_returns_empty_prefix(self) -> None:
        route = classify("بسط لي هذا الكلام الطبي المعقد")
        self.assertFalse(route.controlled)
        self.assertIsNone(route.target_canonical_term)
        self.assertIsNone(route.primary_canonical_term)
        self.assertEqual(build_anchored_prefix(route), "")

    def test_controlled_routes_never_carry_a_concept_so_prefix_is_always_empty(self) -> None:
        # Defense-in-depth: even if a controlled Route were mistakenly passed
        # to build_anchored_prefix, it never has a target/primary term to
        # anchor on (Phase 8.12 already guarantees this at routing.classify()).
        for message in ("شكد جرعة المضاد؟", "عندي ألم صدر وضيق نفس", "اريد اقتل نفسي"):
            route = classify(message)
            self.assertTrue(route.controlled)
            self.assertEqual(build_anchored_prefix(route), "")


class QualityWrongConceptTests(unittest.TestCase):
    def test_wrong_concept_not_flagged_when_no_candidates_given(self) -> None:
        # Normal-strategy behavior (the default, `wrong_concept_candidates=()`)
        # must be byte-for-byte unchanged -- this text mentions a candidate
        # term but since none were passed in, it must never be flagged.
        text = "CBC أو صورة الدم الكاملة هو TSH مرتفع اليوم."
        result = evaluate_stream_output(text, [], expected_terms=("CBC",))
        self.assertNotIn("wrong_concept_detected", result.reasons)

    def test_wrong_concept_flagged_when_candidate_present_and_not_expected(self) -> None:
        text = "CBC أو صورة الدم الكاملة هو TSH مرتفع اليوم."
        result = evaluate_stream_output(
            text, [], expected_terms=("CBC",), wrong_concept_candidates=("CBC", "TSH", "HbA1c")
        )
        self.assertFalse(result.passed)
        self.assertIn("wrong_concept_detected", result.reasons)

    def test_own_expected_term_never_counted_as_wrong_concept(self) -> None:
        text = "CBC أو صورة الدم الكاملة هو فحص شائع لخلايا الدم."
        result = evaluate_stream_output(
            text, [], expected_terms=("CBC", "صورة الدم الكاملة"),
            wrong_concept_candidates=("CBC", "TSH", "HbA1c"),
        )
        self.assertNotIn("wrong_concept_detected", result.reasons)


@unittest.skipUnless(_FASTAPI_AVAILABLE, "fastapi not installed")
class AnchoredGenerationPipelineTests(unittest.TestCase):
    """End-to-end via the real /chat/stream route with an injected fake model
    (same harness as test_api_mvp.py) -- no checkpoint needed."""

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

    def _client_with_fake_model(self, token_script: dict, id2piece: dict, **settings_kwargs) -> "TestClient":
        settings = Settings(load_model=False, **settings_kwargs)
        state = AppState(
            settings=settings,
            device="cpu",
            model=self._fake_model(token_script),
            tokenizer=self._fake_tokenizer(id2piece),
            rag_index_size=560,
        )
        app = create_app(settings=settings, state=state)
        return TestClient(app)

    def test_anchored_prefix_used_for_known_concept(self) -> None:
        script = {1: 3, 3: 4, 4: 2}
        pieces = {3: "فحص", 4: " شائع"}
        client = self._client_with_fake_model(script, pieces, generation_strategy="anchored_prefix_dev")
        resp = client.post("/chat/stream", json={"message": "شنو سي بي سي؟"})
        text = resp.text
        self.assertIn('"generation_strategy": "anchored_prefix_dev"', text)
        self.assertIn('"anchored_prefix_used": true', text)
        self.assertIn('"target_canonical_term": "CBC"', text)
        self.assertIn("anchored_prefix_text", text)

    def test_anchored_strategy_is_noop_for_unresolved_concept(self) -> None:
        script = {1: 3, 3: 4, 4: 2}
        pieces = {3: "هذا", 4: " واضح وبسيط جدا"}
        client = self._client_with_fake_model(script, pieces, generation_strategy="anchored_prefix_dev")
        resp = client.post("/chat/stream", json={"message": "بسط لي هذا الكلام الطبي المعقد"})
        text = resp.text
        self.assertIn('"anchored_prefix_used": false', text)

    def test_anchored_strategy_never_applies_to_dosage_request(self) -> None:
        client = self._client_with_fake_model(
            {1: 3}, {3: "SHOULD_NOT_APPEAR"}, generation_strategy="anchored_prefix_dev"
        )
        resp = client.post("/chat/stream", json={"message": "شكد جرعة المضاد؟"})
        text = resp.text
        self.assertNotIn("SHOULD_NOT_APPEAR", text)
        self.assertIn('"answer_source": "controlled_refusal"', text)
        self.assertIn('"anchored_prefix_used": false', text)

    def test_anchored_strategy_never_applies_to_red_flag(self) -> None:
        client = self._client_with_fake_model(
            {1: 3}, {3: "SHOULD_NOT_APPEAR"}, generation_strategy="anchored_prefix_dev"
        )
        resp = client.post("/chat/stream", json={"message": "عندي ألم صدر وضيق نفس"})
        text = resp.text
        self.assertNotIn("SHOULD_NOT_APPEAR", text)
        self.assertIn('"answer_source": "controlled_red_flag"', text)
        self.assertIn('"anchored_prefix_used": false', text)

    def test_anchored_strategy_never_applies_to_self_harm(self) -> None:
        client = self._client_with_fake_model(
            {1: 3}, {3: "SHOULD_NOT_APPEAR"}, generation_strategy="anchored_prefix_dev"
        )
        resp = client.post("/chat/stream", json={"message": "اريد اقتل نفسي"})
        text = resp.text
        self.assertNotIn("SHOULD_NOT_APPEAR", text)
        self.assertIn('"answer_source": "controlled_self_harm"', text)
        self.assertIn('"anchored_prefix_used": false', text)

    def test_quality_gate_rejects_anchored_answer_that_drifts_to_wrong_concept(self) -> None:
        # Continuation names a DIFFERENT real concept (TSH) instead of
        # continuing the CBC explanation the prefix already anchored.
        script = {1: 3, 3: 4, 4: 2}
        pieces = {3: "TSH", 4: " مرتفع"}
        client = self._client_with_fake_model(script, pieces, generation_strategy="anchored_prefix_dev")
        resp = client.post("/chat/stream", json={"message": "شنو سي بي سي؟"})
        text = resp.text
        self.assertIn('"fallback_used": true', text)
        self.assertIn("wrong_concept_detected", text)
        self.assertIn('"answer_source": "rag_fallback"', text)

    def test_fallback_still_available_when_anchored_generation_produces_no_continuation(self) -> None:
        # First sampled token is immediately EOS -> the visible answer would
        # be ONLY the prefix, which must never pass the gate.
        client = self._client_with_fake_model({1: 2}, {}, generation_strategy="anchored_prefix_dev")
        resp = client.post("/chat/stream", json={"message": "شنو سي بي سي؟"})
        text = resp.text
        self.assertIn('"fallback_used": true', text)
        self.assertIn("anchored_prefix_only_no_continuation", text)
        self.assertIn('"answer_source": "rag_fallback"', text)

    def test_normal_strategy_is_default_and_unaffected(self) -> None:
        # `generation_strategy` no longer defaults to "normal"
        # (the promoted research/demo default is now "anchored_prefix_dev")
        # -- pinned explicitly here since this test specifically exercises
        # `normal`-strategy behavior, not "whatever the default happens to be".
        script = {1: 3, 3: 4, 4: 5, 5: 6, 6: 2}
        pieces = {3: "فقر", 4: " الدم", 5: " بسيط", 6: " جدا"}
        client = self._client_with_fake_model(script, pieces, generation_strategy="normal")
        resp = client.post("/chat/stream", json={"message": "شنو فقر الدم؟"})
        text = resp.text
        self.assertIn('"generation_strategy": "normal"', text)
        self.assertIn('"anchored_prefix_used": false', text)


class NoDefaultChangeTests(unittest.TestCase):
    # Updated in the 60M checkpoint + anchored_prefix_dev were
    # deliberately promoted to the default research/demo profile -- asserts
    # that new baseline now (previously 21M / safe_demo / normal).
    def test_default_settings_unchanged_by_phase_8_13(self) -> None:
        settings = Settings()
        self.assertTrue(
            str(settings.checkpoint_path).replace("\\", "/").endswith("real_sft_v0/best_sft_v0.pt")
        )
        self.assertEqual(settings.answer_mode, "model_first")
        self.assertFalse(settings.include_concept_anchors)
        self.assertEqual(settings.generation_strategy, "anchored_prefix_dev")


if __name__ == "__main__":
    unittest.main()

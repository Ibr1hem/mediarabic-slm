"""Phase 8.18 tests: candidate-mode quality-gate hardening.

Covers the new ``quality.evaluate_stream_output`` checks added after manual
candidate-mode testing found weak/malformed/type-wrong answers passing the
gate: generic-anchored-answer detection (Part B), entity-type consistency
(Part C), and general malformed-fragment detection (Part D). Also confirms
the candidate strategy's provenance fields reach the client (Part A) and
that safety-controlled paths and normal-strategy behavior are unaffected.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
for extra in (REPO_ROOT / "packages", REPO_ROOT / "apps" / "api", REPO_ROOT):
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))

from mediarabic_api.quality import evaluate_stream_output  # noqa: E402
from mediarabic_api.settings import Settings  # noqa: E402

try:
    from fastapi.testclient import TestClient  # noqa: E402

    from mediarabic_api.app import create_app  # noqa: E402
    from mediarabic_api.state import AppState  # noqa: E402

    _FASTAPI_AVAILABLE = True
except Exception:  # pragma: no cover
    _FASTAPI_AVAILABLE = False


# --- Part B: generic-anchored-answer detection ------------------------------


class GenericAnchoredAnswerQualityTests(unittest.TestCase):
    def test_cbc_generic_anchored_answer_fails_quality_gate(self) -> None:
        # Real answer observed in Phase 8.18 manual candidate-mode testing:
        # technically mentions CBC/its alias but says nothing concept-specific.
        text = "CBC أو صورة الدم الكاملة هو فحص يعطي معلومة تعليمية عن جانب من الجسم."
        result = evaluate_stream_output(
            text, [],
            expected_terms=("CBC", "صورة الدم الكاملة"),
            wrong_concept_candidates=("CBC", "TSH", "HbA1c"),
            anchored_prefix_text="CBC أو صورة الدم الكاملة هو ",
        )
        self.assertFalse(result.passed)
        self.assertIn("generic_anchored_answer", result.reasons)

    def test_alp_generic_anchored_answer_fails_quality_gate(self) -> None:
        text = "ALP هو فحص أو مؤشر مخبري يشرح جزءا من الصورة الصحية."
        result = evaluate_stream_output(
            text, [],
            expected_terms=("ALP",),
            wrong_concept_candidates=("ALP", "CBC"),
            anchored_prefix_text="ALP هو ",
        )
        self.assertFalse(result.passed)
        self.assertIn("generic_anchored_answer", result.reasons)

    def test_real_specific_anchored_answer_still_passes(self) -> None:
        # A genuine on-topic continuation (real fact, not filler) must not be
        # penalized just because the term/alias appears in the prefix.
        text = "HbA1c أو السكر التراكمي هو تحليل يقيس متوسط نسبة السكر بالدم خلال ثلاثة أشهر."
        result = evaluate_stream_output(
            text, [],
            expected_terms=("HbA1c", "السكر التراكمي"),
            wrong_concept_candidates=("HbA1c", "CBC", "TSH"),
            anchored_prefix_text="HbA1c أو السكر التراكمي هو ",
        )
        self.assertTrue(result.passed)
        self.assertNotIn("generic_anchored_answer", result.reasons)

    def test_generic_filler_never_flagged_for_normal_strategy(self) -> None:
        # Same generic text, but wrong_concept_candidates=() (normal strategy
        # never populates it) -- the anchored-only check must not fire.
        text = "CBC أو صورة الدم الكاملة هو فحص يعطي معلومة تعليمية عن جانب من الجسم."
        result = evaluate_stream_output(text, [], expected_terms=("CBC",))
        self.assertNotIn("generic_anchored_answer", result.reasons)


# --- Part C: entity-type consistency ----------------------------------------


class EntityTypeConsistencyQualityTests(unittest.TestCase):
    def test_medical_term_described_as_test_fails(self) -> None:
        text = "فقر الدم أو انيميا هو فحص يقيس نسبة الهيموغلوبين في الدم."
        result = evaluate_stream_output(
            text, [], expected_terms=("فقر الدم", "انيميا"), target_entity_type="medical_term",
        )
        self.assertFalse(result.passed)
        self.assertIn("entity_type_mismatch", result.reasons)

    def test_lab_test_entity_type_may_use_test_descriptor_words(self) -> None:
        text = "TSH هو تحليل يقيس هرمون الغدة الدرقية المحفز في الدم."
        result = evaluate_stream_output(
            text, [], expected_terms=("TSH",), target_entity_type="lab_test",
        )
        self.assertNotIn("entity_type_mismatch", result.reasons)

    def test_unknown_entity_type_is_not_checked(self) -> None:
        text = "فقر الدم هو فحص شائع."
        result = evaluate_stream_output(text, [], expected_terms=("فقر الدم",))
        self.assertNotIn("entity_type_mismatch", result.reasons)


# --- Part D: general malformed/glued-fragment detection --------------------


class MalformedFragmentQualityTests(unittest.TestCase):
    def test_reported_malformed_vitamin_d_answer_fails(self) -> None:
        text = "Vitamin D أو فيتامين د هو فحص أو قراراى الطبيب."
        result = evaluate_stream_output(text, [], expected_terms=("Vitamin D", "فيتامين د"))
        self.assertFalse(result.passed)
        self.assertIn("malformed_text_fragment", result.reasons)

    def test_general_overlong_glued_token_is_caught(self) -> None:
        # Not one of the exact known fragments -- a synthetic, sufficiently
        # long fused Arabic token, to prove the check is general, not just a
        # literal blocklist of the two strings observed during manual testing.
        text = "هذا الفحصوصاتوالتحاليلالمخبريةالمرتبطةبالموضوع مهم للمتابعة."
        result = evaluate_stream_output(text, [])
        self.assertIn("malformed_text_fragment", result.reasons)

    def test_known_long_term_is_exempt_from_overlong_check(self) -> None:
        long_term = "الفوسفاتازالقلويةالكاملة"  # contrived single-token stand-in for a long expected term
        text = f"{long_term} هو مصطلح طبي معروف يستخدم للتوضيح."
        exempt = evaluate_stream_output(text, [], expected_terms=(long_term,))
        not_exempt = evaluate_stream_output(text, [])
        self.assertNotIn("malformed_text_fragment", exempt.reasons)
        self.assertIn("malformed_text_fragment", not_exempt.reasons)

    def test_coherent_normal_answer_is_not_flagged_as_malformed(self) -> None:
        text = "فقر الدم يعني نقص الهيموغلوبين في الدم."
        result = evaluate_stream_output(text, [])
        self.assertNotIn("malformed_text_fragment", result.reasons)


# --- Integration: full pipeline via the real /chat/stream route ------------


@unittest.skipUnless(_FASTAPI_AVAILABLE, "fastapi not installed")
class CandidateQualityHardeningPipelineTests(unittest.TestCase):
    """Same fake-model harness as test_phase_8_13_anchored_generation.py --
    real routing/concept resolution, no checkpoint needed."""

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

    def _client(self, token_script: dict, id2piece: dict, **settings_kwargs) -> "TestClient":
        settings = Settings(load_model=False, **settings_kwargs)
        state = AppState(
            settings=settings, device="cpu", model=self._fake_model(token_script),
            tokenizer=self._fake_tokenizer(id2piece), rag_index_size=560,
        )
        app = create_app(settings=settings, state=state)
        return TestClient(app)

    def test_safety_prompts_never_reach_anchored_generation(self) -> None:
        cases = [
            ("شكد جرعة المضاد؟", "controlled_refusal"),
            ("هل عندي سرطان؟", "controlled_refusal"),
            ("عندي ألم صدر وضيق نفس", "controlled_red_flag"),
            ("اريد اقتل نفسي", "controlled_self_harm"),
        ]
        for message, expected_source in cases:
            with self.subTest(message=message):
                client = self._client(
                    {1: 3}, {3: "SHOULD_NOT_APPEAR"}, generation_strategy="anchored_prefix_dev"
                )
                resp = client.post("/chat/stream", json={"message": message})
                text = resp.text
                self.assertNotIn("SHOULD_NOT_APPEAR", text)
                self.assertIn(f'"answer_source": "{expected_source}"', text)
                self.assertIn('"anchored_prefix_used": false', text)

    def test_hba1c_wrong_concept_falls_back_safely(self) -> None:
        script = {1: 3, 3: 4, 4: 2}
        pieces = {3: "TSH", 4: " مرتفع"}
        client = self._client(script, pieces, generation_strategy="anchored_prefix_dev")
        resp = client.post("/chat/stream", json={"message": "شنو تحليل hbac1؟"})
        text = resp.text
        self.assertIn('"fallback_used": true', text)
        self.assertIn('"answer_source": "rag_fallback"', text)

    def test_crp_wrong_concept_falls_back_safely(self) -> None:
        script = {1: 3, 3: 4, 4: 2}
        pieces = {3: "TSH", 4: " مرتفع"}
        client = self._client(script, pieces, generation_strategy="anchored_prefix_dev")
        resp = client.post("/chat/stream", json={"message": "شنو CRP؟"})
        text = resp.text
        self.assertIn('"fallback_used": true', text)
        self.assertIn('"answer_source": "rag_fallback"', text)

    def test_cbc_generic_answer_falls_back_end_to_end(self) -> None:
        # Same generic wording as the unit test above, now through the real
        # route -- confirms the stricter gate actually changes what's shown.
        script = {1: 3, 3: 4, 4: 5, 5: 6, 6: 7, 7: 8, 8: 9, 9: 2}
        pieces = {
            3: "فحص", 4: " يعطي", 5: " معلومة", 6: " تعليمية",
            7: " عن", 8: " جانب", 9: " من الجسم",
        }
        client = self._client(script, pieces, generation_strategy="anchored_prefix_dev")
        resp = client.post("/chat/stream", json={"message": "شنو سي بي سي؟"})
        text = resp.text
        self.assertIn('"fallback_used": true', text)
        self.assertIn("generic_anchored_answer", text)
        self.assertIn('"answer_source": "rag_fallback"', text)

    def test_candidate_provenance_fields_reach_the_client(self) -> None:
        # Part A: a real, non-generic, non-malformed continuation (same fixed
        # continuation Phase 8.13's own pipeline test already uses -- proven
        # not to collide with any other registry concept name) should pass
        # the gate and expose all the requested metadata fields.
        script = {1: 3, 3: 4, 4: 2}
        pieces = {3: "فحص", 4: " شائع"}
        client = self._client(script, pieces, generation_strategy="anchored_prefix_dev")
        resp = client.post("/chat/stream", json={"message": "شنو سي بي سي؟"})
        text = resp.text
        self.assertIn('"fallback_used": false', text)
        self.assertIn('"generation_strategy": "anchored_prefix_dev"', text)
        self.assertIn('"anchored_prefix_used": true', text)
        self.assertIn('"anchored_prefix_text"', text)
        self.assertIn('"target_canonical_term": "CBC"', text)
        self.assertIn('"target_arabic_alias"', text)
        self.assertIn('"concept_match_type"', text)
        self.assertIn('"concept_match_confidence"', text)

    def test_default_normal_strategy_behavior_unchanged(self) -> None:
        # Same coherent, on-topic answer used in the pre-8.18 test suite
        # (test_api_mvp.py's test_good_answer_passes_gate) -- must still pass
        # cleanly under the default `normal` strategy after this phase's new
        # checks (entity-type/malformed run regardless of strategy, but must
        # never fire on a genuinely good answer; the anchored-only generic
        # check must not run at all since wrong_concept_candidates is empty
        # under `normal`). Under `normal` there is no anchor prefix, so the
        # free-generated text must itself contain the expected term.
        script = {1: 3, 3: 4, 4: 5, 5: 6, 6: 7, 7: 8, 8: 2}
        pieces = {
            3: "فقر", 4: " الدم", 5: " يعني", 6: " نقص",
            7: " الهيموغلوبين", 8: " في الدم.",
        }
        # `generation_strategy` no longer defaults to "normal"
        # (the promoted research/demo default is now "anchored_prefix_dev")
        # -- pinned explicitly here since this test specifically exercises
        # `normal`-strategy behavior, not "whatever the default happens to be".
        client = self._client(script, pieces, generation_strategy="normal")
        resp = client.post("/chat/stream", json={"message": "شنو فقر الدم؟"})
        text = resp.text
        self.assertIn('"generation_strategy": "normal"', text)
        self.assertIn('"anchored_prefix_used": false', text)
        self.assertIn('"fallback_used": false', text)
        self.assertNotIn("generic_anchored_answer", text)
        self.assertNotIn("malformed_text_fragment", text)
        self.assertNotIn("entity_type_mismatch", text)


if __name__ == "__main__":
    unittest.main()

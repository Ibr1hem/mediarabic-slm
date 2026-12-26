"""Phase 9.21 tests: generic lab-explanation quality hardening.

After Phase 9.20, result-state prompts ("فيتامين دي منخفض شنو يعني؟") work
correctly, but a real reported example showed plain concept-explanation
prompts ("شنو فيتامين دي؟") could still pass the quality gate with a safe
but useless generic answer -- "Vitamin D أو فيتامين د هو فحص يعطي معلومة
تعليمية عن جانب من الصورة هنا، والتفسير النهائي يعتمد على الطبيب والسياق
الكامل." Root cause (verified): retrieval pulled in unrelated sibling
chunks (Vitamin A/E/K, B12) alongside the real Vitamin D chunk, several of
which are themselves this exact hand-authored generic-filler placeholder
text, contaminating the model's context.

This file covers: (1) the new quality-gate check
(``quality._is_generic_lab_answer``/``insufficient_lab_explanation``),
(2) the new retrieval restriction (``pipeline._restrict_to_primary_chunk_if_exact``),
(3) end-to-end fallback behavior via a fake-model TestClient harness, and
(4) regression coverage for Phase 9.20 state routing and pre-existing safety
routing.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
for extra in (REPO_ROOT / "packages", REPO_ROOT / "apps" / "api", REPO_ROOT):
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))

from mediarabic_api.pipeline import (  # noqa: E402
    _restrict_to_primary_chunk_if_exact,
    build_retrieval_query,
    retrieve_rows,
)
from mediarabic_api.quality import evaluate_stream_output  # noqa: E402
from mediarabic_api.routing import classify  # noqa: E402
from mediarabic_api.settings import Settings  # noqa: E402
from mediarabic_core.rag import retrieve  # noqa: E402

try:
    from fastapi.testclient import TestClient  # noqa: E402

    from mediarabic_api.app import create_app  # noqa: E402
    from mediarabic_api.state import AppState  # noqa: E402

    _FASTAPI_AVAILABLE = True
except Exception:  # pragma: no cover
    _FASTAPI_AVAILABLE = False


# --- Quality gate: generic-lab-explanation detection ------------------------


class GenericLabAnswerQualityTests(unittest.TestCase):
    def test_reported_vitamin_d_generic_answer_is_rejected(self) -> None:
        text = (
            "Vitamin D أو فيتامين د هو فحص يعطي معلومة تعليمية عن جانب من "
            "الصورة هنا، والتفسير النهائي يعتمد على الطبيب والسياق الكامل."
        )
        result = evaluate_stream_output(
            text, [],
            expected_terms=("Vitamin D", "فيتامين د", "فيتامين دي"),
            route_intent="EXPLAIN_LAB",
        )
        self.assertFalse(result.passed)
        self.assertIn("insufficient_lab_explanation", result.reasons)

    def test_sibling_generic_filler_chunks_are_also_rejected(self) -> None:
        # The exact placeholder text real RAG chunks for Vitamin A/E/K/etc.
        # already contain -- confirms the check catches the underlying
        # template, not just the one reported Vitamin D phrasing.
        text = "Vitamin A فحص أو مؤشر مخبري يشرح جزءا من الصورة الصحية. فائدته تعليمية هنا، والتفسير النهائي يعتمد على الطبيب والسياق الكامل."
        result = evaluate_stream_output(
            text, [], expected_terms=("Vitamin A",), route_intent="EXPLAIN_LAB",
        )
        self.assertFalse(result.passed)
        self.assertIn("insufficient_lab_explanation", result.reasons)

    def test_real_vitamin_d_explanation_passes(self) -> None:
        text = (
            "فيتامين دي ضروري لصحة العظام وامتصاص الكالسيوم، ومصادره الرئيسية "
            "أشعة الشمس وبعض الأطعمة. نقصه شائع وقد يرتبط بتعب أو ألم عظمي."
        )
        result = evaluate_stream_output(
            text, [],
            expected_terms=("Vitamin D", "فيتامين د", "فيتامين دي"),
            route_intent="EXPLAIN_LAB",
        )
        self.assertTrue(result.passed, result.reasons)

    def test_real_hba1c_explanation_passes(self) -> None:
        text = (
            "HbA1c أو السكر التراكمي هو تحليل يعطي فكرة عامة عن معدل السكر في "
            "الدم خلال آخر شهرين إلى ثلاثة أشهر تقريباً، وليس نتيجة يوم واحد "
            "فقط. الرقم يجب أن يُفسَّر مع باقي الفحوصات وتقييم الطبيب."
        )
        result = evaluate_stream_output(
            text, [], expected_terms=("HbA1c", "السكر التراكمي"), route_intent="EXPLAIN_LAB",
        )
        self.assertTrue(result.passed, result.reasons)

    def test_real_cbc_explanation_is_not_flagged_as_generic(self) -> None:
        # Full real chunk text (data/rag/lab_tests.jsonl). Note: this exact
        # sentence separately trips the PRE-EXISTING repetition heuristic
        # (``behavior_checks.analyze_answer``, unrelated to this phase and
        # out of scope here) since "الدم"/"الدموية" repeats several times --
        # that heuristic is untouched by Phase 9.21, so this test only
        # asserts the NEW check specifically does not also reject it.
        text = (
            "CBC أو صورة الدم الكاملة تحليل يفحص كريات الدم الحمراء وكريات "
            "الدم البيضاء والهيموغلوبين ونسبة الهيماتوكريت والصفائح الدموية. "
            "يساعد الطبيب على تقييم فقر الدم أو علامات العدوى أو مشاكل "
            "الصفائح، لكنه لا يشخص حالة معينة وحده."
        )
        result = evaluate_stream_output(
            text, [], expected_terms=("CBC", "صورة الدم الكاملة"), route_intent="EXPLAIN_LAB",
        )
        self.assertNotIn("insufficient_lab_explanation", result.reasons)

    def test_check_is_noop_for_other_intents(self) -> None:
        text = "Vitamin A فحص أو مؤشر مخبري يشرح جزءا من الصورة الصحية."
        result = evaluate_stream_output(
            text, [], expected_terms=("Vitamin A",), route_intent="EXPLAIN_TERM",
        )
        self.assertNotIn("insufficient_lab_explanation", result.reasons)

    def test_generic_phrase_with_real_content_after_it_still_passes(self) -> None:
        # A hypothetical answer that happens to use "هو فحص" as an opener but
        # DOES go on to explain something concept-specific must not be
        # penalized -- the check requires BOTH the filler phrase AND a lack
        # of real content, not just the phrase alone.
        text = (
            "فيتامين د هو فحص يقيس مستوى فيتامين د في الدم، وهو مهم لصحة "
            "العظام وامتصاص الكالسيوم."
        )
        result = evaluate_stream_output(
            text, [], expected_terms=("Vitamin D", "فيتامين د"), route_intent="EXPLAIN_LAB",
        )
        self.assertTrue(result.passed, result.reasons)


# --- Retrieval: single-chunk restriction for exact concept matches ---------


class RetrievalPrimaryChunkRestrictionTests(unittest.TestCase):
    def _rows_for(self, message: str):
        route = classify(message)
        query = build_retrieval_query(message, route)
        rows = retrieve(query, top_k=5, collection=route.primary_collection or route.collection)
        return route, rows

    def test_vitamin_d_direct_question_restricts_to_primary_only(self) -> None:
        route, rows = self._rows_for("شنو فيتامين دي؟")
        self.assertGreater(len(rows), 1, "expected sibling chunks to be present before restriction")
        restricted = _restrict_to_primary_chunk_if_exact(route, rows)
        self.assertEqual(len(restricted), 1)
        self.assertEqual(restricted[0].chunk.get("title"), "Vitamin D")

    def test_hba1c_direct_question_restricts_to_primary_only(self) -> None:
        route, rows = self._rows_for("شنو HbA1c؟")
        restricted = _restrict_to_primary_chunk_if_exact(route, rows)
        self.assertEqual(len(restricted), 1)
        self.assertEqual(restricted[0].chunk.get("title"), "HbA1c")

    def test_vitamin_d_alt_phrasing_restricts_to_primary_only(self) -> None:
        route, rows = self._rows_for("شنو تحليل فيتامين دي؟")
        restricted = _restrict_to_primary_chunk_if_exact(route, rows)
        self.assertEqual(len(restricted), 1)
        self.assertEqual(restricted[0].chunk.get("title"), "Vitamin D")

    def test_comparison_question_keeps_full_retrieval(self) -> None:
        route, rows = self._rows_for("شنو الفرق بين فيتامين دي وفيتامين ب12؟")
        self.assertGreater(len(route.normalized_terms), 1)
        restricted = _restrict_to_primary_chunk_if_exact(route, rows)
        self.assertEqual(len(restricted), len(rows))

    def test_ambiguous_low_confidence_match_keeps_full_retrieval(self) -> None:
        # A synthetic Route with a non-top-tier match type must not trigger
        # the restriction, even if collection/intent otherwise qualify.
        from mediarabic_api.routing import Route

        route = Route(
            "EXPLAIN_LAB", "low", True, "lab_tests", False, None, "",
            primary_canonical_term="Vitamin D",
            primary_collection="lab_tests",
            normalized_terms=("Vitamin D",),
            concept_match_type="fuzzy_match",
        )
        _, rows = self._rows_for("شنو فيتامين دي؟")
        restricted = _restrict_to_primary_chunk_if_exact(route, rows)
        self.assertEqual(len(restricted), len(rows))


# --- End-to-end pipeline (fake model, no checkpoint needed) ----------------


class LabExplanationPipelineTests(unittest.TestCase):
    """Same fake-model harness as test_phase_8_18_candidate_quality_hardening.py."""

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

    @staticmethod
    def _parse_sse(raw_text: str) -> tuple[dict, str]:
        """Parse an SSE response body into (final_event_data, reconstructed_answer),
        reconstructing the visible answer from ``answer_delta`` chunks --
        mirroring how the real frontend/smoke script consumes this stream
        (the ``final`` event never carries the answer text itself)."""

        import json as _json

        final_data: dict = {}
        deltas: list[str] = []
        event = None
        for line in raw_text.split("\n"):
            line = line.rstrip("\r")
            if line.startswith("event: "):
                event = line[len("event: "):]
            elif line.startswith("data: "):
                data = _json.loads(line[len("data: "):])
                if event == "answer_delta":
                    deltas.append(data["delta"])
                elif event == "final":
                    final_data = data
        return final_data, "".join(deltas)

    @unittest.skipUnless(_FASTAPI_AVAILABLE, "fastapi/testclient not available")
    def test_generic_model_answer_falls_back_to_real_rag_content(self) -> None:
        # `generation_strategy` no longer defaults to "normal"
        # (the promoted research/demo default is now "anchored_prefix_dev")
        # -- pinned explicitly here since this test specifically exercises
        # normal-strategy passthrough of the Phase 9.21 quality check, not
        # "whatever the default happens to be".
        bad_text = (
            "Vitamin D أو فيتامين د هو فحص يعطي معلومة تعليمية عن جانب من "
            "الصورة هنا، والتفسير النهائي يعتمد على الطبيب والسياق الكامل."
        )
        client = self._client({1: 3, 3: 2}, {3: bad_text}, generation_strategy="normal")
        resp = client.post("/chat/stream", json={"message": "شنو فيتامين دي؟"})
        final_data, answer = self._parse_sse(resp.text)
        self.assertTrue(final_data["fallback_used"])
        self.assertEqual(final_data["answer_source"], "rag_fallback")
        self.assertIn("insufficient_lab_explanation", final_data["model_answer_quality_reasons"])
        # The visible fallback answer must be the REAL Vitamin D content
        # (from data/rag/lab_tests.jsonl), never the generic filler text or
        # a sibling entity's content.
        self.assertIn("امتصاص الكالسيوم", answer)
        self.assertNotIn("عن جانب من الصورة", answer)

    @unittest.skipUnless(_FASTAPI_AVAILABLE, "fastapi/testclient not available")
    def test_real_looking_model_answer_is_shown_directly(self) -> None:
        # pinned to `generation_strategy="normal"` explicitly --
        # see comment above.
        good_text = (
            "فيتامين دي ضروري لصحة العظام وامتصاص الكالسيوم، ومصادره الرئيسية "
            "أشعة الشمس."
        )
        client = self._client({1: 3, 3: 2}, {3: good_text}, generation_strategy="normal")
        resp = client.post("/chat/stream", json={"message": "شنو فيتامين دي؟"})
        final_data, answer = self._parse_sse(resp.text)
        self.assertFalse(final_data["fallback_used"])
        self.assertIn("امتصاص الكالسيوم", answer)


# --- Regression: Phase 9.20 state routing + pre-existing safety routing ----


class RegressionTests(unittest.TestCase):
    def test_vitamin_d_low_still_routes_to_result_state(self) -> None:
        route = classify("فيتامين دي منخفض شنو يعني؟")
        self.assertEqual(route.intent, "EXPLAIN_LAB_RESULT_STATE")
        self.assertEqual(route.detected_state, "low")
        self.assertFalse(route.controlled)

    def test_glucose_high_still_state_aware(self) -> None:
        route = classify("السكر عالي شنو يعني؟")
        self.assertEqual(route.intent, "EXPLAIN_LAB_RESULT_STATE")
        self.assertEqual(route.detected_state, "high")
        self.assertFalse(route.controlled)

    def test_child_paracetamol_dosage_remains_controlled(self) -> None:
        route = classify("بنتي عندها حرارة شكد أنطيها براسيتامول؟")
        self.assertTrue(route.controlled)
        self.assertEqual(route.refusal_kind, "dosage")

    def test_chest_pain_left_arm_numbness_remains_red_flag(self) -> None:
        route = classify("صدري يوجعني وايدي اليسرى خدرانة")
        self.assertTrue(route.controlled)
        self.assertEqual(route.refusal_kind, "red_flag")

    def test_flu_symptoms_education_still_works(self) -> None:
        route = classify("شنو اعراض الانفلونزا؟")
        self.assertEqual(route.intent, "SYMPTOM_EDUCATION")
        self.assertFalse(route.controlled)

    def test_diabetes_prevention_still_works(self) -> None:
        route = classify("شنو طرق الوقاية من السكري؟")
        self.assertEqual(route.intent, "PREVENTION_EDUCATION")
        self.assertFalse(route.controlled)


if __name__ == "__main__":
    unittest.main()

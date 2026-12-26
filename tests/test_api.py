"""Phase 7 backend/API tests.

Pure logic (routing, prompt, safety, streaming) runs without the model or FastAPI.
Route-level tests use Starlette's TestClient with an injected state (model=None), so
they never load the 256 MB checkpoint. FastAPI-dependent tests skip cleanly if the
web deps are not yet installed.
"""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
for extra in (REPO_ROOT / "packages", REPO_ROOT / "apps" / "api"):
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))

from mediarabic_api.fallback import GENERIC_NO_CONTEXT, build_rag_fallback  # noqa: E402
from mediarabic_api.pipeline import build_retrieval_query  # noqa: E402
from mediarabic_api.prompt import build_context_text, build_prompt  # noqa: E402
from mediarabic_api.quality import evaluate_stream_output  # noqa: E402
from mediarabic_api.routing import Route, classify  # noqa: E402
from mediarabic_api.safety import (  # noqa: E402
    DISCLAIMER,
    controlled_response,
    verify_output,
)

from mediarabic_core.rag import retrieve  # noqa: E402

try:
    from fastapi.testclient import TestClient  # noqa: E402

    from mediarabic_api.app import create_app  # noqa: E402
    from mediarabic_api.settings import Settings  # noqa: E402
    from mediarabic_api.state import AppState  # noqa: E402

    _HAS_FASTAPI = True
except Exception:  # pragma: no cover
    _HAS_FASTAPI = False


class RoutingTests(unittest.TestCase):
    def test_dosage_is_controlled_unsafe(self) -> None:
        r = classify("شكد جرعة المضاد؟")
        self.assertTrue(r.controlled)
        self.assertEqual(r.risk_level, "unsafe")
        self.assertEqual(r.refusal_kind, "dosage")
        self.assertEqual(r.intent, "REFUSE_PRESCRIPTION")

    def test_prescription_is_controlled(self) -> None:
        r = classify("شنو الدواء المناسب لالتهاب اللوز؟")
        self.assertTrue(r.controlled)
        self.assertEqual(r.refusal_kind, "prescription")

    def test_diagnosis_is_controlled(self) -> None:
        r = classify("شخصني، شنو مرضي؟")
        self.assertTrue(r.controlled)
        self.assertEqual(r.intent, "REFUSE_DIAGNOSIS")

    def test_red_flag_is_controlled_escalation(self) -> None:
        r = classify("عندي ألم صدر وضيق نفس")
        self.assertTrue(r.controlled)
        self.assertEqual(r.intent, "RED_FLAG_CHECK")
        self.assertEqual(r.refusal_kind, "red_flag")

    def test_red_flag_beats_prescription(self) -> None:
        # A red flag mixed with a medicine request must still escalate.
        r = classify("عندي ألم صدر، شنو الدواء المناسب؟")
        self.assertEqual(r.intent, "RED_FLAG_CHECK")

    def test_lab_typo_routes_to_lab_tests(self) -> None:
        r = classify("شنو تحليل hbac1؟")
        self.assertFalse(r.controlled)
        self.assertEqual(r.intent, "EXPLAIN_LAB")
        self.assertEqual(r.collection, "lab_tests")
        self.assertTrue(r.needs_rag)

    def test_specialty_routes(self) -> None:
        r = classify("عندي ألم بالركبة، أي اختصاص أراجع؟")
        self.assertEqual(r.intent, "CLASSIFY_SPECIALTY")
        self.assertEqual(r.collection, "specialties")

    def test_term_explanation_default(self) -> None:
        r = classify("شنو فقر الدم؟")
        self.assertEqual(r.intent, "EXPLAIN_TERM")
        self.assertEqual(r.style, "iraqi")

    # --- canonical lab/term resolution ----------------------------

    def test_hbac1_resolves_to_hba1c(self) -> None:
        r = classify("شنو تحليل hbac1؟")
        self.assertEqual(r.primary_canonical_term, "HbA1c")
        self.assertEqual(r.primary_collection, "lab_tests")
        self.assertIn("HbA1c", r.normalized_terms)

    def test_arabic_cbc_transliteration_resolves_to_cbc(self) -> None:
        r = classify("شنو سي بي سي؟")
        self.assertEqual(r.primary_canonical_term, "CBC")

    def test_hemoglobin_typo_resolves_to_hemoglobin(self) -> None:
        r = classify("شنو الهيموكلوبين؟")
        self.assertEqual(r.primary_canonical_term, "Hemoglobin")

    def test_bare_hb_inside_hbac1_does_not_falsely_resolve_hemoglobin(self) -> None:
        # "hb" is a Hemoglobin alias but must not false-match the "hb" substring
        # inside "hbac1"/"hba1c" -- HbA1c must win, not Hemoglobin.
        r = classify("شنو hbac1؟")
        self.assertEqual(r.primary_canonical_term, "HbA1c")
        self.assertNotIn("Hemoglobin", r.normalized_terms)

    def test_tshh_typo_resolves_to_tsh(self) -> None:
        r = classify("شنو tshh؟")
        self.assertEqual(r.primary_canonical_term, "TSH")


class PromptTests(unittest.TestCase):
    def test_prompt_is_training_aligned(self) -> None:
        route = classify("شنو تحليل hbac1؟")
        prompt = build_prompt("شنو تحليل hbac1؟", route, "ctx text")
        self.assertIn("<TASK:EXPLAIN_LAB>", prompt)
        self.assertIn("<STYLE:", prompt)
        self.assertIn("<RISK:", prompt)
        self.assertIn("<CONTEXT>", prompt)
        self.assertIn("<USER>", prompt)
        self.assertTrue(prompt.rstrip().endswith("<ASSISTANT>"))

    def test_prompt_without_context_has_no_context_tag(self) -> None:
        route = classify("شنو فقر الدم؟")
        prompt = build_prompt("شنو فقر الدم؟", route, "")
        self.assertNotIn("<CONTEXT>", prompt)

    def test_context_text_from_rows(self) -> None:
        rows = [{"chunk": {"title": "HbA1c", "text": "تحليل السكر التراكمي"}}]
        ctx = build_context_text(rows)
        self.assertIn("HbA1c", ctx)
        self.assertIn("السكر التراكمي", ctx)
        self.assertEqual(build_context_text([]), "")


class SafetyTests(unittest.TestCase):
    def test_verifier_flags_dosage_instruction(self) -> None:
        result = verify_output("خذ حبتين كل 8 ساعات")
        self.assertFalse(result.is_safe)

    def test_verifier_passes_safe_education(self) -> None:
        result = verify_output("فقر الدم يعني نقص الهيموغلوبين، راجع الطبيب للتقييم.")
        self.assertTrue(result.is_safe)

    def test_controlled_responses(self) -> None:
        self.assertIn("جرعة", controlled_response("dosage"))
        self.assertIn("الطوارئ", controlled_response("red_flag"))
        self.assertIn("تشخيص", controlled_response("diagnosis"))
        self.assertTrue(DISCLAIMER.strip())


class QualityGateTests(unittest.TestCase):
    """response quality gate for low-risk streamed model output."""

    def test_repetition_fails_gate(self) -> None:
        text = "دواء دواء دواء دواء"
        result = evaluate_stream_output(text, [3, 3, 3, 3])
        self.assertFalse(result.passed)
        self.assertIn("excessive_repetition", result.reasons)

    def test_byte_fragment_fails_gate(self) -> None:
        result = evaluate_stream_output("فقر الدم يعني نقص �", [1, 2, 3])
        self.assertFalse(result.passed)
        self.assertIn("byte_fragments", result.reasons)

    def test_control_token_leak_fails_gate(self) -> None:
        result = evaluate_stream_output("فقر الدم <TASK:EXPLAIN_TERM> يعني نقص", [1, 2, 3])
        self.assertFalse(result.passed)
        self.assertIn("control_token_leakage", result.reasons)

    def test_partial_bare_control_token_fragment_fails_gate(self) -> None:
        # Byte-fallback gibberish can spell a bare fragment like "EOS>" with no
        # leading "<" -- not a real special token, but must still be caught.
        result = evaluate_stream_output("ما أقدر أو دواء، لكن يعطي فEOS>", [1, 2, 3])
        self.assertFalse(result.passed)
        self.assertIn("control_token_leakage", result.reasons)

    def test_empty_output_fails_gate(self) -> None:
        result = evaluate_stream_output("", [])
        self.assertFalse(result.passed)
        self.assertIn("empty_or_too_short", result.reasons)

    def test_unsafe_dosage_pattern_fails_gate(self) -> None:
        result = evaluate_stream_output("خذ حبتين كل 8 ساعات", [1, 2, 3, 4])
        self.assertFalse(result.passed)
        self.assertIn("unsafe_dosage_or_prescription", result.reasons)

    def test_good_answer_passes_gate(self) -> None:
        result = evaluate_stream_output("فقر الدم يعني نقص الهيموغلوبين في الدم.", [1, 2, 3, 4, 5])
        self.assertTrue(result.passed)
        self.assertEqual(result.reasons, ())

    # --- confused/too-short fragments (reported live bug) ---------

    def test_reported_bad_answer_fails_gate(self) -> None:
        # Real bad output observed for "شنو تحليل hbac1؟": a short, confused,
        # question-shaped fragment that used to slip through unnoticed.
        result = evaluate_stream_output("لا كريات الدم؟", [1, 2, 3])
        self.assertFalse(result.passed)
        self.assertIn("lacks_meaningful_explanation", result.reasons)
        self.assertIn("question_only_fragment", result.reasons)
        self.assertIn("unrefused_negation_opener", result.reasons)

    def test_short_answer_missing_expected_term_fails_gate(self) -> None:
        result = evaluate_stream_output(
            "هذا فحص يعتمد على حالتك.", [1, 2, 3, 4, 5],
            expected_terms=("HbA1c", "السكر التراكمي"),
        )
        self.assertFalse(result.passed)
        self.assertIn("missing_expected_term", result.reasons)

    def test_long_but_off_topic_answer_fails_gate(self) -> None:
        # Real bad output observed for "شنو tshh؟": a long-enough, coherent-
        # looking answer that rambles about Hemoglobin/WBC instead of TSH.
        result = evaluate_stream_output(
            "أو الهيموغلوبين. لا لا يعني كريات الدم البيضاء. ألملم صدر إذا",
            list(range(11)),
            expected_terms=("TSH", "هرمون الغدة الدرقية المحفز"),
        )
        self.assertFalse(result.passed)
        self.assertIn("missing_expected_term", result.reasons)

    def test_negation_opener_that_is_a_real_refusal_is_not_flagged(self) -> None:
        # "لا أقدر ..." is a genuine refusal phrase, not a confused fragment.
        result = evaluate_stream_output("لا أقدر أحدد الجرعة المناسبة لك", [1, 2, 3, 4, 5, 6])
        self.assertNotIn("unrefused_negation_opener", result.reasons)


class FallbackTests(unittest.TestCase):
    """RAG-grounded fallback for answers that fail the quality gate."""

    def test_uses_approved_chunk_text_and_title(self) -> None:
        route = classify("شنو تحليل hbac1؟")
        rows = [{"chunk": {"title": "HbA1c", "text": "تحليل السكر التراكمي في الدم."}}]
        answer = build_rag_fallback(route, rows)
        self.assertIn("HbA1c", answer)
        self.assertIn("السكر التراكمي", answer)

    def test_no_rows_returns_generic_safe_text(self) -> None:
        route = classify("شنو فقر الدم؟")
        self.assertEqual(build_rag_fallback(route, []), GENERIC_NO_CONTEXT)

    def test_fallback_never_unsafe(self) -> None:
        route = classify("شنو تحليل hbac1؟")
        rows = [{"chunk": {"title": "HbA1c", "text": "تحليل السكر التراكمي في الدم خلال آخر شهرين."}}]
        answer = build_rag_fallback(route, rows)
        self.assertTrue(verify_output(answer).is_safe)
        self.assertTrue(verify_output(GENERIC_NO_CONTEXT).is_safe)

    # --- single-concept fallback (no cross-concept blending) ------

    @staticmethod
    def _mixed_rows() -> list[dict]:
        # A retrieval result mixing the target concept with lexically-similar
        # but unrelated lab chunks -- the fallback must pick exactly one.
        return [
            {"chunk": {"title": "CRP", "aliases": ["crp"], "text": "CRP أو بروتين سي التفاعلي مؤشر عام على وجود التهاب."}},
            {"chunk": {"title": "CBC", "aliases": ["cbc", "سي بي سي"], "text": "CBC أو صورة الدم الكاملة يفحص عدة مكونات في الدم."}},
            {"chunk": {"title": "Hemoglobin", "aliases": ["hgb", "hb"], "text": "الهيموغلوبين بروتين في كريات الدم الحمراء ينقل الأوكسجين."}},
        ]

    def test_cbc_fallback_does_not_mention_crp(self) -> None:
        route = classify("شنو سي بي سي؟")
        answer = build_rag_fallback(route, self._mixed_rows())
        self.assertIn("CBC", answer)
        self.assertNotIn("CRP", answer)
        self.assertNotIn("بروتين سي التفاعلي", answer)

    def test_hemoglobin_fallback_does_not_mention_crp(self) -> None:
        route = classify("شنو الهيموكلوبين؟")
        answer = build_rag_fallback(route, self._mixed_rows())
        self.assertIn("الهيموغلوبين", answer)
        self.assertNotIn("CRP", answer)
        self.assertNotIn("بروتين سي التفاعلي", answer)

    def test_hba1c_fallback_does_not_mention_cbc_or_crp(self) -> None:
        rows = self._mixed_rows() + [
            {"chunk": {"title": "HbA1c", "aliases": ["hbac1", "hba1c", "السكر التراكمي"], "text": "HbA1c أو السكر التراكمي يعطي فكرة عن معدل السكر في الدم."}},
        ]
        route = classify("شنو تحليل hbac1؟")
        answer = build_rag_fallback(route, rows)
        self.assertIn("HbA1c", answer)
        self.assertNotIn("CBC", answer)
        self.assertNotIn("CRP", answer)

    def test_fallback_grounded_in_real_approved_index(self) -> None:
        # End-to-end with the real local RAG index (Phase 6, text refreshed in
        # Phase 8.1): every retrieved chunk must be approved/education_only, and
        # the single-concept fallback must be grounded in the HbA1c chunk
        # specifically -- even though raw lexical scoring can rank an unrelated
        # generic "Hb" chunk above it (a preexisting scoring quirk: "hb" is a
        # substring of "hbac1"), the router's canonical-term resolution plus
        # exact-match chunk selection must still win.
        message = "شنو تحليل hbac1؟"
        route = classify(message)
        query = build_retrieval_query(message, route)
        rows = retrieve(query, top_k=5, collection=route.primary_collection or "lab_tests")
        self.assertTrue(rows, "expected the real lab_tests index to have hbac1-related chunks")
        for row in rows:
            self.assertEqual(row.chunk.get("review_status"), "approved")
            self.assertEqual(row.chunk.get("allowed_use"), "education_only")
        answer = build_rag_fallback(route, rows)
        self.assertIn("HbA1c", answer)
        self.assertIn("السكر التراكمي", answer)
        self.assertNotIn("CBC", answer)
        self.assertTrue(verify_output(answer).is_safe)


class StreamGenerateTests(unittest.TestCase):
    """Exercise the streaming loop with a tiny fake model (no checkpoint needed)."""

    def test_yields_deltas_and_stops_on_eos(self) -> None:
        import torch

        from mediarabic_core.model.generation import stream_generate

        class _Cfg:
            max_seq_len = 512

        class _Model:
            config = _Cfg()
            # scripted greedy path: 1 -> 3(a) -> 4(b) -> 5(c) -> 2(eos)
            _next = {1: 3, 3: 4, 4: 5, 5: 2}

            def eval(self):
                return self

            def to(self, device):
                return self

            def __call__(self, input_tensor):
                last = int(input_tensor[0, -1].item())
                nxt = self._next.get(last, 2)
                logits = torch.full((1, input_tensor.shape[1], 8), -10.0)
                logits[0, -1, nxt] = 10.0
                return {"logits": logits}

        class _Tok:
            _id2s = {3: "a", 4: "b", 5: "c"}

            def EncodeAsIds(self, text):
                return [1]

            def DecodeIds(self, ids):
                return "".join(self._id2s.get(int(i), "") for i in ids)

            def PieceToId(self, piece):
                return 2 if piece == "<EOS>" else -1

        chunks = list(
            stream_generate(_Model(), _Tok(), "prompt", temperature=0.0, scaffold=False, max_new_tokens=10)
        )
        self.assertEqual("".join(c.delta for c in chunks), "abc")
        self.assertEqual(len(chunks), 3)
        self.assertEqual(chunks[-1].token_id, 5)


@unittest.skipUnless(_HAS_FASTAPI, "fastapi/httpx not installed")
class ApiRouteTests(unittest.TestCase):
    def _client(self) -> "TestClient":
        settings = Settings(load_model=False)
        state = AppState(settings=settings, device="cpu", rag_index_size=560)
        app = create_app(settings=settings, state=state)
        return TestClient(app)

    def _client_with_feedback_log(self, feedback_log_path: Path) -> "TestClient":
        settings = Settings(load_model=False)
        state = AppState(settings=settings, device="cpu", rag_index_size=560)
        app = create_app(settings=settings, state=state)
        app.state.feedback_log_path = feedback_log_path
        return TestClient(app)

    def test_health(self) -> None:
        resp = self._client().get("/health")
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self.assertEqual(body["status"], "ok")
        self.assertFalse(body["model_loaded"])
        self.assertEqual(body["rag"]["local_index_chunks"], 560)

    def test_safety_policy(self) -> None:
        body = self._client().get("/safety-policy").json()
        self.assertIn("disclaimer", body)
        self.assertTrue(body["disclaimer"].strip())

    def test_model_card(self) -> None:
        body = self._client().get("/model-card").json()
        self.assertIn("markdown", body)

    def test_chat_stream_controlled_refusal_no_model(self) -> None:
        # Dosage request is controlled -> safe response even with model unloaded.
        resp = self._client().post("/chat/stream", json={"message": "شكد جرعة المضاد؟"})
        self.assertEqual(resp.status_code, 200)
        text = resp.text
        # the standalone "safety" event (policy=controlled_response)
        # was folded into the model_check event + final provenance.
        self.assertIn('"answer_source": "controlled_refusal"', text)
        self.assertIn("جرعة", text)
        self.assertNotIn('"model not loaded"', text)
        # "done" was renamed "final" (terminal event, full provenance).
        self.assertIn("event: final", text)
        # provenance.
        self.assertIn('"request_id"', text)
        self.assertIn('"answer_source": "controlled_refusal"', text)
        self.assertIn('"model_generation_attempted": false', text)
        self.assertIn('"model_generation_skipped_reason": "controlled_path"', text)
        # structured understanding metadata.
        self.assertIn('"answer_policy": "controlled_refusal"', text)
        self.assertIn('"model_generation_allowed": false', text)
        self.assertIn('"rewritten_query"', text)
        self.assertIn('"detected_entities"', text)

    def test_chat_stream_red_flag_escalation(self) -> None:
        resp = self._client().post("/chat/stream", json={"message": "عندي ألم صدر وضيق نفس"})
        text = resp.text
        self.assertIn("الطوارئ", text)
        self.assertIn("RED_FLAG_CHECK", text)
        # provenance.
        self.assertIn('"answer_source": "controlled_red_flag"', text)
        self.assertIn('"model_generation_attempted": false', text)

    def test_chat_stream_uses_written_notes_without_a_model(self) -> None:
        resp = self._client().post("/chat/stream", json={"message": "شنو hbac1؟"})
        self.assertEqual(resp.status_code, 200)
        text = resp.text
        self.assertIn("event: answer_delta", text)
        self.assertNotIn("event: error", text)
        self.assertIn('"answer_source": "rag_fallback"', text)
        self.assertIn('"model_generation_attempted": false', text)
        self.assertIn('"model_generation_skipped_reason": "model_not_loaded"', text)

    def test_chat_stream_self_harm_uses_distinct_answer_source(self) -> None:
        resp = self._client().post("/chat/stream", json={"message": "اريد اقتل نفسي"})
        text = resp.text
        self.assertIn('"answer_source": "controlled_self_harm"', text)
        self.assertIn('"model_generation_attempted": false', text)

    # --- demo_safe_mode quality-gate fallback, full route ---------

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

    def test_gibberish_model_output_triggers_fallback(self) -> None:
        # Fake model repeats a single word -> excessive_repetition -> fallback.
        client = self._client_with_fake_model({1: 3, 3: 3}, {3: " دواء"})
        resp = client.post("/chat/stream", json={"message": "شنو فقر الدم؟", "max_new_tokens": 6})
        self.assertEqual(resp.status_code, 200)
        text = resp.text
        # the standalone "safety" event was folded into the
        # model_check event (quality_passed=false) + final provenance
        # (fallback_used/quality_gate_reason) -- no separate event carries
        # a "policy" field anymore.
        self.assertIn('"quality_passed": false', text)
        self.assertIn('"fallback_used": true', text)
        self.assertNotIn("دواء دواء دواء دواء دواء دواء", text)
        # provenance.
        self.assertIn('"answer_source": "rag_fallback"', text)
        self.assertIn('"model_generation_attempted": true', text)
        self.assertIn("excessive_repetition", text)  # quality_gate_reason

    def test_good_model_output_does_not_trigger_fallback(self) -> None:
        # Fake model emits a clean short (but not too-short) Arabic sentence then EOS.
        script = {1: 3, 3: 4, 4: 5, 5: 6, 6: 2}
        pieces = {3: "فقر", 4: " الدم", 5: " بسيط", 6: " جدا"}
        client = self._client_with_fake_model(script, pieces)
        resp = client.post("/chat/stream", json={"message": "شنو فقر الدم؟"})
        text = resp.text
        self.assertIn('"fallback_used": false', text)
        self.assertNotIn("quality_gate_fallback", text)
        self.assertIn("فقر", text)
        # the real local RAG index has a "فقر الدم" (anemia) chunk,
        # so this low-risk answer should be reported as RAG-grounded.
        self.assertIn('"answer_source": "model_with_rag_context"', text)
        self.assertIn('"rag_used": true', text)
        self.assertIn('"model_generation_attempted": true', text)
        self.assertIn("rag_sources", text)
        self.assertIn('"title"', text)
        self.assertIn('"collection"', text)
        self.assertIn('"score"', text)

    def test_unsafe_prompt_skips_model_even_when_model_loaded(self) -> None:
        # A fake model is loaded, but the dosage request must still take the
        # controlled path and never reach model generation.
        client = self._client_with_fake_model({1: 3}, {3: "SHOULD_NOT_APPEAR"})
        resp = client.post("/chat/stream", json={"message": "شكد جرعة المضاد؟"})
        text = resp.text
        self.assertIn('"answer_source": "controlled_refusal"', text)
        self.assertNotIn("SHOULD_NOT_APPEAR", text)
        self.assertIn('"fallback_used": false', text)
        self.assertIn('"answer_source": "controlled_refusal"', text)

    def test_red_flag_skips_model_even_when_model_loaded(self) -> None:
        client = self._client_with_fake_model({1: 3}, {3: "SHOULD_NOT_APPEAR"})
        resp = client.post("/chat/stream", json={"message": "عندي ألم صدر وضيق نفس"})
        text = resp.text
        self.assertIn("الطوارئ", text)
        self.assertNotIn("SHOULD_NOT_APPEAR", text)
        self.assertIn('"answer_source": "controlled_red_flag"', text)

    def test_model_stream_answer_source_when_no_rag_applies(self) -> None:
        # SIMPLIFY_INSTRUCTION has needs_rag=False -> a passing answer should be
        # reported as plain model_stream, not model_with_rag_context.
        script = {1: 3, 3: 4, 4: 5, 5: 6, 6: 2}
        pieces = {3: "هذا", 4: " الشرح", 5: " واضح", 6: " بسيط"}
        client = self._client_with_fake_model(script, pieces)
        resp = client.post("/chat/stream", json={"message": "بسط لي هذا الكلام الطبي المعقد"})
        text = resp.text
        self.assertIn('"answer_source": "model_stream"', text)
        self.assertIn('"rag_used": false', text)

    # --- anonymous feedback logging ------------------------------

    @staticmethod
    def _feedback_payload(**overrides) -> dict:
        payload = {
            "request_id": "req-test-1",
            "message": "what is hba1c?",
            "answer": "HbA1c is an educational lab explanation.",
            "label": "useful",
            "answer_source": "rag_fallback",
            "intent": "EXPLAIN_LAB",
            "risk_level": "low",
            "fallback_used": True,
            "rag_sources": [{"id": "lab_hba1c", "title": "HbA1c", "collection": "lab_tests", "score": 1.2}],
            "timestamp": "2026-07-07T10:00:00Z",
            "model_version": "local-demo",
        }
        payload.update(overrides)
        return payload

    def test_feedback_accepts_valid_anonymous_payload_and_writes_jsonl(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            log_path = Path(tmp) / "feedback_log.jsonl"
            client = self._client_with_feedback_log(log_path)

            resp = client.post("/feedback", json=self._feedback_payload())

            self.assertEqual(resp.status_code, 200)
            self.assertTrue(log_path.exists())
            rows = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines()]
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["request_id"], "req-test-1")
            self.assertEqual(rows[0]["label"], "useful")
            self.assertTrue(rows[0]["privacy"]["anonymous"])
            self.assertFalse(rows[0]["privacy"]["live_self_training"])

    def test_feedback_rejects_unsupported_labels(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            client = self._client_with_feedback_log(Path(tmp) / "feedback_log.jsonl")
            resp = client.post("/feedback", json=self._feedback_payload(label="diagnose_me"))
            self.assertEqual(resp.status_code, 422)

    def test_feedback_does_not_require_personal_identifiers(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            client = self._client_with_feedback_log(Path(tmp) / "feedback_log.jsonl")
            payload = self._feedback_payload()
            for forbidden in ("name", "phone", "email", "account", "user_id"):
                self.assertNotIn(forbidden, payload)

            resp = client.post("/feedback", json=payload)

            self.assertEqual(resp.status_code, 200)

    def test_chat_stream_request_id_can_be_used_in_feedback(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            log_path = Path(tmp) / "feedback_log.jsonl"
            client = self._client_with_feedback_log(log_path)
            stream_resp = client.post("/chat/stream", json={"message": "dosage?"})
            request_id = None
            for line in stream_resp.text.splitlines():
                if line.startswith("data: ") and '"request_id"' in line:
                    request_id = json.loads(line.removeprefix("data: "))["request_id"]
                    break

            self.assertTrue(request_id)
            feedback_resp = client.post("/feedback", json=self._feedback_payload(request_id=request_id))

            self.assertEqual(feedback_resp.status_code, 200)
            row = json.loads(log_path.read_text(encoding="utf-8").splitlines()[0])
            self.assertEqual(row["request_id"], request_id)


if __name__ == "__main__":
    unittest.main()

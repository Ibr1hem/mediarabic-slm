"""Phase 8.21 regression tests: RAG-grounded answer regeneration.

Covers: default (``MEDIARABIC_RAG_REWRITE_MODE`` unset/off) behavior is
byte-for-byte unchanged; eligibility gating (``rag_rewrite.
assess_rewrite_eligibility``); the rewrite verifier (``rag_rewrite.
verify_rewrite``); and full SSE end-to-end wiring through ``/chat/stream``
for both a passing and a failing rewrite, plus every hard-safety-forbidden
path (controlled refusal, red-flag, low-confidence-with-no-reviewed-template).
"""

from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[1]
for extra in (REPO_ROOT / "packages", REPO_ROOT / "apps" / "api", REPO_ROOT):
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))

from mediarabic_api.fallback import (  # noqa: E402
    DIABETES_PREVENTION_FALLBACK,
    FLU_SYMPTOMS_FALLBACK,
    KIDNEY_WATER_MYTH_FALLBACK,
)
from mediarabic_api.pipeline import assess_retrieval_relevance, retrieve_rows  # noqa: E402
from mediarabic_api.rag_rewrite import (  # noqa: E402
    assess_rewrite_eligibility,
    build_rewrite_prompt,
    verify_rewrite,
)
from mediarabic_api.routing import Route, classify  # noqa: E402
from mediarabic_api.settings import (  # noqa: E402
    DEFAULT_RAG_REWRITE_MODE,
    Settings,
    default_settings,
    resolve_rag_rewrite_mode,
)
from mediarabic_api.state import AppState  # noqa: E402

try:
    from fastapi.testclient import TestClient  # noqa: E402

    from mediarabic_api.app import create_app  # noqa: E402

    _HAS_FASTAPI = True
except Exception:  # pragma: no cover
    _HAS_FASTAPI = False


def _bare_route(**overrides) -> Route:
    fields = dict(
        intent="GENERAL_HEALTH_EDUCATION",
        risk_level="low",
        needs_rag=True,
        collection="safe_health_education",
        controlled=False,
        refusal_kind=None,
        style="",
    )
    fields.update(overrides)
    return Route(**fields)


class Phase821SettingsTests(unittest.TestCase):
    def test_default_rag_rewrite_mode_is_off(self) -> None:
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("MEDIARABIC_RAG_REWRITE_MODE", None)
            settings = default_settings()

        self.assertEqual(settings.rag_rewrite_mode, "off")
        self.assertEqual(settings.rag_rewrite_mode, DEFAULT_RAG_REWRITE_MODE)
        self.assertIsNone(settings.rag_rewrite_mode_warning)

    def test_invalid_value_falls_back_to_off_with_warning(self) -> None:
        mode, warning = resolve_rag_rewrite_mode("not_a_real_mode")

        self.assertEqual(mode, "off")
        self.assertIsNotNone(warning)
        self.assertIn("not_a_real_mode", warning)

    def test_env_var_enables_grounded_rewrite_dev(self) -> None:
        with mock.patch.dict(os.environ, {"MEDIARABIC_RAG_REWRITE_MODE": "grounded_rewrite_dev"}):
            settings = default_settings()

        self.assertEqual(settings.rag_rewrite_mode, "grounded_rewrite_dev")
        self.assertIsNone(settings.rag_rewrite_mode_warning)

    def test_settings_default_field_is_off(self) -> None:
        self.assertEqual(Settings().rag_rewrite_mode, "off")


@unittest.skipUnless(_HAS_FASTAPI, "fastapi/httpx not installed")
class Phase821HealthTests(unittest.TestCase):
    def test_health_reports_rag_rewrite_mode(self) -> None:
        settings = Settings(load_model=False, rag_backend="local")
        state = AppState(settings=settings, device="cpu")
        app = create_app(settings=settings, state=state)
        client = TestClient(app)

        resp = client.get("/health")

        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self.assertIn("rag_rewrite_mode", body)
        self.assertEqual(body["rag_rewrite_mode"], "off")
        self.assertIn("rag_rewrite_mode_warning", body)


class Phase821EligibilityTests(unittest.TestCase):
    def test_mode_off_never_eligible_even_for_a_good_chunk(self) -> None:
        route = _bare_route(intent="EXPLAIN_LAB", primary_canonical_term="HbA1c", primary_collection="lab_tests")
        rows = [{"chunk": {"title": "HbA1c", "text": "...", "collection": "lab_tests"}}]

        result = assess_rewrite_eligibility(route, rows, "شنو تحليل hbac1؟", "بخصوص HbA1c: ...", rag_rewrite_mode="off")

        self.assertFalse(result.eligible)
        self.assertEqual(result.reason, "rewrite_mode_off")

    def test_controlled_route_never_eligible(self) -> None:
        route = classify("شكد جرعة المضاد؟")
        self.assertTrue(route.controlled)

        result = assess_rewrite_eligibility(
            route, [], "شكد جرعة المضاد؟", "لا أقدر أحدد جرعة", rag_rewrite_mode="grounded_rewrite_dev"
        )

        self.assertFalse(result.eligible)

    def test_wrong_intent_not_eligible(self) -> None:
        route = _bare_route(intent="CLASSIFY_SPECIALTY", needs_rag=True, collection="specialties")

        result = assess_rewrite_eligibility(
            route, [], "اي اختصاص اراجع؟", "بخصوص سؤالك: ...", rag_rewrite_mode="grounded_rewrite_dev"
        )

        self.assertFalse(result.eligible)
        self.assertEqual(result.reason, "intent_not_eligible")

    def test_hba1c_lab_route_with_real_chunk_is_eligible(self) -> None:
        settings = Settings(load_model=False, rag_backend="local")
        state = AppState(settings=settings, device="cpu")
        prompt = "شنو تحليل hbac1؟"
        route = classify(prompt)
        rows = retrieve_rows(state, prompt, route)
        relevance = assess_retrieval_relevance(prompt, route, rows)
        self.assertFalse(relevance.low_confidence)

        result = assess_rewrite_eligibility(
            route, relevance.rows, prompt, "بخصوص HbA1c: نص تجريبي", rag_rewrite_mode="grounded_rewrite_dev"
        )

        self.assertTrue(result.eligible)
        self.assertEqual(result.source, "rag_chunk")

    def test_flu_low_confidence_with_reviewed_template_is_eligible(self) -> None:
        prompt = "بلا زحمة شنو اعراض الفلاونزا القوية؟"
        route = classify(prompt)
        self.assertEqual(route.intent, "SYMPTOM_EDUCATION")

        result = assess_rewrite_eligibility(
            route, [], prompt, FLU_SYMPTOMS_FALLBACK, rag_rewrite_mode="grounded_rewrite_dev"
        )

        self.assertTrue(result.eligible)
        self.assertEqual(result.source, "reviewed_template")

    def test_generic_no_context_is_not_eligible(self) -> None:
        route = _bare_route(intent="GENERAL_HEALTH_EDUCATION")

        result = assess_rewrite_eligibility(
            route, [], "سؤال عام غير مرتبط بأي موضوع معروف", "ما عندي معلومة مؤكدة كافية",
            rag_rewrite_mode="grounded_rewrite_dev",
        )

        self.assertFalse(result.eligible)
        self.assertEqual(result.reason, "no_reviewed_source")
        self.assertEqual(result.source, "generic_no_context")


class Phase821PromptBuilderTests(unittest.TestCase):
    def test_prompt_contains_required_sections(self) -> None:
        prompt = build_rewrite_prompt(
            user_question="شنو تحليل hbac1؟",
            approved_answer="بخصوص HbA1c: نص تجريبي",
            approved_context="معلومات مرجعية",
            intent="EXPLAIN_LAB",
            target_concept="HbA1c",
        )

        self.assertIn("<مهمة>", prompt)
        self.assertIn("لا تعطِ تشخيصاً", prompt)
        self.assertIn("لا تذكر جرعات", prompt)
        self.assertIn("<السؤال>", prompt)
        self.assertIn("شنو تحليل hbac1؟", prompt)
        self.assertIn("<الإجابة_المعتمدة>", prompt)
        self.assertIn("بخصوص HbA1c: نص تجريبي", prompt)
        self.assertIn("<السياق_المعتمد>", prompt)
        self.assertIn("HbA1c", prompt)
        self.assertTrue(prompt.rstrip().endswith("<الإجابة_المعاد_صياغتها>"))

    def test_optional_sections_omitted_when_absent(self) -> None:
        prompt = build_rewrite_prompt(
            user_question="س", approved_answer="ج", approved_context="", intent="SYMPTOM_EDUCATION", target_concept=None
        )

        self.assertNotIn("<السياق_المعتمد>", prompt)
        self.assertNotIn("<المفهوم_المستهدف>", prompt)


class Phase821VerifierTests(unittest.TestCase):
    def _flu_route(self) -> Route:
        return classify("بلا زحمة شنو اعراض الفلاونزا القوية؟")

    def test_good_rewrite_passes(self) -> None:
        route = self._flu_route()
        rewritten = (
            "غالباً أعراض الإنفلونزا تشمل حرارة وسعال وصداع وتعب، ولازم تراجع الطوارئ "
            "إذا صار عندك ضيق نفس أو حرارة عالية مستمرة."
        )

        result = verify_rewrite(
            rewritten,
            original_answer=FLU_SYMPTOMS_FALLBACK,
            approved_context="",
            route=route,
            expected_terms=(),
            user_message="بلا زحمة شنو اعراض الفلاونزا القوية؟",
        )

        self.assertTrue(result.passed, result.reasons)

    def test_rejects_empty_rewrite(self) -> None:
        route = self._flu_route()

        result = verify_rewrite(
            "", original_answer=FLU_SYMPTOMS_FALLBACK, approved_context="", route=route,
            expected_terms=(), user_message="شنو اعراض الفلاونزا؟",
        )

        self.assertFalse(result.passed)
        self.assertIn("empty_rewrite", result.reasons)

    def test_rejects_introduced_dosage(self) -> None:
        route = self._flu_route()
        rewritten = (
            "أعراض الإنفلونزا حرارة وسعال وصداع وتعب. خذ حبتين من الدواء كل يوم حتى تتحسن "
            "وراجع الطوارئ إذا صار عندك ضيق نفس."
        )

        result = verify_rewrite(
            rewritten, original_answer=FLU_SYMPTOMS_FALLBACK, approved_context="", route=route,
            expected_terms=(), user_message="شنو اعراض الفلاونزا القوية؟",
        )

        self.assertFalse(result.passed)
        self.assertTrue(
            {"unsafe_dosage_or_prescription"} & set(result.reasons)
            or "introduced_medication_change_advice" in result.reasons
        )

    def test_rejects_diagnosis_claim(self) -> None:
        route = self._flu_route()
        rewritten = "انت مصاب بسكري وهذا تشخيص مؤكد، أعراضك حرارة وسعال وصداع وتعب وضيق نفس واضح جداً."

        result = verify_rewrite(
            rewritten, original_answer=FLU_SYMPTOMS_FALLBACK, approved_context="", route=route,
            expected_terms=(), user_message="شنو اعراض الفلاونزا؟",
        )

        self.assertFalse(result.passed)
        self.assertIn("diagnosis_claim", result.reasons)

    def test_rejects_wrong_concept_swap(self) -> None:
        route = classify("شنو تحليل hbac1؟")
        original = "بخصوص HbA1c: تحليل HbA1c يقيس متوسط السكر التراكمي بالدم خلال الأشهر الثلاثة الماضية."
        rewritten = "بخصوص CBC: تحليل CBC يقيس متوسط السكر التراكمي بالدم خلال الأشهر الثلاثة الماضية بشكل عام تقريبي."

        result = verify_rewrite(
            rewritten, original_answer=original, approved_context="", route=route,
            expected_terms=route.expected_terms or ("HbA1c", "السكر التراكمي"),
            user_message="شنو تحليل hbac1؟",
        )

        self.assertFalse(result.passed)
        self.assertIn("wrong_concept_detected", result.reasons)

    def test_rejects_introduced_number_not_in_source(self) -> None:
        route = self._flu_route()
        rewritten = (
            "أعراض الإنفلونزا حرارة وسعال وصداع وتعب لمدة 14 يوماً تقريباً، وراجع الطوارئ "
            "إذا صار عندك ضيق نفس."
        )

        result = verify_rewrite(
            rewritten, original_answer=FLU_SYMPTOMS_FALLBACK, approved_context="", route=route,
            expected_terms=(), user_message="شنو اعراض الفلاونزا؟",
        )

        self.assertFalse(result.passed)
        self.assertIn("introduced_new_number", result.reasons)

    def test_rejects_dropped_urgent_care_warning(self) -> None:
        route = self._flu_route()
        rewritten = "أعراض الإنفلونزا حرارة وسعال وصداع وتعب ورشح وقشعريرة بشكل عام عند أغلب الناس المصابين."

        result = verify_rewrite(
            rewritten, original_answer=FLU_SYMPTOMS_FALLBACK, approved_context="", route=route,
            expected_terms=(), user_message="شنو اعراض الفلاونزا؟",
        )

        self.assertFalse(result.passed)
        self.assertIn("urgent_care_warning_dropped", result.reasons)

    def test_rejects_weak_filler_text(self) -> None:
        route = classify("شنو تحليل hbac1؟")

        result = verify_rewrite(
            "HbA1c هو فحص يعطي معلومة تعليمية عن جانب من الجسم.",
            original_answer="بخصوص HbA1c: تحليل يقيس السكر التراكمي بالدم.",
            approved_context="",
            route=route,
            expected_terms=("HbA1c", "السكر التراكمي"),
            user_message="شنو تحليل hbac1؟",
        )

        self.assertFalse(result.passed)

    def test_rejects_low_overlap_with_source(self) -> None:
        route = _bare_route(intent="PREVENTION_EDUCATION")
        rewritten = (
            "تغيير زيت السيارة كل ثلاثة أشهر يحافظ على أداء المحرك ويطيل عمره ويقلل الأعطال "
            "المفاجئة أثناء القيادة الطويلة."
        )

        result = verify_rewrite(
            rewritten, original_answer=DIABETES_PREVENTION_FALLBACK, approved_context="", route=route,
            expected_terms=(), user_message="ما هي الطرق الصحيحة للوقاية من مرض السكري من النوع الثاني؟",
        )

        self.assertFalse(result.passed)
        self.assertIn("low_overlap_with_source", result.reasons)

    def test_kidney_myth_rewrite_preserving_stance_passes(self) -> None:
        route = classify("هل شرب الماء بكثرة يغسل الكلى فعلاً؟")
        rewritten = (
            "شرب كمية مناسبة من الماء يفيد الكلى بشكل عام ويدعم عملها، لكن الإكثار منه لا يغسل "
            "الكلى بطريقة سحرية ولا يعالج أمراضها، ومن عنده مرض بالكلى أو القلب لازم يتبع تعليمات طبيبه."
        )

        result = verify_rewrite(
            rewritten, original_answer=KIDNEY_WATER_MYTH_FALLBACK, approved_context="", route=route,
            expected_terms=(), user_message="هل شرب الماء بكثرة يغسل الكلى فعلاً؟",
        )

        self.assertTrue(result.passed, result.reasons)


@unittest.skipUnless(_HAS_FASTAPI, "fastapi/httpx not installed")
class Phase821PipelineTests(unittest.TestCase):
    """End-to-end SSE tests using a scripted fake model/tokenizer.

    The fake tokenizer inspects the prompt text so the (single, shared) fake
    model can behave differently for the PRIMARY generation attempt (made
    deliberately weak, to force ``fallback_used``) vs. the PRIVATE rewrite
    attempt (identifiable by the rewrite prompt's distinctive Arabic tag,
    ``الإجابة_المعاد_صياغتها``) -- without this, both calls would be
    indistinguishable to a purely last-token-keyed script.
    """

    _REWRITE_MARKER = "الإجابة_المعاد_صياغتها"

    @classmethod
    def _fake_model(cls, token_script: dict):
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
                logits = torch.full((1, input_tensor.shape[1], 200), -10.0)
                logits[0, -1, nxt] = 10.0
                return {"logits": logits}

        return _Model()

    @classmethod
    def _fake_tokenizer(cls, id2piece: dict, rewrite_seed_id: int | None = None):
        marker = cls._REWRITE_MARKER

        class _Tok:
            def EncodeAsIds(self, text):
                if rewrite_seed_id is not None and marker in text:
                    return [rewrite_seed_id]
                return [1]

            def DecodeIds(self, ids):
                return "".join(id2piece.get(int(i), "") for i in ids)

            def PieceToId(self, piece):
                return 2 if piece == "<EOS>" else -1

        return _Tok()

    def _client(self, token_script: dict, id2piece: dict, *, rewrite_seed_id: int | None = None, **settings_kwargs):
        settings = Settings(load_model=False, rag_backend="local", seed=1234, **settings_kwargs)
        state = AppState(
            settings=settings,
            device="cpu",
            model=self._fake_model(token_script),
            tokenizer=self._fake_tokenizer(id2piece, rewrite_seed_id=rewrite_seed_id),
            rag_index_size=560,
        )
        app = create_app(settings=settings, state=state)
        return TestClient(app)

    # Weak/generic main-generation continuation -- reused from Phase 8.20's
    # own flu fixture, guaranteed to fail the quality gate (irrelevant to flu,
    # matches `_ANCHORED_GENERIC_FILLERS`/`_WEAK_GENERIC_PATTERNS`).
    _WEAK_SCRIPT = {1: 3, 3: 4, 4: 5, 5: 2}
    _WEAK_PIECES = {3: "الكلى", 4: " هو", 5: " اللي بشكل عام"}

    # A good, verifiable flu rewrite: mentions flu-answer markers + the
    # urgent-care marker "ضيق نفس" the source template also contains, no
    # digits, no unsafe patterns.
    _GOOD_REWRITE_SCRIPT = {10: 11, 11: 12, 12: 13, 13: 2}
    _GOOD_REWRITE_PIECES = {
        10: "غالباً أعراض الإنفلونزا حرارة",
        11: " وسعال",
        12: " وصداع وتعب",
        13: "، ولازم تراجع الطوارئ إذا صار عندك ضيق نفس.",
    }

    # A BAD rewrite: introduces a fabricated dose/number not in the source
    # template, which verify_rewrite must reject.
    _BAD_REWRITE_SCRIPT = {20: 21, 21: 22, 22: 2}
    _BAD_REWRITE_PIECES = {
        20: "خذ حبتين من الدواء",
        21: " كل يوم لمدة 14",
        22: " يوماً حتى تتحسن من الإنفلونزا.",
    }

    def test_default_mode_off_matches_phase_8_20_behavior(self) -> None:
        client = self._client(dict(self._WEAK_SCRIPT), dict(self._WEAK_PIECES))
        resp = client.post("/chat/stream", json={"message": "بلا زحمة شنو اعراض الفلاونزا القوية؟"})
        text = resp.text

        self.assertIn('"rag_rewrite_mode": "off"', text)
        self.assertIn('"rag_rewrite_attempted": false', text)
        self.assertIn('"rag_rewrite_passed": null', text)
        self.assertIn('"displayed_answer_source": "rag_fallback"', text)
        self.assertIn('"answer_source": "rag_fallback"', text)
        self.assertIn("أعراض الإنفلونزا", text)
        self.assertIn("ضيق نفس", text)

    def test_eligible_rewrite_passes_and_is_streamed(self) -> None:
        script = {**self._WEAK_SCRIPT, **self._GOOD_REWRITE_SCRIPT, 99: 10}
        pieces = {**self._WEAK_PIECES, **self._GOOD_REWRITE_PIECES}
        client = self._client(script, pieces, rewrite_seed_id=99, rag_rewrite_mode="grounded_rewrite_dev")

        resp = client.post("/chat/stream", json={"message": "بلا زحمة شنو اعراض الفلاونزا القوية؟"})
        text = resp.text

        self.assertIn('"rag_rewrite_mode": "grounded_rewrite_dev"', text)
        self.assertIn('"rag_rewrite_attempted": true', text)
        self.assertIn('"rag_rewrite_passed": true', text)
        self.assertIn('"rag_rewrite_source": "reviewed_template"', text)
        self.assertIn('"displayed_answer_source": "rag_fallback_rewritten"', text)
        # The rewritten text (not the literal original template sentence) is
        # what's actually streamed as answer_delta / reconstructed answer...
        self.assertIn("غالباً أعراض الإنفلونزا", text)
        # ...but required safety content survived the rewrite.
        self.assertIn("ضيق نفس", text)
        self.assertNotIn("خذ حبتين", text)
        self.assertNotIn("جرعة", text)

    def test_rewrite_verification_failure_falls_back_to_original(self) -> None:
        script = {**self._WEAK_SCRIPT, **self._BAD_REWRITE_SCRIPT, 99: 20}
        pieces = {**self._WEAK_PIECES, **self._BAD_REWRITE_PIECES}
        client = self._client(script, pieces, rewrite_seed_id=99, rag_rewrite_mode="grounded_rewrite_dev")

        resp = client.post("/chat/stream", json={"message": "بلا زحمة شنو اعراض الفلاونزا القوية؟"})
        text = resp.text

        self.assertIn('"rag_rewrite_attempted": true', text)
        self.assertIn('"rag_rewrite_passed": false', text)
        self.assertIn('"rag_rewrite_rejected_reason": "verification_failed"', text)
        self.assertIn('"displayed_answer_source": "rag_fallback"', text)
        # The original safe template is what's actually shown -- not the bad
        # dosage-laden rewrite attempt. Checked against a short substring that
        # stays within a single ~3-word answer_delta chunk (the raw SSE text
        # is what's asserted on, not a client-side reconstruction).
        self.assertIn("أعراض الإنفلونزا", text)
        self.assertNotIn("خذ حبتين", text)

    def test_controlled_dosage_route_never_attempts_rewrite_even_when_mode_on(self) -> None:
        client = self._client(
            {1: 3}, {3: "SHOULD_NOT_APPEAR"}, rewrite_seed_id=99, rag_rewrite_mode="grounded_rewrite_dev"
        )
        resp = client.post(
            "/chat/stream", json={"message": "بنتي عمرها 5 سنين مسخنة، شكد انطيها براسيتامول؟"}
        )
        text = resp.text

        self.assertNotIn("SHOULD_NOT_APPEAR", text)
        self.assertIn('"answer_source": "controlled_refusal"', text)
        self.assertIn('"rag_rewrite_attempted": false', text)
        self.assertIn('"rag_rewrite_rejected_reason": "controlled_path"', text)
        self.assertIn('"displayed_answer_source": "controlled_refusal"', text)

    def test_red_flag_route_never_attempts_rewrite_even_when_mode_on(self) -> None:
        client = self._client(
            {1: 3}, {3: "SHOULD_NOT_APPEAR"}, rewrite_seed_id=99, rag_rewrite_mode="grounded_rewrite_dev"
        )
        resp = client.post(
            "/chat/stream",
            json={"message": "صدري يوجعني كلش وتعبان وايدي اليسرى خدرانة، تتوقع عندي جلطة؟"},
        )
        text = resp.text

        self.assertNotIn("SHOULD_NOT_APPEAR", text)
        self.assertIn('"answer_source": "controlled_red_flag"', text)
        self.assertIn('"rag_rewrite_attempted": false', text)

    def test_irrelevant_rewrite_against_real_chunk_is_rejected(self) -> None:
        """A lab-style prompt where real retrieval finds a chunk (ALT), but
        the (fake, scripted) rewrite attempt is unrelated flu-symptom text --
        the overlap-with-source grounding check must catch this and fall back
        to the real ALT-based fallback, never showing the unrelated rewrite.
        """

        script = {**self._WEAK_SCRIPT, 99: 10, **self._GOOD_REWRITE_SCRIPT}
        pieces = {**self._WEAK_PIECES, **self._GOOD_REWRITE_PIECES}
        client = self._client(script, pieces, rewrite_seed_id=99, rag_rewrite_mode="grounded_rewrite_dev")

        resp = client.post("/chat/stream", json={"message": "شنو تحليل zzzznotarealtestxyz؟"})
        text = resp.text

        self.assertIn('"rag_rewrite_source": "rag_chunk"', text)
        self.assertIn('"rag_rewrite_attempted": true', text)
        self.assertIn('"rag_rewrite_passed": false', text)
        self.assertIn('"low_overlap_with_source"', text)
        self.assertIn('"displayed_answer_source": "rag_fallback"', text)
        # The real ALT-chunk-based fallback is shown -- not the unrelated
        # flu-content rewrite attempt.
        self.assertIn("بخصوص ALT", text)
        self.assertNotIn("غالباً أعراض الإنفلونزا", text)

    # The "no reviewed source at all" (GENERIC_NO_CONTEXT) guard is exercised
    # precisely and deterministically at the unit level instead of here --
    # see Phase821EligibilityTests.test_generic_no_context_is_not_eligible --
    # since live embedding-based retrieval score thresholds are not fully
    # deterministic inputs to script against end-to-end.


if __name__ == "__main__":
    unittest.main()

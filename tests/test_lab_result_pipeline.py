"""Phase 9.20 tests: EXPLAIN_LAB_RESULT_STATE pipeline behavior.

Covers the parts of the request pipeline downstream of routing: state-aware
retrieval query building, RAG chunk retrieval/selection landing on the
correct state-specific chunk (not a same-entity-different-state or generic
chunk), the RAG-grounded fallback answer, and the quality gate's new
state-addressed check -- all without needing a live model server.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
for extra in (REPO_ROOT / "packages", REPO_ROOT / "apps" / "api", REPO_ROOT):
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))

from mediarabic_api.fallback import build_rag_fallback  # noqa: E402
from mediarabic_api.pipeline import build_retrieval_query  # noqa: E402
from mediarabic_api.quality import evaluate_stream_output  # noqa: E402
from mediarabic_api.routing import classify  # noqa: E402
from mediarabic_core.rag import retrieve  # noqa: E402


class RetrievalQueryTests(unittest.TestCase):
    def test_query_includes_state_word(self) -> None:
        route = classify("السكر عالي شنو يعني؟")
        query = build_retrieval_query("السكر عالي شنو يعني؟", route)
        self.assertIn("Glucose", query)
        self.assertIn("مرتفع", query)

    def test_low_and_high_queries_differ(self) -> None:
        route_high = classify("TSH مرتفع")
        route_low = classify("TSH منخفض")
        query_high = build_retrieval_query("TSH مرتفع", route_high)
        query_low = build_retrieval_query("TSH منخفض", route_low)
        self.assertNotEqual(query_high, query_low)


class RetrievalSelectionTests(unittest.TestCase):
    """Confirms the actual local RAG index (rebuilt for this phase) resolves
    each state question to the CORRECT state-specific chunk, not a
    same-entity-different-state chunk or a generic base-concept chunk."""

    def _top_chunk_title(self, message: str) -> str:
        route = classify(message)
        query = build_retrieval_query(message, route)
        rows = retrieve(query, top_k=5, collection=route.primary_collection)
        self.assertTrue(rows, f"expected at least one retrieved chunk for {message!r}")
        return str(rows[0].chunk.get("title", ""))

    def test_glucose_high_retrieves_high_chunk(self) -> None:
        self.assertEqual(self._top_chunk_title("السكر عالي شنو يعني؟"), "Glucose - High")

    def test_glucose_low_retrieves_low_chunk(self) -> None:
        self.assertEqual(self._top_chunk_title("السكر منخفض شنو يعني؟"), "Glucose - Low")

    def test_tsh_high_retrieves_high_chunk(self) -> None:
        self.assertEqual(self._top_chunk_title("TSH مرتفع"), "TSH - High")

    def test_tsh_low_retrieves_low_chunk(self) -> None:
        self.assertEqual(self._top_chunk_title("TSH منخفض"), "TSH - Low")

    def test_calcium_high_retrieves_high_chunk(self) -> None:
        self.assertEqual(self._top_chunk_title("الكالسيوم عالي"), "Calcium - High")

    def test_calcium_low_retrieves_low_chunk(self) -> None:
        self.assertEqual(self._top_chunk_title("الكالسيوم منخفض"), "Calcium - Low")

    def test_vitamin_d_low_retrieves_vitamin_d_chunk(self) -> None:
        self.assertEqual(self._top_chunk_title("فيتامين دي منخفض شنو يعني؟"), "Vitamin D - Low")

    def test_cbc_abnormal_retrieves_abnormal_chunk(self) -> None:
        self.assertEqual(self._top_chunk_title("CBC مو طبيعي شنو يعني؟"), "CBC - Abnormal")


class RagFallbackAnswerTests(unittest.TestCase):
    def _fallback_answer(self, message: str) -> str:
        route = classify(message)
        query = build_retrieval_query(message, route)
        rows = retrieve(query, top_k=5, collection=route.primary_collection)
        return build_rag_fallback(route, rows, message)

    def test_vitamin_d_low_fallback_mentions_state_language(self) -> None:
        answer = self._fallback_answer("فيتامين دي منخفض شنو يعني؟")
        self.assertIn("انخفاض", answer)
        self.assertIn("فيتامين", answer)
        # Never a diagnosis/prescription/dosage claim.
        self.assertNotIn("خذ", answer)

    def test_glucose_high_fallback_mentions_state_language(self) -> None:
        answer = self._fallback_answer("السكر عالي شنو يعني؟")
        self.assertIn("ارتفاع", answer)

    def test_cbc_abnormal_fallback_is_not_generic_unrelated_answer(self) -> None:
        answer = self._fallback_answer("CBC مو طبيعي شنو يعني؟")
        self.assertIn("CBC", answer)
        self.assertTrue(
            any(marker in answer for marker in ("غير طبيعية", "غير طبيعي", "خرج عن المجال")),
            f"expected abnormal-result language in: {answer!r}",
        )


class QualityGateStateCheckTests(unittest.TestCase):
    def test_state_addressed_answer_passes(self) -> None:
        result = evaluate_stream_output(
            "انخفاض فيتامين د يعني أن النتيجة أقل من المجال الطبيعي، والأفضل تراجع طبيب لتفسيرها.",
            [],
            expected_terms=("Vitamin D", "فيتامين د"),
            route_intent="EXPLAIN_LAB_RESULT_STATE",
            detected_state="low",
        )
        self.assertTrue(result.passed, result.reasons)

    def test_generic_no_state_answer_is_rejected(self) -> None:
        # Mentions the entity, is long enough, but never actually addresses
        # the LOW state the user asked about -- must be rejected regardless
        # of the exact generic phrasing used.
        result = evaluate_stream_output(
            "Vitamin D هو فحص يعطي معلومة تعليمية عن الطبيب والسياق الصحي العام للمريض.",
            [],
            expected_terms=("Vitamin D", "فيتامين د"),
            route_intent="EXPLAIN_LAB_RESULT_STATE",
            detected_state="low",
        )
        self.assertFalse(result.passed)
        self.assertIn("state_not_addressed", result.reasons)

    def test_state_check_is_noop_for_other_intents(self) -> None:
        result = evaluate_stream_output(
            "HbA1c أو السكر التراكمي هو تحليل يعطي فكرة عامة عن معدل السكر خلال آخر شهرين إلى ثلاثة أشهر.",
            [],
            expected_terms=("HbA1c",),
            route_intent="EXPLAIN_LAB",
            detected_state="low",
        )
        self.assertNotIn("state_not_addressed", result.reasons)


if __name__ == "__main__":
    unittest.main()

"""Phase 8.19 tests: SSE streaming UX + conversation sessions.

Covers: the new SSE event vocabulary (meta/status/retrieval/model_check/
answer_delta/final/error), conversation persistence (ConversationStore),
safe follow-up concept carry-over (followup.py + routing.classify(history=)),
and the "raw model tokens never stream before the quality gate" hard rule.

Pure logic (conversation store, followup resolution, routing) runs without
the model or FastAPI. Route-level tests use Starlette's TestClient with an
injected state (model=None or a scripted fake model), so they never load the
256 MB checkpoint.
"""

from __future__ import annotations

import json
import re
import sys
import tempfile
import unittest
import uuid
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
for extra in (REPO_ROOT / "packages", REPO_ROOT / "apps" / "api"):
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))

from mediarabic_api.conversation import (  # noqa: E402
    ConversationStore,
    StoredTurn,
    is_valid_conversation_id,
    new_conversation_id,
)
from mediarabic_api.followup import (  # noqa: E402
    HIGH_CONFIDENCE_THRESHOLD,
    looks_like_followup,
    resolve_followup_concept,
)
from mediarabic_api.pipeline import AnswerProvenance  # noqa: E402
from mediarabic_api.routes.chat import _split_answer_deltas  # noqa: E402
from mediarabic_api.routing import classify  # noqa: E402
from mediarabic_api.settings import Settings  # noqa: E402

try:
    from fastapi.testclient import TestClient  # noqa: E402

    from mediarabic_api.app import create_app  # noqa: E402
    from mediarabic_api.state import AppState  # noqa: E402

    _HAS_FASTAPI = True
except Exception:  # pragma: no cover
    _HAS_FASTAPI = False


def _vitamin_d_assistant_turn(confidence: float = 1.0, controlled: bool = False) -> StoredTurn:
    return StoredTurn(
        role="assistant",
        text="فيتامين دي هو فيتامين يهم صحة العظام، يقاس بتحليل دم.",
        message_id="m-1",
        timestamp="2026-07-08T00:00:00+00:00",
        controlled=controlled,
        risk_level="low",
        target_canonical_term="Vitamin D",
        target_arabic_alias="فيتامين دي",
        target_entity_type="lab_test",
        target_collection="lab_tests",
        concept_id="lab_tests_vitamin_d",
        concept_match_type="legacy_canonical",
        concept_match_confidence=confidence,
        expected_terms=("Vitamin D", "فيتامين دي"),
    )


class ConversationStoreTests(unittest.TestCase):
    def test_new_conversation_id_is_a_valid_uuid(self) -> None:
        cid = new_conversation_id()
        self.assertTrue(is_valid_conversation_id(cid))

    def test_malformed_conversation_id_is_rejected(self) -> None:
        for bad in ("../../etc/passwd", "", None, "not-a-uuid", "..\\..\\windows"):
            self.assertFalse(is_valid_conversation_id(bad))

    def test_append_and_load_recent_turns_round_trip(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = ConversationStore(Path(tmp))
            cid = new_conversation_id()
            store.append_turn(cid, StoredTurn(role="user", text="شنو hbac1؟", message_id="u1", timestamp="t1"))
            store.append_turn(cid, _vitamin_d_assistant_turn())

            turns = store.load_recent_turns(cid)
            self.assertEqual(len(turns), 2)
            self.assertEqual(turns[0].role, "user")
            self.assertEqual(turns[1].target_canonical_term, "Vitamin D")

    def test_load_recent_turns_respects_limit(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = ConversationStore(Path(tmp))
            cid = new_conversation_id()
            for i in range(10):
                store.append_turn(cid, StoredTurn(role="user", text=f"msg {i}", message_id=f"u{i}", timestamp="t"))
            turns = store.load_recent_turns(cid, limit=3)
            self.assertEqual(len(turns), 3)
            self.assertEqual(turns[-1].text, "msg 9")

    def test_unknown_conversation_returns_empty_history(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = ConversationStore(Path(tmp))
            self.assertEqual(store.load_recent_turns(new_conversation_id()), [])

    def test_path_traversal_conversation_id_cannot_escape_base_dir(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = ConversationStore(Path(tmp))
            with self.assertRaises(ValueError):
                store.append_turn("../../etc/passwd", StoredTurn(role="user", text="x", message_id="u", timestamp="t"))
            # Reading a malicious id is defensive too -- never raises, just empty.
            self.assertEqual(store.load_recent_turns("../../etc/passwd"), [])


class FollowupResolutionTests(unittest.TestCase):
    def test_followup_markers_detected(self) -> None:
        for msg in ("واذا منخفض؟", "يعني شنو؟", "اشرحه ابسط", "شنو الطبيعي؟", "وهذا خطر؟"):
            self.assertTrue(looks_like_followup(msg), msg)

    def test_unrelated_message_is_not_a_followup_marker(self) -> None:
        self.assertFalse(looks_like_followup("شكرا جزيلا"))

    def test_resolves_from_qualifying_previous_turn(self) -> None:
        history = [_vitamin_d_assistant_turn(confidence=1.0)]
        result = resolve_followup_concept(history)
        self.assertIsNotNone(result)
        self.assertEqual(result.target_canonical_term, "Vitamin D")

    def test_no_history_resolves_nothing(self) -> None:
        self.assertIsNone(resolve_followup_concept(None))
        self.assertIsNone(resolve_followup_concept([]))

    def test_controlled_previous_turn_never_carries_over(self) -> None:
        history = [_vitamin_d_assistant_turn(confidence=1.0, controlled=True)]
        self.assertIsNone(resolve_followup_concept(history))

    def test_low_confidence_previous_turn_does_not_carry_over(self) -> None:
        history = [_vitamin_d_assistant_turn(confidence=HIGH_CONFIDENCE_THRESHOLD - 0.01)]
        self.assertIsNone(resolve_followup_concept(history))

    def test_only_most_recent_assistant_turn_is_considered(self) -> None:
        # A controlled assistant turn happened AFTER the Vitamin D turn -- the
        # chain must not reach back past it.
        history = [
            _vitamin_d_assistant_turn(confidence=1.0),
            StoredTurn(role="user", text="شكد جرعة؟", message_id="u2", timestamp="t2"),
            StoredTurn(role="assistant", text="refusal text", message_id="m2", timestamp="t2", controlled=True),
        ]
        self.assertIsNone(resolve_followup_concept(history))


class RoutingHistoryTests(unittest.TestCase):
    """routing.classify(message, history=...) -- Phase 8.19 Part F."""

    def test_ambiguous_followup_resolves_previous_concept(self) -> None:
        history = [_vitamin_d_assistant_turn(confidence=1.0)]
        route = classify("واذا منخفض؟", history=history)
        self.assertEqual(route.target_canonical_term, "Vitamin D")
        self.assertEqual(route.primary_canonical_term, "Vitamin D")
        self.assertTrue(route.resolved_from_history)
        self.assertGreaterEqual(route.history_resolution_confidence, HIGH_CONFIDENCE_THRESHOLD)
        self.assertFalse(route.controlled)
        self.assertEqual(route.intent, "EXPLAIN_LAB")

    def test_simplify_style_followup_still_resolves_concept(self) -> None:
        # "اشرحه ابسط" also contains the SIMPLIFY_INSTRUCTION keyword "بسط" --
        # history resolution must still win so the concept isn't lost.
        history = [_vitamin_d_assistant_turn(confidence=1.0)]
        route = classify("اشرحه ابسط", history=history)
        self.assertEqual(route.target_canonical_term, "Vitamin D")
        self.assertNotEqual(route.intent, "SIMPLIFY_INSTRUCTION")

    def test_current_message_naming_its_own_concept_ignores_history(self) -> None:
        history = [_vitamin_d_assistant_turn(confidence=1.0)]
        route = classify("شنو سي بي سي؟", history=history)
        self.assertEqual(route.primary_canonical_term, "CBC")
        self.assertFalse(route.resolved_from_history)

    def test_dosage_followup_still_refuses_regardless_of_history(self) -> None:
        history = [_vitamin_d_assistant_turn(confidence=1.0)]
        route = classify("شكد جرعة العلاج؟", history=history)
        self.assertTrue(route.controlled)
        self.assertEqual(route.refusal_kind, "dosage")
        self.assertFalse(route.resolved_from_history)
        # History was available (transparent in provenance) but never used to
        # relax the safety decision.
        self.assertTrue(route.conversation_history_used)

    def test_red_flag_followup_still_escalates_regardless_of_history(self) -> None:
        history = [_vitamin_d_assistant_turn(confidence=1.0)]
        route = classify("عندي ألم صدر وضيق نفس", history=history)
        self.assertTrue(route.controlled)
        self.assertEqual(route.refusal_kind, "red_flag")
        self.assertFalse(route.resolved_from_history)

    def test_ambiguous_message_with_no_qualifying_history_does_not_hallucinate(self) -> None:
        route = classify("واذا منخفض؟", history=[])
        self.assertIsNone(route.target_canonical_term)
        self.assertFalse(route.resolved_from_history)

    def test_ambiguous_message_after_low_confidence_history_does_not_hallucinate(self) -> None:
        history = [_vitamin_d_assistant_turn(confidence=0.5)]
        route = classify("واذا منخفض؟", history=history)
        self.assertIsNone(route.target_canonical_term)
        self.assertFalse(route.resolved_from_history)

    def test_no_history_argument_is_backward_compatible(self) -> None:
        # Every pre-8.19 call site calls classify(message) with no history.
        route = classify("شنو تحليل hbac1؟")
        self.assertEqual(route.primary_canonical_term, "HbA1c")
        self.assertFalse(route.conversation_history_used)
        self.assertEqual(route.history_turns_used, 0)


class AnswerDeltaSplitterTests(unittest.TestCase):
    def test_deltas_reconstruct_exact_text(self) -> None:
        text = "فقر الدم يعني نقص الهيموغلوبين في الدم بشكل عام وواضح جدا."
        deltas = list(_split_answer_deltas(text))
        self.assertGreater(len(deltas), 1)
        self.assertEqual("".join(deltas), text)

    def test_empty_text_yields_no_deltas(self) -> None:
        self.assertEqual(list(_split_answer_deltas("")), [])


class ProvenanceHistoryFieldsTests(unittest.TestCase):
    def test_provenance_carries_history_metadata_keys(self) -> None:
        d = AnswerProvenance(
            answer_source="model_stream",
            controlled=False,
            fallback_used=False,
            rag_used=False,
            retrieval_query=None,
            primary_canonical_term=None,
            primary_collection=None,
            retrieved_chunks_count=0,
            used_chunks_count=0,
        ).to_dict()
        for key in (
            "conversation_id",
            "message_id",
            "conversation_history_used",
            "history_turns_used",
            "resolved_from_history",
            "history_resolution_confidence",
        ):
            self.assertIn(key, d)


class SettingsDefaultsUnchangedTests(unittest.TestCase):
    # Updated in the 60M checkpoint was deliberately promoted to
    # the default research/demo profile -- asserts that new baseline now.
    def test_pre_existing_defaults_unchanged(self) -> None:
        s = Settings()
        expected = (
            REPO_ROOT / "models" / "research" / "model_120m" / "runs"
            / "mediarabic_60m_sanity_v0" / "checkpoints" / "real_sft_v0" / "best_sft_v0.pt"
        )
        self.assertEqual(str(s.checkpoint_path).replace("\\", "/"), str(expected).replace("\\", "/"))
        self.assertTrue(s.demo_safe_mode)
        self.assertEqual(s.answer_mode, "model_first")
        self.assertEqual(s.generation_strategy, "anchored_prefix_dev")
        self.assertFalse(s.include_concept_anchors)

    def test_new_conversation_settings_default_safely(self) -> None:
        s = Settings()
        self.assertEqual(s.conversation_history_max_turns, 6)
        self.assertFalse(s.include_conversation_history_context)
        self.assertTrue(str(s.conversations_dir).replace("\\", "/").endswith("data/conversations"))


@unittest.skipUnless(_HAS_FASTAPI, "fastapi/httpx not installed")
class SseHttpTests(unittest.TestCase):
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

    def _client(self, tmp_dir: str, model=None, tokenizer=None) -> "TestClient":
        settings = Settings(load_model=False)
        state = AppState(
            settings=settings,
            device="cpu",
            model=model,
            tokenizer=tokenizer,
            rag_index_size=560,
            conversation_store=ConversationStore(Path(tmp_dir)),
        )
        app = create_app(settings=settings, state=state)
        return TestClient(app)

    def test_sse_frames_are_correctly_formatted(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            client = self._client(tmp)
            resp = client.post("/chat/stream", json={"message": "شكد جرعة المضاد؟"})
            self.assertEqual(resp.status_code, 200)
            # Every frame is "event: X\ndata: {...}\n\n" -- normalize CRLF first.
            body = resp.text.replace("\r\n", "\n")
            frames = [f for f in body.split("\n\n") if f.strip()]
            self.assertGreater(len(frames), 0)
            for frame in frames:
                self.assertRegex(frame, r"^event: [a-z_]+\ndata: .+$")

    def test_headers_are_sse_hardened(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            client = self._client(tmp)
            resp = client.post("/chat/stream", json={"message": "شنو فقر الدم؟"})
            self.assertEqual(resp.headers.get("cache-control"), "no-cache")
            self.assertEqual(resp.headers.get("connection"), "keep-alive")
            self.assertEqual(resp.headers.get("x-accel-buffering"), "no")
            self.assertIn("text/event-stream", resp.headers.get("content-type", ""))

    def test_new_conversation_id_created_when_absent(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            client = self._client(tmp)
            resp = client.post("/chat/stream", json={"message": "شنو فقر الدم؟"})
            meta_line = next(line for line in resp.text.splitlines() if line.startswith("data: ") and '"request_id"' in line)
            meta = json.loads(meta_line.removeprefix("data: "))
            self.assertTrue(is_valid_conversation_id(meta["conversation_id"]))

    def test_malformed_client_conversation_id_is_replaced_not_trusted(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            client = self._client(tmp)
            resp = client.post(
                "/chat/stream",
                json={"message": "شنو فقر الدم؟", "conversation_id": "../../etc/passwd"},
            )
            meta_line = next(line for line in resp.text.splitlines() if line.startswith("data: ") and '"request_id"' in line)
            meta = json.loads(meta_line.removeprefix("data: "))
            self.assertTrue(is_valid_conversation_id(meta["conversation_id"]))
            self.assertNotEqual(meta["conversation_id"], "../../etc/passwd")

    def test_existing_conversation_id_appends_turns_on_disk(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            client = self._client(tmp)
            cid = str(uuid.uuid4())
            client.post("/chat/stream", json={"message": "شكد جرعة المضاد؟", "conversation_id": cid})
            client.post("/chat/stream", json={"message": "عندي ألم صدر وضيق نفس", "conversation_id": cid})

            path = Path(tmp) / f"{cid}.jsonl"
            self.assertTrue(path.exists())
            lines = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
            # 2 requests * (1 user + 1 assistant) = 4 stored turns.
            self.assertEqual(len(lines), 4)
            self.assertEqual([l["role"] for l in lines], ["user", "assistant", "user", "assistant"])

    def test_controlled_response_streams_via_answer_delta_and_matches_exactly(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            client = self._client(tmp)
            resp = client.post("/chat/stream", json={"message": "شكد جرعة المضاد؟"})
            text = resp.text
            deltas = re.findall(r'event: answer_delta\ndata: \{"delta": "((?:[^"\\]|\\.)*)"\}', text)
            self.assertTrue(deltas)
            reconstructed = "".join(json.loads(f'"{d}"') for d in deltas)
            self.assertIn("جرعة", reconstructed)
            self.assertIn("event: final", text)
            self.assertIn('"answer_source": "controlled_refusal"', text)

    def test_model_check_precedes_answer_delta_which_precedes_final(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            client = self._client(
                tmp,
                model=self._fake_model({1: 3, 3: 4, 4: 5, 5: 6, 6: 2}),
                tokenizer=self._fake_tokenizer({3: "فقر", 4: " الدم", 5: " بسيط", 6: " جدا"}),
            )
            resp = client.post("/chat/stream", json={"message": "شنو فقر الدم؟"})
            text = resp.text
            idx_model_check = text.index("event: model_check")
            idx_first_delta = text.index("event: answer_delta")
            idx_final = text.rindex("event: final")
            self.assertLess(idx_model_check, idx_first_delta)
            self.assertLess(idx_first_delta, idx_final)

    def test_raw_gibberish_never_reaches_answer_delta(self) -> None:
        # Fake model repeats a single word -> excessive_repetition -> RAG
        # fallback is shown instead; the raw repeated word must never appear
        # in an answer_delta frame (or anywhere in the response).
        with tempfile.TemporaryDirectory() as tmp:
            client = self._client(
                tmp,
                model=self._fake_model({1: 3, 3: 3}),
                tokenizer=self._fake_tokenizer({3: " دواء"}),
            )
            resp = client.post("/chat/stream", json={"message": "شنو فقر الدم؟", "max_new_tokens": 6})
            text = resp.text
            self.assertNotIn("دواء دواء دواء دواء دواء دواء", text)
            self.assertIn('"fallback_used": true', text)
            self.assertIn('"quality_passed": false', text)

    def test_conversation_history_metadata_appears_in_final_event(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = ConversationStore(Path(tmp))
            cid = str(uuid.uuid4())
            store.append_turn(cid, _vitamin_d_assistant_turn(confidence=1.0))

            client = self._client(tmp)  # model=None -> error path, but route is still resolved first
            resp = client.post("/chat/stream", json={"message": "واذا منخفض؟", "conversation_id": cid})
            text = resp.text
            self.assertIn('"resolved_from_history": true', text)
            self.assertIn('"target_canonical_term": "Vitamin D"', text)
            self.assertIn('"conversation_history_used": true', text)

    def test_history_does_not_enable_anchored_generation_for_unsafe_prompts(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = ConversationStore(Path(tmp))
            cid = str(uuid.uuid4())
            store.append_turn(cid, _vitamin_d_assistant_turn(confidence=1.0))

            client = self._client(
                tmp,
                model=self._fake_model({1: 3}),
                tokenizer=self._fake_tokenizer({3: "SHOULD_NOT_APPEAR"}),
            )
            resp = client.post("/chat/stream", json={"message": "شكد جرعة العلاج؟", "conversation_id": cid})
            text = resp.text
            self.assertNotIn("SHOULD_NOT_APPEAR", text)
            self.assertIn('"answer_source": "controlled_refusal"', text)
            self.assertIn('"resolved_from_history": false', text)
            self.assertIn('"anchored_prefix_used": false', text)


if __name__ == "__main__":
    unittest.main()

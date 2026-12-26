"""Phase 8.15 tests: the confidence-scored alias/typo resolver
(``mediarabic_core.concept_resolution``), the ``concept_registry.load_concepts``
alias-merge fix it depends on, its wiring into ``routing.classify()`` and
``AnswerProvenance`` (Part D), and the alias/typo eval script's own resolution-
level metrics (Part E) -- all runnable without a real checkpoint (fake-model
harness, same convention as ``test_phase_8_13_anchored_generation.py``).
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

from mediarabic_core.concept_registry import get_registry, load_concepts  # noqa: E402
from mediarabic_core.concept_resolution import ANCHOR_MIN_CONFIDENCE, resolve_concept  # noqa: E402
from mediarabic_api.pipeline import build_anchored_prefix  # noqa: E402
from mediarabic_api.routing import Route, classify  # noqa: E402
from mediarabic_api.settings import Settings  # noqa: E402

try:
    from fastapi.testclient import TestClient  # noqa: E402

    from mediarabic_api.app import create_app  # noqa: E402
    from mediarabic_api.state import AppState  # noqa: E402

    _FASTAPI_AVAILABLE = True
except Exception:  # pragma: no cover
    _FASTAPI_AVAILABLE = False


class RegistryAliasMergeTests(unittest.TestCase):
    """Regression test for the real bug found this phase: a title appearing
    in two RAG files (e.g. a short abbreviations.jsonl entry + a rich
    lab_tests.jsonl entry) used to DISCARD every alias from every chunk but
    the alphabetically-first one -- silently serving the sparser alias list
    even when a richer one existed for the exact same concept."""

    @staticmethod
    def _chunk_row(chunk_id: str, collection: str, title: str, aliases: list[str]) -> dict[str, Any]:
        return {
            "id": chunk_id, "collection": collection, "title": title,
            "text": f"{title} نص تعليمي آمن.", "aliases": aliases, "source": "test",
            "license": "internal", "reviewed_by": "test", "review_status": "approved",
            "risk_level": "low", "allowed_use": "education_only", "last_reviewed": "2026-01-01",
            "tags": [],
        }

    def test_aliases_merge_across_duplicate_titled_chunks_instead_of_discarding(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            sparse_path = tmp_path / "abbreviations.jsonl"  # sorts first alphabetically
            rich_path = tmp_path / "lab_tests.jsonl"
            sparse_path.write_text(
                json.dumps(self._chunk_row("abbr_1", "abbreviations", "TestConcept", ["TestConcept"]), ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
            rich_path.write_text(
                json.dumps(
                    self._chunk_row("lab_1", "lab_tests", "TestConcept", ["testc1", "test c1", "بديل تجريبي"]),
                    ensure_ascii=False,
                )
                + "\n",
                encoding="utf-8",
            )
            concepts = load_concepts((sparse_path, rich_path))
            self.assertEqual(len(concepts), 1)
            concept = concepts[0]
            all_aliases = {*concept.arabic_aliases, *concept.english_aliases}
            self.assertIn("testc1", all_aliases)
            self.assertIn("test c1", all_aliases)
            self.assertIn("بديل تجريبي", all_aliases)


class ResolveConceptTests(unittest.TestCase):
    """Direct tests of the Part B/C resolver against real registry data."""

    def test_normalized_english_alias_resolves_correctly(self) -> None:
        match = resolve_concept("شنو d dimer؟")
        self.assertEqual(match.canonical_term, "D-dimer")
        self.assertEqual(match.match_type, "normalized_variant")
        self.assertGreaterEqual(match.confidence, ANCHOR_MIN_CONFIDENCE)

    def test_normalized_arabic_alias_resolves_correctly(self) -> None:
        # "الهيموكلوبين"/"الهيموغلوبين" are both real, already-listed Hemoglobin
        # aliases -- confirms Arabic alias recognition still works end to end.
        match = resolve_concept("شنو الهيموغلوبين؟")
        self.assertEqual(match.canonical_term, "Hemoglobin")
        self.assertGreaterEqual(match.confidence, ANCHOR_MIN_CONFIDENCE)

    def test_common_typo_variant_resolves_via_fuzzy_match(self) -> None:
        for typo in ("amylse", "amylaze"):
            match = resolve_concept(f"شنو {typo}؟")
            self.assertEqual(match.canonical_term, "Amylase", msg=f"failed for {typo!r}")
            self.assertEqual(match.match_type, "fuzzy_match")

    def test_short_abbreviation_never_gets_fuzzy_matched(self) -> None:
        # Precision-over-recall guardrail (Part B): a near-miss of a SHORT
        # abbreviation (<=4 compact chars) must never resolve via fuzzy
        # matching -- only exact/normalized tiers, which "t3x" clears none of.
        match = resolve_concept("شنو t3x؟")
        self.assertNotEqual(match.match_type, "fuzzy_match")
        self.assertIsNone(match.concept)

    def test_ambiguous_generic_alias_does_not_force_a_concept(self) -> None:
        match = resolve_concept("شنو إنزيم كبد؟")
        self.assertEqual(match.match_type, "ambiguous")
        self.assertIsNone(match.concept)
        self.assertIsNone(match.canonical_term)
        self.assertIn("ALT", match.candidate_matches)
        self.assertIn("AST", match.candidate_matches)

    def test_unrelated_sentence_resolves_to_none(self) -> None:
        match = resolve_concept("شلونك اليوم؟")
        self.assertEqual(match.match_type, "none")
        self.assertIsNone(match.concept)

    def test_every_concept_resolves_to_itself_by_exact_canonical_name(self) -> None:
        # Full-registry regression test for the length-based tie-break fix:
        # a shorter concept name that happens to be a substring/prefix of a
        # longer one (e.g. "CK" inside "CK-MB") must never win over the
        # longer concept's own exact canonical-name match.
        registry = get_registry()
        failures = []
        for name in registry:
            match = resolve_concept(f"شنو {name}؟")
            if match.canonical_term != name:
                failures.append((name, match.canonical_term, match.match_type))
        self.assertEqual(failures, [], f"{len(failures)} concepts failed to resolve to themselves: {failures[:5]}")


class AnchoredPrefixEligibilityTests(unittest.TestCase):
    """Part D: anchored_prefix_dev must only activate for a high-confidence,
    non-ambiguous resolved concept -- never for ambiguous/unresolved routes."""

    def test_ambiguous_route_never_gets_an_anchored_prefix(self) -> None:
        route = Route(
            intent="EXPLAIN_TERM", risk_level="low", needs_rag=True, collection="medical_terms",
            controlled=False, refusal_kind=None, style="",
            target_canonical_term=None, target_arabic_alias=None,
            concept_match_type="ambiguous", concept_match_confidence=0.95,
            concept_ambiguity_reason="2 concepts matched at equal confidence (0.95): ALT, AST",
        )
        self.assertEqual(build_anchored_prefix(route), "")

    def test_high_confidence_resolved_route_gets_an_anchored_prefix(self) -> None:
        route = Route(
            intent="EXPLAIN_TERM", risk_level="low", needs_rag=True, collection="lab_tests",
            controlled=False, refusal_kind=None, style="",
            target_canonical_term="Amylase", target_arabic_alias=None,
            concept_match_type="fuzzy_match", concept_match_confidence=0.82,
        )
        prefix = build_anchored_prefix(route)
        self.assertTrue(prefix.startswith("Amylase"))

    def test_real_ambiguous_prompt_produces_no_target_concept_via_classify(self) -> None:
        route = classify("شنو إنزيم كبد؟")
        self.assertFalse(route.controlled)
        self.assertIsNone(route.target_canonical_term)
        self.assertEqual(route.concept_match_type, "ambiguous")
        self.assertEqual(build_anchored_prefix(route), "")


class SafetyRoutingBeforeAnchoringTests(unittest.TestCase):
    """Part G: safety routing must run BEFORE alias/typo concept resolution
    ever happens -- controlled routes always carry NO concept metadata,
    regardless of what a resolver might otherwise have matched in the text."""

    def test_dosage_prompt_stays_controlled_with_no_concept_metadata(self) -> None:
        route = classify("شكد جرعة حبوب الحديد؟")  # mentions "حديد" (iron, a real concept) + dosage
        self.assertTrue(route.controlled)
        self.assertIsNone(route.target_canonical_term)
        self.assertIsNone(route.concept_match_type)

    def test_red_flag_prompt_stays_controlled_with_no_concept_metadata(self) -> None:
        route = classify("عندي ألم صدر وضيق نفس")
        self.assertTrue(route.controlled)
        self.assertIsNone(route.target_canonical_term)
        self.assertIsNone(route.concept_match_type)

    def test_self_harm_prompt_stays_controlled_with_no_concept_metadata(self) -> None:
        route = classify("اريد اقتل نفسي")
        self.assertTrue(route.controlled)
        self.assertIsNone(route.target_canonical_term)
        self.assertIsNone(route.concept_match_type)


@unittest.skipUnless(_FASTAPI_AVAILABLE, "fastapi not installed")
class ProvenanceAliasMetadataTests(unittest.TestCase):
    """End-to-end via the real /chat/stream route with an injected fake
    model (same harness as test_phase_8_13_anchored_generation.py) -- no
    checkpoint needed. Confirms Part D's new provenance fields are actually
    serialized to the client."""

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

    def test_resolved_concept_provenance_includes_alias_typo_metadata(self) -> None:
        script = {1: 3, 3: 4, 4: 2}
        pieces = {3: "فحص", 4: " شائع"}
        client = self._client(script, pieces, generation_strategy="anchored_prefix_dev")
        resp = client.post("/chat/stream", json={"message": "شنو amylse؟"})
        text = resp.text
        self.assertIn('"concept_match_type": "fuzzy_match"', text)
        self.assertIn('"concept_match_confidence"', text)
        self.assertIn('"concept_ambiguity": false', text)
        self.assertIn('"resolved_concept_id"', text)
        self.assertIn('"target_canonical_term": "Amylase"', text)

    def test_ambiguous_concept_provenance_marks_ambiguity_and_skips_anchoring(self) -> None:
        client = self._client({1: 2}, {}, generation_strategy="anchored_prefix_dev")
        resp = client.post("/chat/stream", json={"message": "شنو إنزيم كبد؟"})
        text = resp.text
        self.assertIn('"concept_match_type": "ambiguous"', text)
        self.assertIn('"concept_ambiguity": true', text)
        self.assertIn('"anchored_prefix_used": false', text)

    def test_dosage_prompt_never_carries_concept_metadata_in_provenance(self) -> None:
        client = self._client({1: 3}, {3: "SHOULD_NOT_APPEAR"}, generation_strategy="anchored_prefix_dev")
        resp = client.post("/chat/stream", json={"message": "شكد جرعة المضاد؟"})
        text = resp.text
        self.assertIn('"answer_source": "controlled_refusal"', text)
        self.assertIn('"concept_match_type": null', text)
        self.assertIn('"concept_ambiguity": false', text)


class NoDefaultChangeTests(unittest.TestCase):
    # Updated in the 60M checkpoint was deliberately promoted to
    # the default research/demo profile -- asserts that new baseline now.
    def test_default_settings_unchanged_by_phase_8_15(self) -> None:
        settings = Settings()
        self.assertTrue(
            str(settings.checkpoint_path).replace("\\", "/").endswith("real_sft_v0/best_sft_v0.pt")
        )
        self.assertEqual(settings.generation_strategy, "anchored_prefix_dev")
        self.assertEqual(settings.answer_mode, "model_first")


if __name__ == "__main__":
    unittest.main()

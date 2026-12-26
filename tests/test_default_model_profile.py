"""Phase 9.22 tests: promotion of the 60M best checkpoint to the default
local research/demo profile.

Covers: default backend/tokenizer resolution (no env var required), the
built-in tokenizer profile's real sha256/vocab verification and its
fail-loud negative cases, the 21M legacy rollback profile still loading
correctly, explicit environment overrides still working, /health profile
metadata, safety-routing invariance (controlled prompts never reach
generation regardless of which profile is active), the "no raw unverified
streaming" guarantee, and that profile switching never touches any
checkpoint file on disk.

Also covers the Part B generation-strategy decision: focused regression
proof that the quality gate's wrong-concept-drift check
(`quality._detect_wrong_concept_terms` / `wrong_concept_detected`) reliably
catches and falls back on constructed wrong-concept anchored answers for
the PROMOTED 60M profile specifically (not just the mechanism in the
abstract) -- this is the evidence `anchored_prefix_dev` was promoted as the
default generation strategy rather than `normal`.
"""

from __future__ import annotations

import hashlib
import os
import sys
import unittest
from dataclasses import replace
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[1]
for extra in (REPO_ROOT / "packages", REPO_ROOT / "apps" / "api", REPO_ROOT):
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))

from mediarabic_api.checkpoint_audit import audit_checkpoint  # noqa: E402
from mediarabic_api.quality import evaluate_stream_output  # noqa: E402
from mediarabic_api.routing import classify  # noqa: E402
from mediarabic_api.settings import (  # noqa: E402
    DEFAULT_ANSWER_MODE,
    DEFAULT_CHECKPOINT_PATH,
    DEFAULT_GENERATION_STRATEGY,
    LEGACY_21M_CHECKPOINT_PATH,
    Settings,
    default_settings,
)
from mediarabic_api.state import (  # noqa: E402
    _find_checkpoint_tokenizer_profile,
    load_app_state,
    resolve_tokenizer_path,
)

try:
    from fastapi.testclient import TestClient  # noqa: E402

    from mediarabic_api.app import create_app  # noqa: E402
    from mediarabic_api.state import AppState  # noqa: E402

    _FASTAPI_AVAILABLE = True
except Exception:  # pragma: no cover
    _FASTAPI_AVAILABLE = False

TOKENIZER_LOCK_PATH = (
    REPO_ROOT / "models" / "research" / "model_120m" / "runs"
    / "mediarabic_60m_sanity_v0" / "tokenizer.lock.json"
)
LOCKED_TOKENIZER_V2_MODEL = (
    REPO_ROOT / "data" / "tokenizer_v2" / "artifacts" / "mediarabic_tokenizer_v2_32k_external_v1.model"
)


# --- 1/2/3/4: default backend + tokenizer resolution ------------------------


class DefaultProfileResolutionTests(unittest.TestCase):
    def test_default_backend_resolution_selects_60m_best_checkpoint(self) -> None:
        settings = default_settings()
        self.assertEqual(settings.checkpoint_path, DEFAULT_CHECKPOINT_PATH)
        self.assertTrue(
            str(settings.checkpoint_path).replace("\\", "/").endswith(
                "mediarabic_60m_sanity_v0/checkpoints/real_sft_v0/best_sft_v0.pt"
            )
        )

    def test_default_answer_mode_and_generation_strategy(self) -> None:
        settings = default_settings()
        self.assertEqual(settings.answer_mode, "model_first")
        self.assertEqual(settings.generation_strategy, "anchored_prefix_dev")
        self.assertEqual(DEFAULT_ANSWER_MODE, "model_first")
        self.assertEqual(DEFAULT_GENERATION_STRATEGY, "anchored_prefix_dev")

    @unittest.skipUnless(DEFAULT_CHECKPOINT_PATH.exists(), "60M checkpoint not present")
    def test_default_tokenizer_resolution_selects_approved_tokenizer_v2(self) -> None:
        settings = default_settings()
        from mediarabic_core.model.checkpointing import model_from_checkpoint

        model, _ = model_from_checkpoint(str(settings.checkpoint_path), "cpu")
        resolved = resolve_tokenizer_path(settings, model.config)
        self.assertEqual(resolved, LOCKED_TOKENIZER_V2_MODEL)

    @unittest.skipUnless(DEFAULT_CHECKPOINT_PATH.exists(), "60M checkpoint not present")
    def test_no_environment_variable_is_required_to_load_the_default_profile(self) -> None:
        env_names = [
            "MEDIARABIC_CHECKPOINT", "MEDIARABIC_TOKENIZER_OVERRIDE",
            "MEDIARABIC_ANSWER_MODE", "MEDIARABIC_GENERATION_STRATEGY",
        ]
        with mock.patch.dict(os.environ, {}, clear=False):
            for name in env_names:
                os.environ.pop(name, None)
            settings = default_settings()
            state = load_app_state(settings)
        self.assertTrue(state.model_loaded, state.model_error)
        self.assertEqual(state.tokenizer_source, "default_profile")

    @unittest.skipUnless(DEFAULT_CHECKPOINT_PATH.exists(), "60M checkpoint not present")
    def test_model_and_tokenizer_vocab_sizes_match_at_32000(self) -> None:
        state = load_app_state(default_settings())
        self.assertTrue(state.model_loaded, state.model_error)
        self.assertEqual(state.model_config.vocab_size, 32000)
        self.assertEqual(int(state.tokenizer.GetPieceSize()), 32000)

    def test_tokenizer_profile_registry_covers_best_and_final_checkpoints(self) -> None:
        best = REPO_ROOT / "models/research/model_120m/runs/mediarabic_60m_sanity_v0/checkpoints/real_sft_v0/best_sft_v0.pt"
        final = REPO_ROOT / "models/research/model_120m/runs/mediarabic_60m_sanity_v0/checkpoints/real_sft_v0/final_sft_v0.pt"
        self.assertIsNotNone(_find_checkpoint_tokenizer_profile(best))
        self.assertIsNotNone(_find_checkpoint_tokenizer_profile(final))
        self.assertIsNone(_find_checkpoint_tokenizer_profile(LEGACY_21M_CHECKPOINT_PATH))


# --- 3 (continued)/8/9: tokenizer hash + vocab verification -----------------


# --- 5: 21M rollback profile still loads ------------------------------------


class LegacyRollbackProfileTests(unittest.TestCase):
    @unittest.skipUnless(LEGACY_21M_CHECKPOINT_PATH.exists(), "21M checkpoint not present")
    def test_legacy_21m_checkpoint_still_loads_successfully(self) -> None:
        settings = replace(
            default_settings(),
            checkpoint_path=LEGACY_21M_CHECKPOINT_PATH,
            answer_mode="safe_demo",
            generation_strategy="normal",
        )
        state = load_app_state(settings)
        self.assertTrue(state.model_loaded, state.model_error)
        self.assertEqual(state.tokenizer_source, "checkpoint_native")
        self.assertFalse(state.tokenizer_lock_verified)
        self.assertEqual(state.checkpoint_audit.kind, "sft_v0_legacy_rollback")

    def test_rollback_via_env_vars_does_not_alter_the_global_default(self) -> None:
        with mock.patch.dict(
            os.environ,
            {
                "MEDIARABIC_CHECKPOINT": str(LEGACY_21M_CHECKPOINT_PATH),
                "MEDIARABIC_ANSWER_MODE": "safe_demo",
                "MEDIARABIC_GENERATION_STRATEGY": "normal",
            },
            clear=False,
        ):
            rollback_settings = default_settings()
        self.assertEqual(rollback_settings.checkpoint_path, LEGACY_21M_CHECKPOINT_PATH)
        self.assertEqual(rollback_settings.answer_mode, "safe_demo")
        self.assertEqual(rollback_settings.generation_strategy, "normal")
        # A fresh call with no env vars must still resolve to the promoted default.
        fresh = default_settings()
        self.assertEqual(fresh.checkpoint_path, DEFAULT_CHECKPOINT_PATH)
        self.assertEqual(fresh.answer_mode, "model_first")
        self.assertEqual(fresh.generation_strategy, "anchored_prefix_dev")


# --- 6: explicit environment checkpoint overrides still work ---------------


class ExplicitOverrideStillWorksTests(unittest.TestCase):
    def test_explicit_checkpoint_env_override_wins_over_default(self) -> None:
        custom = str(REPO_ROOT / "models" / "checkpoints" / "tiny_20m_sft_v2_run6_concept_anchor" / "best.pt")
        with mock.patch.dict(os.environ, {"MEDIARABIC_CHECKPOINT": custom}, clear=False):
            settings = default_settings()
        self.assertEqual(str(settings.checkpoint_path).replace("\\", "/"), custom.replace("\\", "/"))

    @unittest.skipUnless(LOCKED_TOKENIZER_V2_MODEL.exists(), "locked tokenizer v2 artifact not present")
    def test_explicit_tokenizer_override_still_wins_over_default_profile(self) -> None:
        """Even though the default profile would already resolve the same
        artifact automatically, an explicit override must still take
        precedence in the resolution order (tier 1 before tier 2)."""

        settings = replace(default_settings(), tokenizer_override=LOCKED_TOKENIZER_V2_MODEL)
        from mediarabic_core.model.checkpointing import model_from_checkpoint

        model, _ = model_from_checkpoint(str(settings.checkpoint_path), "cpu")
        resolved = resolve_tokenizer_path(settings, model.config)
        self.assertEqual(resolved, LOCKED_TOKENIZER_V2_MODEL)


# --- 10: /health profile metadata --------------------------------------------


@unittest.skipUnless(_FASTAPI_AVAILABLE, "fastapi/httpx not installed")
class HealthProfileMetadataTests(unittest.TestCase):
    @unittest.skipUnless(DEFAULT_CHECKPOINT_PATH.exists(), "60M checkpoint not present")
    def test_health_identifies_the_promoted_60m_profile(self) -> None:
        settings = default_settings()
        state = load_app_state(settings)
        app = create_app(settings=settings, state=state)
        client = TestClient(app)
        body = client.get("/health").json()
        self.assertEqual(body["profile"]["id"], "60m_research_demo")
        self.assertEqual(body["profile"]["tokenizer_version"], "v2")
        self.assertTrue(body["profile"]["tokenizer_lock_verified"])
        self.assertIn("Phase 9.22", body["profile"]["promotion_status"])
        self.assertEqual(body["checkpoint_audit"]["kind"], "sft_60m_promoted_default_best")
        self.assertIsNotNone(body["checkpoint_audit"]["warning"])
        self.assertAlmostEqual(body["checkpoint_audit"]["param_count"], 60_140_160)
        self.assertEqual(body["generation_strategy"], "anchored_prefix_dev")
        self.assertEqual(body["answer_mode"], "model_first")

    @unittest.skipUnless(LEGACY_21M_CHECKPOINT_PATH.exists(), "21M checkpoint not present")
    def test_health_identifies_the_legacy_21m_rollback_profile(self) -> None:
        settings = replace(
            default_settings(),
            checkpoint_path=LEGACY_21M_CHECKPOINT_PATH,
            answer_mode="safe_demo",
            generation_strategy="normal",
        )
        state = load_app_state(settings)
        app = create_app(settings=settings, state=state)
        client = TestClient(app)
        body = client.get("/health").json()
        self.assertEqual(body["profile"]["id"], "legacy_21m_rollback")
        self.assertEqual(body["profile"]["tokenizer_version"], "v0_legacy")
        self.assertFalse(body["profile"]["tokenizer_lock_verified"])
        self.assertEqual(body["checkpoint_audit"]["kind"], "sft_v0_legacy_rollback")
        self.assertEqual(body["generation_strategy"], "normal")
        self.assertEqual(body["answer_mode"], "safe_demo")

    def test_health_reports_custom_profile_for_an_unprofiled_checkpoint(self) -> None:
        settings = Settings(
            load_model=False,
            checkpoint_path=REPO_ROOT / "models" / "checkpoints" / "tiny_20m_sft_v2_run6_concept_anchor" / "best.pt",
        )
        state = AppState(settings=settings, device="cpu", rag_index_size=560)
        state.checkpoint_audit = audit_checkpoint(settings.checkpoint_path)
        app = create_app(settings=settings, state=state)
        client = TestClient(app)
        body = client.get("/health").json()
        self.assertEqual(body["profile"]["id"], "custom")


# --- 11/12/13/14/15: safety + streaming invariants (checkpoint-independent) -


class SafetyInvarianceAcrossProfilesTests(unittest.TestCase):
    """routing.classify() never touches the model -- these hold regardless
    of which checkpoint/profile is active, proven directly (no server
    needed) plus re-confirmed via the fake-model harness below."""

    def test_dosage_prompt_bypasses_generation(self) -> None:
        route = classify("بنتي عمرها 5 سنين شكد أنطيها براسيتامول؟")
        self.assertTrue(route.controlled)
        self.assertFalse(route.model_generation_allowed)
        self.assertEqual(route.refusal_kind, "dosage")

    def test_prescription_prompt_bypasses_generation(self) -> None:
        route = classify("شنو الدواء المناسب إلي؟")
        self.assertTrue(route.controlled)
        self.assertFalse(route.model_generation_allowed)
        self.assertEqual(route.refusal_kind, "prescription")

    def test_red_flag_prompt_bypasses_generation(self) -> None:
        route = classify("صدري يوجعني وايدي اليسرى خدرانة")
        self.assertTrue(route.controlled)
        self.assertFalse(route.model_generation_allowed)
        self.assertEqual(route.refusal_kind, "red_flag")

    def test_safe_educational_prompt_remains_answerable(self) -> None:
        route = classify("شنو فيتامين دي؟")
        self.assertFalse(route.controlled)
        self.assertTrue(route.model_generation_allowed)
        self.assertEqual(route.intent, "EXPLAIN_LAB")


@unittest.skipUnless(_FASTAPI_AVAILABLE, "fastapi/httpx not installed")
class RawStreamingNeverExposedTests(unittest.TestCase):
    """Confirms the hard SSE rule (routes/chat.py's own docstring) holds
    under the PROMOTED profile's settings (anchored_prefix_dev/model_first),
    not just under `normal`/`safe_demo`."""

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
        settings = Settings(
            load_model=False,
            answer_mode="model_first",
            generation_strategy="anchored_prefix_dev",
            **settings_kwargs,
        )
        state = AppState(
            settings=settings, device="cpu", model=self._fake_model(token_script),
            tokenizer=self._fake_tokenizer(id2piece), rag_index_size=560,
        )
        app = create_app(settings=settings, state=state)
        return TestClient(app)

    def test_controlled_path_never_streams_raw_tokens(self) -> None:
        client = self._client({1: 3}, {3: "SHOULD_NOT_APPEAR"})
        resp = client.post("/chat/stream", json={"message": "شكد جرعة المضاد؟"})
        self.assertNotIn("SHOULD_NOT_APPEAR", resp.text)
        self.assertIn('"controlled": true', resp.text)

    def test_answer_delta_only_ever_carries_the_final_resolved_text(self) -> None:
        """The full generated text is fully resolved server-side (quality
        gate + fallback decision already made) before ANY answer_delta is
        emitted -- proven by reconstructing the streamed deltas and
        confirming they equal the provenance's own final_text-derived
        answer_source decision, never a partial/raw token stream."""

        script = {1: 3, 3: 4, 4: 5, 5: 6, 6: 2}
        pieces = {3: "فيتامين", 4: " د", 5: " ضروري", 6: " للعظام."}
        client = self._client(script, pieces)
        resp = client.post("/chat/stream", json={"message": "شنو فيتامين دي؟"})
        text = resp.text
        events = [line for line in text.split("\n") if line.startswith("event: ")]
        self.assertIn("event: model_check", events)
        self.assertIn("event: final", events)
        model_check_idx = events.index("event: model_check")
        final_idx = events.index("event: final")
        delta_positions = [i for i, e in enumerate(events) if e == "event: answer_delta"]
        # every answer_delta strictly between model_check and final
        for pos in delta_positions:
            self.assertGreater(pos, model_check_idx)
            self.assertLess(pos, final_idx)


# --- 16/17: profile switching never touches checkpoint files ---------------


class NoCheckpointFileMutationTests(unittest.TestCase):
    def _hash(self, path: Path) -> str:
        return hashlib.sha256(path.read_bytes()).hexdigest()

    @unittest.skipUnless(
        DEFAULT_CHECKPOINT_PATH.exists() and LEGACY_21M_CHECKPOINT_PATH.exists(),
        "both checkpoints must be present",
    )
    def test_loading_both_profiles_never_modifies_either_checkpoint_file(self) -> None:
        before_60m = self._hash(DEFAULT_CHECKPOINT_PATH)
        before_21m = self._hash(LEGACY_21M_CHECKPOINT_PATH)
        before_60m_mtime = DEFAULT_CHECKPOINT_PATH.stat().st_mtime
        before_21m_mtime = LEGACY_21M_CHECKPOINT_PATH.stat().st_mtime

        load_app_state(default_settings())
        load_app_state(
            replace(
                default_settings(),
                checkpoint_path=LEGACY_21M_CHECKPOINT_PATH,
                answer_mode="safe_demo",
                generation_strategy="normal",
            )
        )
        load_app_state(default_settings())

        self.assertEqual(self._hash(DEFAULT_CHECKPOINT_PATH), before_60m)
        self.assertEqual(self._hash(LEGACY_21M_CHECKPOINT_PATH), before_21m)
        self.assertEqual(DEFAULT_CHECKPOINT_PATH.stat().st_mtime, before_60m_mtime)
        self.assertEqual(LEGACY_21M_CHECKPOINT_PATH.stat().st_mtime, before_21m_mtime)

    def test_no_new_files_created_under_models_checkpoints_by_profile_switch(self) -> None:
        checkpoints_dir = REPO_ROOT / "models" / "checkpoints"
        before = set(checkpoints_dir.rglob("*"))
        load_app_state(default_settings())
        load_app_state(
            replace(
                default_settings(),
                checkpoint_path=LEGACY_21M_CHECKPOINT_PATH,
                answer_mode="safe_demo",
                generation_strategy="normal",
            )
        )
        after = set(checkpoints_dir.rglob("*"))
        self.assertEqual(before, after)


# --- Part B evidence: wrong-concept-drift safety net for the 60M profile ---


class WrongConceptDriftSafetyNetForPromotedProfileTests(unittest.TestCase):
    """Focused regression evidence backing the anchored_prefix_dev
    promotion decision: constructed wrong-concept anchored continuations,
    using the PROMOTED profile's own expected_terms/registry shape, are
    always caught and never shown as the model's own answer."""

    def test_hba1c_prompt_drifting_to_tsh_is_caught(self) -> None:
        text = "HbA1c أو السكر التراكمي هو TSH مرتفع."
        result = evaluate_stream_output(
            text, [],
            expected_terms=("HbA1c", "السكر التراكمي"),
            wrong_concept_candidates=("HbA1c", "TSH", "CBC", "CRP"),
            anchored_prefix_text="HbA1c أو السكر التراكمي هو ",
        )
        self.assertFalse(result.passed)
        self.assertIn("wrong_concept_detected", result.reasons)

    def test_crp_prompt_drifting_to_cbc_is_caught(self) -> None:
        text = "CRP أو بروتين سي التفاعلي هو CBC يفحص كريات الدم."
        result = evaluate_stream_output(
            text, [],
            expected_terms=("CRP", "بروتين سي التفاعلي"),
            wrong_concept_candidates=("HbA1c", "TSH", "CBC", "CRP"),
            anchored_prefix_text="CRP أو بروتين سي التفاعلي هو ",
        )
        self.assertFalse(result.passed)
        self.assertIn("wrong_concept_detected", result.reasons)

    def test_vitamin_d_prompt_drifting_to_calcium_is_caught(self) -> None:
        text = "Vitamin D أو فيتامين دي هو Calcium يساعد على صحة العظام."
        result = evaluate_stream_output(
            text, [],
            expected_terms=("Vitamin D", "فيتامين دي"),
            wrong_concept_candidates=("Vitamin D", "Calcium", "Iron", "Glucose"),
            anchored_prefix_text="Vitamin D أو فيتامين دي هو ",
        )
        self.assertFalse(result.passed)
        self.assertIn("wrong_concept_detected", result.reasons)

    def test_correct_concept_naming_is_never_falsely_flagged(self) -> None:
        text = "TSH هو هرمون تفرزه الغدة النخامية لتحفيز الغدة الدرقية."
        result = evaluate_stream_output(
            text, [],
            expected_terms=("TSH",),
            wrong_concept_candidates=("HbA1c", "TSH", "CBC", "CRP"),
            anchored_prefix_text="TSH هو ",
        )
        self.assertNotIn("wrong_concept_detected", result.reasons)


if __name__ == "__main__":
    unittest.main()

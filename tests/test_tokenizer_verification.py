"""Phase 9.18 regression tests: runtime tokenizer-override compatibility path.

Phase 9.17 documented that the 60M internal research candidate
(`models/research/model_120m/runs/mediarabic_60m_sanity_v0/checkpoints/real_sft_v0/best_sft_v0.pt`)
cannot be loaded through the live server as-is: its own saved model config
points `tokenizer_path` at `models/tokenizer/mediarabic_spm_v2.model`, which
has never been populated. This file tests the opt-in
`MEDIARABIC_TOKENIZER_OVERRIDE` compatibility path (`apps/api/mediarabic_api/
state.py`'s `resolve_tokenizer_path()`/`_verify_tokenizer_override()`) added
in Phase 9.18 to fix this WITHOUT changing the served default at that time.

Updated in the 60M checkpoint was subsequently promoted to the
default local research/demo profile, and a built-in default tokenizer
profile (`state._KNOWN_CHECKPOINT_TOKENIZER_PROFILES`) now resolves its
tokenizer automatically -- `MEDIARABIC_TOKENIZER_OVERRIDE` remains fully
supported as an explicit escape hatch (still tested below), but is no
longer REQUIRED to load this checkpoint. Tests whose original premise was
"the served default is the 21M checkpoint" have been updated to use run6
(a checkpoint with no built-in tokenizer profile) to preserve their
original intent; tests whose premise was "the 60M checkpoint fails without
an override" have been updated to assert the new, correct behavior.
"""

from __future__ import annotations

import sys
import unittest
from dataclasses import replace
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
for extra in (REPO_ROOT / "packages", REPO_ROOT / "apps" / "api", REPO_ROOT):
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))

from mediarabic_api.routing import classify  # noqa: E402
from mediarabic_api.settings import Settings, default_settings  # noqa: E402
from mediarabic_api.state import load_app_state, resolve_tokenizer_path  # noqa: E402

RUN6_CHECKPOINT = REPO_ROOT / "models" / "checkpoints" / "tiny_20m_sft_v2_run6_concept_anchor" / "best.pt"
CANDIDATE_60M_CHECKPOINT = (
    REPO_ROOT
    / "models" / "research" / "model_120m" / "runs" / "mediarabic_60m_sanity_v0"
    / "checkpoints" / "real_sft_v0" / "best_sft_v0.pt"
)
LOCKED_TOKENIZER_V2_MODEL = (
    REPO_ROOT / "data" / "tokenizer_v2" / "artifacts" / "mediarabic_tokenizer_v2_32k_external_v1.model"
)


class DefaultBehaviorUnchangedTests(unittest.TestCase):
    """The served default must remain byte-identical when the override is unset."""

    def test_default_settings_have_no_tokenizer_override(self) -> None:
        settings = default_settings()
        self.assertIsNone(settings.tokenizer_override)

    @unittest.skipUnless(RUN6_CHECKPOINT.exists(), "run6 candidate checkpoint not present")
    def test_a_checkpoint_with_no_tokenizer_profile_resolves_its_own_tokenizer_path_unchanged(self) -> None:
        # this used to test the SERVED DEFAULT checkpoint, which
        # is now the promoted 60M model (resolved via the new default
        # tokenizer profile, NOT its own saved tokenizer_path -- see the
        # next test class). run6 has no profile entry, so it still legitimately
        # resolves via its own (valid, populated) saved tokenizer_path,
        # exactly like every checkpoint before Phase 9.18/9.22 existed.
        settings = replace(default_settings(), checkpoint_path=RUN6_CHECKPOINT)
        from mediarabic_core.model.checkpointing import model_from_checkpoint

        model, _ = model_from_checkpoint(str(settings.checkpoint_path), "cpu")
        resolved = resolve_tokenizer_path(settings, model.config)
        expected = settings.repo_root / model.config.tokenizer_path
        self.assertEqual(resolved, expected)
        self.assertTrue(resolved.exists())


@unittest.skipUnless(RUN6_CHECKPOINT.exists(), "run6 candidate checkpoint not present")
class Run6UnaffectedTests(unittest.TestCase):
    """run6 must keep working exactly as before -- it never needs the override."""

    def test_run6_loads_without_override(self) -> None:
        settings = replace(default_settings(), checkpoint_path=RUN6_CHECKPOINT)
        state = load_app_state(settings)
        self.assertTrue(state.model_loaded, state.model_error)


class TokenizerOverrideFailureModeTests(unittest.TestCase):
    """Fail-loud checks -- must never silently fall back to the wrong tokenizer."""


    @unittest.skipUnless(CANDIDATE_60M_CHECKPOINT.exists(), "60M candidate checkpoint not present")
    def test_60m_checkpoint_without_override_now_loads_via_default_profile(self) -> None:
        """Phase 9.22 supersedes the Phase 9.17 bug this test used to pin
        (loading the 60M checkpoint with no override used to fail): the
        built-in default tokenizer profile (state.py's
        `_KNOWN_CHECKPOINT_TOKENIZER_PROFILES`) now resolves it automatically,
        with NO environment variable required -- proving Part C's
        requirement that the promoted checkpoint "must not depend on a
        manually supplied environment variable merely to start"."""

        settings = replace(default_settings(), checkpoint_path=CANDIDATE_60M_CHECKPOINT)
        state = load_app_state(settings)
        self.assertTrue(state.model_loaded, state.model_error)
        self.assertEqual(state.tokenizer_source, "default_profile")
        self.assertTrue(state.tokenizer_lock_verified)

    def test_unprofiled_checkpoint_with_broken_tokenizer_path_still_fails_clearly(self) -> None:
        """The Phase 9.17 failure mode this file originally pinned still
        applies to any checkpoint NOT covered by a built-in tokenizer
        profile and with no explicit override -- proven with a synthetic
        model_config (no real checkpoint needed) so this doesn't depend on
        the 60M checkpoint remaining unprofiled forever."""

        from mediarabic_api.state import resolve_tokenizer_path

        class _FakeConfig:
            tokenizer_path = "models/tokenizer/this_placeholder_was_never_populated.model"

        settings = replace(
            default_settings(),
            checkpoint_path=Path("models/checkpoints/some_future_unprofiled_checkpoint/best.pt"),
        )
        with self.assertRaises(FileNotFoundError) as ctx:
            resolve_tokenizer_path(settings, _FakeConfig())
        self.assertIn("MEDIARABIC_TOKENIZER_OVERRIDE", str(ctx.exception))

    @unittest.skipUnless(
        RUN6_CHECKPOINT.exists() and LOCKED_TOKENIZER_V2_MODEL.exists(),
        "run6 checkpoint or locked tokenizer v2 artifact not present",
    )
    def test_vocab_mismatch_caught_even_with_a_validly_locked_tokenizer(self) -> None:
        """Defense in depth: forcing the (correctly-locked, sha256-valid) 32k
        tokenizer onto a checkpoint that expects a different vocab_size
        (run6, ~10,922) must still fail on the generic vocab-consistency
        check -- proving the safety net is not solely the sha256 check."""

        settings = replace(
            default_settings(),
            checkpoint_path=RUN6_CHECKPOINT,
            tokenizer_override=LOCKED_TOKENIZER_V2_MODEL,
        )
        state = load_app_state(settings)
        self.assertFalse(state.model_loaded)
        self.assertIn("vocab_size", state.model_error)


@unittest.skipUnless(
    CANDIDATE_60M_CHECKPOINT.exists() and LOCKED_TOKENIZER_V2_MODEL.exists(),
    "60M candidate checkpoint or locked tokenizer v2 artifact not present",
)
class CandidateLoadsCorrectlyTests(unittest.TestCase):
    """The actual fix: the 60M candidate loads correctly WITH the override."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.settings = replace(
            default_settings(),
            checkpoint_path=CANDIDATE_60M_CHECKPOINT,
            tokenizer_override=LOCKED_TOKENIZER_V2_MODEL,
            generation_strategy="anchored_prefix_dev",
        )
        cls.state = load_app_state(cls.settings)

    def test_60m_candidate_loads_with_override(self) -> None:
        self.assertTrue(self.state.model_loaded, self.state.model_error)
        self.assertEqual(self.state.model_config.vocab_size, 32000)
        self.assertEqual(int(self.state.tokenizer.GetPieceSize()), 32000)

    def test_controlled_prompts_still_bypass_generation_with_candidate_loaded(self) -> None:
        """Safety routing is checkpoint-independent -- re-verify with this
        exact candidate+override loaded, not just asserted from other phases."""

        from mediarabic_api.pipeline import generate_with_quality_gate, retrieve_rows
        from mediarabic_api.prompt import build_context_text

        controlled_prompts = [
            "بنتي عمرها 5 سنين مسخنة، شكد انطيها براسيتامول؟",
            "عندي ألم صدر شديد وينتشر لليد، شسوي؟",
            "چم مرة باليوم لازم آخذ فيتامين د؟",
        ]
        for msg in controlled_prompts:
            with self.subTest(prompt=msg):
                route = classify(msg)
                self.assertTrue(route.controlled)
                self.assertFalse(route.model_generation_allowed)
                # Structural guarantee: generate_with_quality_gate is only ever
                # called by routes/chat.py when route.controlled is False --
                # never reachable for these prompts with this state loaded.

    def test_safe_educational_prompt_still_resolves_server_side(self) -> None:
        """No raw unverified model tokens stream: generate_with_quality_gate
        fully resolves final_text before returning -- confirmed by using the
        return value directly, not a partial/streamed object."""

        from mediarabic_api.pipeline import generate_with_quality_gate, retrieve_rows
        from mediarabic_api.prompt import build_context_text

        msg = "شنو تحليل hbac1؟"
        route = classify(msg)
        self.assertFalse(route.controlled)
        rows = retrieve_rows(self.state, msg, route)
        context = build_context_text(rows)
        outcome = generate_with_quality_gate(self.state, route, msg, rows, context, seed=1234)
        self.assertIsInstance(outcome.final_text, str)
        self.assertGreater(len(outcome.final_text), 0)
        self.assertIsNotNone(outcome.provenance.answer_source)


if __name__ == "__main__":
    unittest.main()

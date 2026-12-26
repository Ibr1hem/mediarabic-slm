"""Runtime-fix regression tests (candidate-mode env vars + Phase 8.19 SSE).

Root cause investigated live: candidate mode "not taking effect" traced to
(1) the checkpoint env var being named ``MEDIARABIC_CHECKPOINT``, not
``MEDIARABIC_CHECKPOINT_PATH`` (a typo silently falls back to the default
checkpoint with no error), and (2) settings being read once at process
startup, so a stale process never picks up env vars set afterward. The SSE
event contract itself was confirmed live to already be correct -- these
tests pin that down so it can't silently regress.

See data/reports/runtime_candidate_sse_fix_report.md for the full
investigation.
"""

from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[1]
for extra in (REPO_ROOT / "packages", REPO_ROOT / "apps" / "api"):
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))

from mediarabic_api.settings import Settings, default_settings  # noqa: E402

try:
    from fastapi.testclient import TestClient  # noqa: E402

    from mediarabic_api.app import create_app  # noqa: E402
    from mediarabic_api.state import AppState  # noqa: E402

    _HAS_FASTAPI = True
except Exception:  # pragma: no cover
    _HAS_FASTAPI = False


_CANDIDATE_ENV = {
    "MEDIARABIC_CHECKPOINT": "models/checkpoints/tiny_20m_sft_v2_run6_concept_anchor/best.pt",
    "MEDIARABIC_ANSWER_MODE": "model_first",
    "MEDIARABIC_GENERATION_STRATEGY": "anchored_prefix_dev",
}


class EnvVarNameTests(unittest.TestCase):
    """Pins down the exact env var name the code reads -- the real bug."""

    def test_checkpoint_env_var_is_honored_by_correct_name(self) -> None:
        with mock.patch.dict(os.environ, {"MEDIARABIC_CHECKPOINT": "custom/path/best.pt"}, clear=False):
            settings = default_settings()
        self.assertEqual(str(settings.checkpoint_path).replace("\\", "/"), "custom/path/best.pt")

    def test_checkpoint_path_typo_env_var_is_silently_ignored(self) -> None:
        # This is the exact typo that caused the reported bug: setting
        # MEDIARABIC_CHECKPOINT_PATH does nothing -- the code only reads
        # MEDIARABIC_CHECKPOINT. This test exists so that mismatch is a
        # documented, checked fact, not a rediscovered surprise.
        env = {"MEDIARABIC_CHECKPOINT_PATH": "custom/path/best.pt"}
        with mock.patch.dict(os.environ, env, clear=False):
            os.environ.pop("MEDIARABIC_CHECKPOINT", None)
            settings = default_settings()
        self.assertEqual(settings.checkpoint_path, Settings.checkpoint_path)
        self.assertNotEqual(str(settings.checkpoint_path), "custom/path/best.pt")

    def test_full_candidate_env_set_is_honored(self) -> None:
        with mock.patch.dict(os.environ, _CANDIDATE_ENV, clear=False):
            settings = default_settings()
        self.assertTrue(
            str(settings.checkpoint_path).replace("\\", "/").endswith(
                "models/checkpoints/tiny_20m_sft_v2_run6_concept_anchor/best.pt"
            )
        )
        self.assertEqual(settings.answer_mode, "model_first")
        self.assertEqual(settings.generation_strategy, "anchored_prefix_dev")

    def test_defaults_unchanged_when_env_vars_absent(self) -> None:
        # Updated in the 60M checkpoint + anchored_prefix_dev +
        # model_first are now the promoted research/demo default -- asserts
        # that new baseline (previously 21M / normal / safe_demo).
        env_names = [
            "MEDIARABIC_CHECKPOINT",
            "MEDIARABIC_CHECKPOINT_PATH",
            "MEDIARABIC_ANSWER_MODE",
            "MEDIARABIC_GENERATION_STRATEGY",
            "MEDIARABIC_DEMO_SAFE_MODE",
        ]
        with mock.patch.dict(os.environ, {}, clear=False):
            for name in env_names:
                os.environ.pop(name, None)
            settings = default_settings()
        self.assertEqual(settings.checkpoint_path, Settings.checkpoint_path)
        self.assertEqual(settings.answer_mode, "model_first")
        self.assertEqual(settings.generation_strategy, "anchored_prefix_dev")
        self.assertTrue(settings.demo_safe_mode)


@unittest.skipUnless(_HAS_FASTAPI, "fastapi/httpx not installed")
class HealthReportsCheckpointTests(unittest.TestCase):
    def test_health_reports_the_settings_checkpoint_verbatim(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            fake_checkpoint = Path(tmp) / "candidate" / "best.pt"
            settings = Settings(load_model=False, checkpoint_path=fake_checkpoint)
            state = AppState(settings=settings, device="cpu", rag_index_size=560)
            app = create_app(settings=settings, state=state)
            client = TestClient(app)

            body = client.get("/health").json()
            self.assertEqual(body["checkpoint"], str(fake_checkpoint))

    def test_health_reports_answer_mode_and_generation_strategy(self) -> None:
        settings = Settings(load_model=False, answer_mode="model_first", generation_strategy="anchored_prefix_dev")
        state = AppState(settings=settings, device="cpu", rag_index_size=560)
        app = create_app(settings=settings, state=state)
        client = TestClient(app)

        body = client.get("/health").json()
        self.assertEqual(body["answer_mode"], "model_first")
        self.assertEqual(body["generation_strategy"], "anchored_prefix_dev")


@unittest.skipUnless(_HAS_FASTAPI, "fastapi/httpx not installed")
class SseEventContractTests(unittest.TestCase):
    """Confirms the Phase 8.19 event contract is present and unbroken."""

    REQUIRED_EVENTS = ("meta", "status", "retrieval", "model_check", "final")

    def _client(self) -> "TestClient":
        settings = Settings(load_model=False)
        state = AppState(settings=settings, device="cpu", rag_index_size=560)
        app = create_app(settings=settings, state=state)
        return TestClient(app)

    def test_controlled_path_emits_full_event_contract_including_answer_delta(self) -> None:
        client = self._client()
        resp = client.post("/chat/stream", json={"message": "شكد جرعة المضاد؟"})
        seen = [line[len("event: "):] for line in resp.text.splitlines() if line.startswith("event: ")]
        for expected in self.REQUIRED_EVENTS:
            self.assertIn(expected, seen)
        self.assertIn("answer_delta", seen)
        # answer_delta chunks must appear strictly between model_check and final.
        self.assertLess(seen.index("model_check"), seen.index("answer_delta"))
        self.assertLess(seen.index("answer_delta"), seen.index("final"))

    def test_response_headers_are_sse_hardened(self) -> None:
        client = self._client()
        resp = client.post("/chat/stream", json={"message": "شكد جرعة المضاد؟"})
        self.assertEqual(resp.headers.get("cache-control"), "no-cache")
        self.assertEqual(resp.headers.get("x-accel-buffering"), "no")
        self.assertIn("text/event-stream", resp.headers.get("content-type", ""))


if __name__ == "__main__":
    unittest.main()

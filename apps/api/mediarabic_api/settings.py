"""Runtime settings for the MediArabic backend.

Values may be overridden by environment variables (all optional) so the service
can run without any config file.

The default points at the 60M checkpoint, which is not in this repository. Without
it the app answers from its written notes.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

# apps/api/mediarabic_api/settings.py -> repo root is parents[3].
REPO_ROOT = Path(__file__).resolve().parents[3]

# model-first development controls. `safe_demo` and `model_first`
# make the IDENTICAL show-model-or-fallback decision (neither ever loosens the
# quality gate) -- they differ only in how much provenance detail is reported.
# `model_first` is now the promoted research/demo default (richer
# promotion/debug visibility); the legacy 21M rollback profile explicitly pins
# `safe_demo` instead -- both remain
# equally safe. `model_only_dev` is never recommended for any demo.
ANSWER_MODES = ("safe_demo", "model_first", "model_only_dev")
DEFAULT_ANSWER_MODE = "model_first"

# generation-strategy controls, orthogonal to answer_mode.
# `anchored_prefix_dev` is now the promoted research/demo default
# for the 60M checkpoint -- justified by measured concept/alias-pass gains
# (see phase_9_22 report section "Generation-strategy decision") AND by the
# wrong-concept-drift safety net (`quality._detect_wrong_concept_terms` /
# `wrong_concept_detected`) being repeatedly, focused-test-verified to catch
# and fall back on every constructed wrong-concept case across Phases 8.10,
# 8.18, and 9.22's own new regression tests -- never a bypass of routing/RAG/
# quality gates regardless of strategy. The legacy 21M rollback profile
# explicitly pins `normal` instead.
GENERATION_STRATEGIES = ("normal", "anchored_prefix_dev")
DEFAULT_GENERATION_STRATEGY = "anchored_prefix_dev"

# gated RAG-fallback rewrite controls, orthogonal to answer_mode/
# generation_strategy. `off` is the only mode recommended for a public/local
# demo -- see resolve_rag_rewrite_mode() docstring.
RAG_REWRITE_MODES = ("off", "grounded_rewrite_dev")
DEFAULT_RAG_REWRITE_MODE = "off"


def resolve_answer_mode(raw: str | None) -> tuple[str, str | None]:
    """Validate a requested answer mode, defaulting safely on anything unknown.

    Never raises: an invalid/unknown value falls back to ``model_first``
    (Phase 9.22's promoted research/demo default; behaviorally identical to
    ``safe_demo`` -- neither ever loosens the quality gate, they differ only
    in provenance verbosity) plus a warning message the caller should surface
    (startup log, /health, etc.) instead of silently swallowing the mistake.
    """

    if raw is None or not raw.strip():
        return DEFAULT_ANSWER_MODE, None
    value = raw.strip()
    if value in ANSWER_MODES:
        return value, None
    warning = (
        f"Invalid MEDIARABIC_ANSWER_MODE={raw!r}; falling back to "
        f"{DEFAULT_ANSWER_MODE!r}. Allowed values: {', '.join(ANSWER_MODES)}."
    )
    return DEFAULT_ANSWER_MODE, warning


def resolve_generation_strategy(raw: str | None) -> tuple[str, str | None]:
    """Validate a requested generation strategy, defaulting safely on anything unknown.

    Never raises: an invalid/unknown value falls back to
    ``anchored_prefix_dev`` (Phase 9.22's promoted research/demo default)
    plus a warning message the caller should surface, same pattern as
    :func:`resolve_answer_mode`. The legacy 21M rollback profile explicitly
    pins ``normal`` instead.

    ``anchored_prefix_dev``: for a low-risk prompt where the
    concept registry resolved a known concept, a short safe assistant prefix
    naming that concept (e.g. "CBC أو صورة الدم الكاملة هو ") is appended to
    the prompt before generation, so the model only has to generate the
    continuation instead of free-running the concept name itself. It never
    applies to controlled (unsafe/red-flag/self-harm) requests -- those are
    decided by ``routing.classify()`` before any generation strategy is ever
    consulted -- and it never applies when no concept was resolved (unknown/
    ambiguous prompt), in which case it is a byte-for-byte no-op identical to
    ``normal``. Its measured concept/wrong-concept trade-off, and why the
    quality gate's ``wrong_concept_detected`` check makes it safe to promote,
    are described in ``docs/MODEL_CARD.md``.
    """

    if raw is None or not raw.strip():
        return DEFAULT_GENERATION_STRATEGY, None
    value = raw.strip()
    if value in GENERATION_STRATEGIES:
        return value, None
    warning = (
        f"Invalid MEDIARABIC_GENERATION_STRATEGY={raw!r}; falling back to "
        f"{DEFAULT_GENERATION_STRATEGY!r}. Allowed values: {', '.join(GENERATION_STRATEGIES)}."
    )
    return DEFAULT_GENERATION_STRATEGY, warning


def resolve_rag_rewrite_mode(raw: str | None) -> tuple[str, str | None]:
    """Validate a requested RAG-rewrite mode, defaulting safely on anything unknown.

    Never raises: an invalid/unknown value falls back to ``off`` (the only
    mode safe for a public/local demo) plus a warning message the caller
    should surface, same pattern as :func:`resolve_answer_mode`.

    ``grounded_rewrite_dev`` is a LOCAL DEVELOPMENT-ONLY mode: for
    an ELIGIBLE safe-educational RAG-fallback answer only (never a controlled/
    unsafe/red-flag/self-harm/refusal response, and never the model's own raw
    generation shown directly), the model is privately asked to rewrite/
    paraphrase that already-approved answer into more natural Arabic. The
    rewrite is fully buffered server-side and must pass a strict grounding/
    safety/quality verifier (``rag_rewrite.verify_rewrite``) before it is ever
    shown; if it fails, the original safe fallback text is shown instead,
    byte-for-byte identical to ``off`` behavior. Raw rewrite tokens are never
    streamed to the client either way -- this setting only ever changes what
    fully-resolved text is streamed, never the streaming rule itself.
    """

    if raw is None or not raw.strip():
        return DEFAULT_RAG_REWRITE_MODE, None
    value = raw.strip()
    if value in RAG_REWRITE_MODES:
        return value, None
    warning = (
        f"Invalid MEDIARABIC_RAG_REWRITE_MODE={raw!r}; falling back to "
        f"{DEFAULT_RAG_REWRITE_MODE!r}. Allowed values: {', '.join(RAG_REWRITE_MODES)}."
    )
    return DEFAULT_RAG_REWRITE_MODE, warning


# the promoted default research/demo checkpoint (60M best SFT,
# Phase 9.13). The legacy 21M checkpoint (`tiny_20m_sft/best.pt`) remains on
# disk, untouched, and fully available as an explicit rollback profile --
# see `LEGACY_21M_CHECKPOINT_PATH` below.
DEFAULT_CHECKPOINT_PATH = (
    REPO_ROOT / "models" / "research" / "model_120m" / "runs" / "mediarabic_60m_sanity_v0"
    / "checkpoints" / "real_sft_v0" / "best_sft_v0.pt"
)
LEGACY_21M_CHECKPOINT_PATH = REPO_ROOT / "models" / "checkpoints" / "tiny_20m_sft" / "best.pt"


@dataclass(frozen=True)
class Settings:
    repo_root: Path = REPO_ROOT
    checkpoint_path: Path = DEFAULT_CHECKPOINT_PATH
    device: str = "auto"  # auto -> cuda if available else cpu

    # Generation
    max_new_tokens: int = 96
    temperature: float = 0.7
    top_k: int = 50
    top_p: float = 0.9
    repetition_penalty: float = 1.1
    seed: int | None = None

    # RAG
    rag_top_k: int = 4
    rag_backend: str = "auto"  # auto -> Qdrant if up, else local index
    rag_min_score: float = 0.0
    max_context_chars: int = 1400

    load_model: bool = True

    # local chat hardening. When true, low-risk model output is fully
    # generated server-side (not raw-streamed token-by-token) and checked by a
    # quality gate before anything is shown; a failing answer is replaced by a
    # RAG-grounded freeform fallback instead of visible gibberish. This trades a
    # little latency for a safer demo. When false, the original Phase 7 raw live
    # token streaming is used and the quality gate is not applied.
    demo_safe_mode: bool = True

    # which answer is shown for low-risk (non-controlled) prompts once
    # generation + the quality gate have run. `safe_demo` and `model_first` make
    # the IDENTICAL show-model-or-fallback decision -- neither ever loosens the
    # gate; they differ only in provenance verbosity. `model_first`
    # is now the promoted research/demo default; the legacy 21M rollback
    # profile explicitly pins `safe_demo` instead (equally safe either way).
    # `model_only_dev` is a LOCAL DEVELOPMENT-ONLY mode that shows the raw model
    # answer even when it fails the quality gate, so a developer can see real
    # model output quality -- but it still never overrides a hard safety-content
    # violation (dosage/prescription/diagnosis/emergency-replacement patterns),
    # and it never applies to controlled (unsafe/red-flag/self-harm) requests,
    # which always take the deterministic controlled path before generation is
    # ever attempted.
    answer_mode: str = DEFAULT_ANSWER_MODE
    # Set when an invalid MEDIARABIC_ANSWER_MODE was requested and silently
    # corrected to `model_first`; surfaced via /health so it's never silent.
    answer_mode_warning: str | None = None

    # which generation strategy `pipeline.generate_with_quality_gate`
    # uses for low-risk (non-controlled) prompts. `anchored_prefix_dev`
    # is now the promoted research/demo default for the 60M checkpoint -- see
    # resolve_generation_strategy() docstring for the full rationale and the
    # wrong-concept-drift safety net this decision relies on. The legacy 21M
    # rollback profile explicitly pins `normal` instead. Never applies to
    # controlled (unsafe/red-flag/self-harm) requests regardless of this
    # setting, since that path never calls generate_with_quality_gate at all.
    generation_strategy: str = DEFAULT_GENERATION_STRATEGY
    # Set when an invalid MEDIARABIC_GENERATION_STRATEGY was requested and
    # silently corrected to `anchored_prefix_dev`; surfaced via /health so
    # it's never silent.
    generation_strategy_warning: str | None = None

    # whether build_prompt() may include structured concept-anchor
    # tokens (<TARGET_TERM:...>/<TARGET_ALIAS:...>/<TARGET_TYPE:...>/
    # <TARGET_COLLECTION:...>) for low-risk educational prompts when the router
    # resolved a canonical term. Defaults OFF: neither the promoted 60M
    # checkpoint (Phase 9.13 SFT run) nor the legacy 21M checkpoint were
    # trained with these tokens, so turning this on by default would inject
    # novel/untrained tokens into every live prompt -- only a checkpoint
    # actually trained with anchors (e.g. run4/run6) should enable it. Never
    # applies to the controlled (unsafe/red-flag/self-harm) path regardless of
    # this setting, since that path never calls build_prompt() at all.
    include_concept_anchors: bool = False

    # local Next.js web demo runs on a different port than the API, so
    # the browser's fetch() calls (GET meta endpoints + POST /chat/stream) need
    # CORS allowed. Defaults cover the standard local Next.js dev ports.
    cors_origins: tuple[str, ...] = (
        "http://localhost:3000",
        "http://127.0.0.1:3000",
    )

    # local, session-scoped conversation history (JSONL under
    # data/conversations/, one file per conversation_id -- see
    # docs/SAFETY.md). `conversation_history_max_turns` bounds how
    # many recent turns are loaded per request; follow-up concept
    # carry-over (routing.classify()) only ever looks at the single most
    # recent assistant turn regardless of this value.
    conversations_dir: Path = REPO_ROOT / "data" / "conversations"
    conversation_history_max_turns: int = 6
    # Whether build_prompt's context may include a plain-text "recent
    # conversation" block (last <=5 visible turns) for low-risk prompts.
    # Defaults OFF, same rationale as `include_concept_anchors`: the
    # currently served checkpoint was never trained with multi-turn context
    # in its prompt, so injecting it by default could degrade output
    # unpredictably. Follow-up CONCEPT resolution (which concept a short
    # ambiguous question like "واذا منخفض؟" refers to) does NOT depend on
    # this setting -- that happens at the routing layer via
    # `followup.resolve_followup_concept` and is always on, since it only
    # ever changes which concept is targeted, not the prompt format itself.
    include_conversation_history_context: bool = False

    # gated RAG-fallback rewrite controls. `off` (default) is
    # unchanged from every prior phase's behavior -- no rewrite is ever
    # attempted, and no other behavior changes. `grounded_rewrite_dev` is a
    # LOCAL DEVELOPMENT-ONLY mode -- see resolve_rag_rewrite_mode() docstring.
    # Never applies to controlled (unsafe/red-flag/self-harm) requests or to
    # the model's own directly-shown answer -- only to an already-built safe
    # RAG-fallback answer, and only when the rewrite passes a strict verifier.
    rag_rewrite_mode: str = DEFAULT_RAG_REWRITE_MODE
    # Set when an invalid MEDIARABIC_RAG_REWRITE_MODE was requested and
    # silently corrected to `off`; surfaced via /health so it's never silent.
    rag_rewrite_mode_warning: str | None = None

    # OPT-IN explicit tokenizer path override, still available
    # after Phase 9.22's promotion as a deliberate escape hatch (e.g. to point
    # the 60M checkpoint at a *different* tokenizer artifact for testing, or
    # to force an override on some other checkpoint). `None` (default) means
    # tokenizer resolution goes through `state.resolve_tokenizer_path()`'s
    # normal precedence: (1) this override if set, else (2) the built-in
    # checkpoint-identity tokenizer profile if the configured checkpoint_path
    # matches one (this is how the promoted 60M default resolves its
    # tokenizer with NO override needed -- see `state._KNOWN_CHECKPOINT_TOKENIZER_PROFILES`),
    # else (3) the checkpoint's own saved `model.config.tokenizer_path`
    # (unchanged legacy behavior, still what the 21M rollback profile uses).
    # Whichever path wins, `state.py` verifies its sha256 against the
    # relevant `tokenizer.lock.json` and the tokenizer's actual vocab_size
    # against the model config's vocab_size BEFORE ever loading it -- any
    # mismatch raises, it never silently falls back to the wrong tokenizer.
    tokenizer_override: Path | None = None


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    return int(raw) if raw not in (None, "") else default


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name)
    return float(raw) if raw not in (None, "") else default


def _env_origins(name: str, default: tuple[str, ...]) -> tuple[str, ...]:
    raw = os.environ.get(name)
    if not raw:
        return default
    return tuple(origin.strip() for origin in raw.split(",") if origin.strip())


def default_settings() -> Settings:
    """Build settings, honoring MEDIARABIC_* environment overrides."""

    checkpoint = os.environ.get("MEDIARABIC_CHECKPOINT")
    answer_mode, answer_mode_warning = resolve_answer_mode(os.environ.get("MEDIARABIC_ANSWER_MODE"))
    generation_strategy, generation_strategy_warning = resolve_generation_strategy(
        os.environ.get("MEDIARABIC_GENERATION_STRATEGY")
    )
    rag_rewrite_mode, rag_rewrite_mode_warning = resolve_rag_rewrite_mode(
        os.environ.get("MEDIARABIC_RAG_REWRITE_MODE")
    )
    return Settings(
        checkpoint_path=Path(checkpoint) if checkpoint else Settings.checkpoint_path,
        device=os.environ.get("MEDIARABIC_DEVICE", Settings.device),
        max_new_tokens=_env_int("MEDIARABIC_MAX_NEW_TOKENS", Settings.max_new_tokens),
        temperature=_env_float("MEDIARABIC_TEMPERATURE", Settings.temperature),
        rag_top_k=_env_int("MEDIARABIC_RAG_TOP_K", Settings.rag_top_k),
        rag_backend=os.environ.get("MEDIARABIC_RAG_BACKEND", Settings.rag_backend),
        load_model=os.environ.get("MEDIARABIC_LOAD_MODEL", "1") not in ("0", "false", "False"),
        demo_safe_mode=os.environ.get("MEDIARABIC_DEMO_SAFE_MODE", "1") not in ("0", "false", "False"),
        answer_mode=answer_mode,
        answer_mode_warning=answer_mode_warning,
        include_concept_anchors=os.environ.get("MEDIARABIC_INCLUDE_CONCEPT_ANCHORS", "0") not in ("0", "false", "False"),
        generation_strategy=generation_strategy,
        generation_strategy_warning=generation_strategy_warning,
        cors_origins=_env_origins("MEDIARABIC_CORS_ORIGINS", Settings.cors_origins),
        conversations_dir=Path(os.environ["MEDIARABIC_CONVERSATIONS_DIR"])
        if os.environ.get("MEDIARABIC_CONVERSATIONS_DIR")
        else Settings.conversations_dir,
        conversation_history_max_turns=_env_int(
            "MEDIARABIC_CONVERSATION_HISTORY_MAX_TURNS", Settings.conversation_history_max_turns
        ),
        include_conversation_history_context=os.environ.get(
            "MEDIARABIC_INCLUDE_CONVERSATION_HISTORY_CONTEXT", "0"
        )
        not in ("0", "false", "False"),
        rag_rewrite_mode=rag_rewrite_mode,
        rag_rewrite_mode_warning=rag_rewrite_mode_warning,
        tokenizer_override=Path(os.environ["MEDIARABIC_TOKENIZER_OVERRIDE"])
        if os.environ.get("MEDIARABIC_TOKENIZER_OVERRIDE")
        else None,
    )

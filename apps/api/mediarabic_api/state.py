"""Loaded application state (model, tokenizer, config, RAG status).

Loaded once at startup and stashed on ``app.state``. The model is optional so the
service (and the meta endpoints / tests) can run even when the checkpoint is
missing or model loading is disabled.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .checkpoint_audit import CheckpointAudit, audit_checkpoint
from .conversation import ConversationStore
from .settings import Settings


def _resolve_device(requested: str) -> str:
    import torch

    if requested and requested != "auto":
        return requested
    return "cuda" if torch.cuda.is_available() else "cpu"


# the tokenizer-lock file this module verifies tokenizer
# artifacts against. If a future candidate needs a different locked
# tokenizer, this constant (and the sha256/vocab_size values it points at)
# is the one place to extend -- deliberately not made configurable via env
# var, so neither the explicit override nor the built-in default profile
# below can be pointed at an unverified lock file.
_CANDIDATE_TOKENIZER_LOCK_PATH = (
    Path("models") / "research" / "model_120m" / "runs" / "mediarabic_60m_sanity_v0" / "tokenizer.lock.json"
)


@dataclass(frozen=True)
class CheckpointTokenizerProfile:
    """a built-in, versioned (checkpoint_marker, tokenizer,
    lock file) binding, so a known checkpoint resolves its own correct
    tokenizer WITHOUT requiring a human to remember to set
    ``MEDIARABIC_TOKENIZER_OVERRIDE``. Matched the same way
    ``checkpoint_audit.classify_checkpoint_path()`` matches checkpoint
    kinds: a substring marker against the configured checkpoint path,
    most-specific-first."""

    checkpoint_marker: str
    tokenizer_path: Path  # repo-root-relative
    lock_path: Path  # repo-root-relative
    expected_vocab_size: int


# the promoted 60M checkpoint's approved tokenizer v2 artifact,
# resolved by default (no environment variable required) for both the
# best-by-validation-loss and final checkpoints of this run. Adding a future
# checkpoint's own default tokenizer binding is a new row here, never a
# change to the checkpoint's own saved config/tensor file.
_KNOWN_CHECKPOINT_TOKENIZER_PROFILES: tuple[CheckpointTokenizerProfile, ...] = (
    CheckpointTokenizerProfile(
        checkpoint_marker="real_sft_v0/best_sft_v0",
        tokenizer_path=Path("data") / "tokenizer_v2" / "artifacts" / "mediarabic_tokenizer_v2_32k_external_v1.model",
        lock_path=_CANDIDATE_TOKENIZER_LOCK_PATH,
        expected_vocab_size=32000,
    ),
    CheckpointTokenizerProfile(
        checkpoint_marker="real_sft_v0/final_sft_v0",
        tokenizer_path=Path("data") / "tokenizer_v2" / "artifacts" / "mediarabic_tokenizer_v2_32k_external_v1.model",
        lock_path=_CANDIDATE_TOKENIZER_LOCK_PATH,
        expected_vocab_size=32000,
    ),
)


def _find_checkpoint_tokenizer_profile(checkpoint_path: Path) -> CheckpointTokenizerProfile | None:
    text = str(checkpoint_path).replace("\\", "/")
    for profile in _KNOWN_CHECKPOINT_TOKENIZER_PROFILES:
        if profile.checkpoint_marker in text:
            return profile
    return None


def _verify_tokenizer_against_lock(
    resolved: Path, lock_path: Path, *, expected_vocab_size: int, source_label: str
) -> Path:
    """Shared verification: sha256 of the ``.model`` (and ``.vocab``, if
    present) against ``lock_path``, plus a sanity check that the lock file
    itself claims the expected vocab size. Fails loudly (raises) on any
    mismatch -- never silently falls back to a different tokenizer. Used by
    both the explicit ``MEDIARABIC_TOKENIZER_OVERRIDE`` path and the
    built-in default checkpoint-tokenizer profile, so both get
    identical, real verification -- read-only, never writes to the
    tokenizer path, the lock file, or anything else.
    """

    if not resolved.exists():
        raise FileNotFoundError(
            f"{source_label} path does not exist: {resolved}. This must point at "
            "the locked tokenizer v2 artifact, e.g. "
            "data/tokenizer_v2/artifacts/mediarabic_tokenizer_v2_32k_external_v1.model."
        )

    if not lock_path.exists():
        raise FileNotFoundError(
            f"Tokenizer lock file not found: {lock_path} -- refusing to load "
            f"{source_label} without a lock file to verify it against."
        )
    lock = json.loads(lock_path.read_text(encoding="utf-8"))

    if lock.get("vocab_size") != expected_vocab_size:
        raise ValueError(
            f"Tokenizer lock file {lock_path} declares vocab_size "
            f"{lock.get('vocab_size')}, expected exactly {expected_vocab_size} for "
            f"{source_label}. Refusing to proceed with an unexpected lock file."
        )

    actual_model_sha256 = hashlib.sha256(resolved.read_bytes()).hexdigest()
    if actual_model_sha256 != lock["tokenizer_model_sha256"]:
        raise ValueError(
            f"{source_label} sha256 mismatch: locked {lock['tokenizer_model_sha256']}, "
            f"actual {actual_model_sha256} for {resolved}. Refusing to load a "
            f"tokenizer that does not match the locked, accepted artifact "
            f"({lock_path}) -- this is a fail-loud safety check, not a warning "
            "that can be bypassed."
        )

    vocab_path = resolved.with_suffix(".vocab")
    if vocab_path.exists():
        actual_vocab_sha256 = hashlib.sha256(vocab_path.read_bytes()).hexdigest()
        if actual_vocab_sha256 != lock["tokenizer_vocab_sha256"]:
            raise ValueError(
                f"{source_label} .vocab sha256 mismatch: locked "
                f"{lock['tokenizer_vocab_sha256']}, actual {actual_vocab_sha256} "
                f"for {vocab_path}."
            )

    return resolved


def _verify_tokenizer_override(override_path: Path, repo_root: Path) -> Path:
    """Verify an opt-in MEDIARABIC_TOKENIZER_OVERRIDE path against the
    locked, accepted tokenizer v2 artifact before it is ever loaded."""

    resolved = override_path if override_path.is_absolute() else repo_root / override_path
    return _verify_tokenizer_against_lock(
        resolved,
        repo_root / _CANDIDATE_TOKENIZER_LOCK_PATH,
        expected_vocab_size=32000,
        source_label="MEDIARABIC_TOKENIZER_OVERRIDE",
    )


def resolve_tokenizer_path(settings: Settings, model_config: Any) -> Path:
    """Resolve which tokenizer file to load for the currently-configured checkpoint.

    Precedence:

    1. Explicit ``settings.tokenizer_override`` (``MEDIARABIC_TOKENIZER_OVERRIDE``),
       if set -- verified against the locked tokenizer v2 artifact, same as
       every prior phase. Always wins, so an operator can still deliberately
       point any checkpoint at a specific tokenizer for testing.
    2. A built-in ``CheckpointTokenizerProfile`` (see
       ``_KNOWN_CHECKPOINT_TOKENIZER_PROFILES``) if ``settings.checkpoint_path``
       matches one -- this is how the promoted 60M checkpoint resolves its
       own correct tokenizer by DEFAULT, with no environment variable
       required, and without ever touching the checkpoint's own (broken)
       saved ``tokenizer_path`` or rewriting the checkpoint file itself.
       Verified against that profile's own lock file exactly like an
       explicit override.
    3. The checkpoint's own saved ``model_config.tokenizer_path`` (unchanged
       legacy behavior from before Phase 9.18) -- what the 21M rollback
       profile and any other not-yet-profiled checkpoint still use. Fails
       with a clear message (naming ``MEDIARABIC_TOKENIZER_OVERRIDE`` as the
       fix) if that path does not exist, instead of a generic "could not
       load" error from deeper in the SentencePiece loader.

    Never silently falls back from one tier to another on a VERIFICATION
    failure (mismatched hash/vocab) -- only tier 1 -> 2 -> 3 selection based
    on what is CONFIGURED is automatic; once a tier is selected, verification
    failure always raises.
    """

    if settings.tokenizer_override is not None:
        return _verify_tokenizer_override(Path(settings.tokenizer_override), settings.repo_root)

    profile = _find_checkpoint_tokenizer_profile(settings.checkpoint_path)
    if profile is not None:
        resolved = settings.repo_root / profile.tokenizer_path
        return _verify_tokenizer_against_lock(
            resolved,
            settings.repo_root / profile.lock_path,
            expected_vocab_size=profile.expected_vocab_size,
            source_label=f"default tokenizer profile for {settings.checkpoint_path.name}",
        )

    default_path = settings.repo_root / model_config.tokenizer_path
    if not default_path.exists():
        raise FileNotFoundError(
            f"Checkpoint's own tokenizer_path does not exist: {default_path}. "
            "If this is a research checkpoint whose saved config points at a "
            "placeholder tokenizer path that was never populated, either add a "
            "CheckpointTokenizerProfile for it in state.py, or set "
            "MEDIARABIC_TOKENIZER_OVERRIDE to the correct tokenizer v2 artifact "
            "as an explicit escape hatch (see "
            "models/research/model_120m/runs/mediarabic_60m_sanity_v0/"
            "tokenizer.lock.json / candidate_profile_60m_best.md). Do not point "
            "MEDIARABIC_CHECKPOINT at an unprofiled checkpoint with a broken "
            "tokenizer_path without also setting MEDIARABIC_TOKENIZER_OVERRIDE."
        )
    return default_path


@dataclass
class AppState:
    settings: Settings
    device: str
    model: Any | None = None
    tokenizer: Any | None = None
    model_config: Any | None = None
    checkpoint_meta: dict[str, Any] | None = None
    rag_config: Any | None = None
    rag_index_size: int = 0
    qdrant_available: bool = False
    qdrant_message: str = ""
    model_error: str = ""
    checkpoint_audit: CheckpointAudit | None = None
    # local, session-scoped conversation history. `None` is a
    # valid state (e.g. tests that build AppState directly without one) --
    # callers must treat "no store" the same as "no history available",
    # never crash.
    conversation_store: ConversationStore | None = None
    # which tokenizer was actually resolved and how, for /health
    # and provenance transparency. `tokenizer_source` is one of
    # "override" | "default_profile" | "checkpoint_native" (see
    # resolve_tokenizer_path()'s three precedence tiers); "override" and
    # "default_profile" both go through real sha256 lock-file verification
    # (`tokenizer_lock_verified=True`), "checkpoint_native" trusts the
    # checkpoint's own already-existing saved tokenizer_path (unverified
    # against any lock file, same as every phase before Phase 9.18).
    tokenizer_path: Path | None = None
    tokenizer_source: str | None = None
    tokenizer_lock_verified: bool = False

    @property
    def model_loaded(self) -> bool:
        return self.model is not None


def load_app_state(settings: Settings) -> AppState:
    device = _resolve_device(settings.device)
    state = AppState(settings=settings, device=device)
    state.conversation_store = ConversationStore(settings.conversations_dir)

    # describe the configured checkpoint (never switches it) before
    # anything else, so it's always available even if model loading fails.
    state.checkpoint_audit = audit_checkpoint(settings.checkpoint_path)
    if state.checkpoint_audit.warning:
        print(f"WARNING: {state.checkpoint_audit.warning}")
    if settings.answer_mode_warning:
        print(f"WARNING: {settings.answer_mode_warning}")

    # RAG config + local index size + qdrant health (never fatal).
    try:
        from mediarabic_core.rag import load_rag_config
        from mediarabic_core.rag.qdrant_store import check_qdrant
        from mediarabic_core.rag.retrieval import load_local_index

        state.rag_config = load_rag_config()
        state.rag_index_size = len(load_local_index())
        status = check_qdrant(state.rag_config)
        state.qdrant_available = status.available
        state.qdrant_message = status.message
    except Exception as exc:  # pragma: no cover
        state.qdrant_message = f"rag init error: {exc}"

    if not settings.load_model:
        return state

    # Model + tokenizer (optional; report error instead of crashing).
    try:
        from mediarabic_core.model.checkpointing import model_from_checkpoint
        from mediarabic_core.tokenizer import load_sentencepiece_tokenizer

        if not settings.checkpoint_path.exists():
            raise FileNotFoundError(f"Checkpoint not found: {settings.checkpoint_path}")
        model, ckpt = model_from_checkpoint(str(settings.checkpoint_path), device)
        model.eval()
        tokenizer_path = resolve_tokenizer_path(settings, model.config)
        tokenizer = load_sentencepiece_tokenizer(tokenizer_path)

        # generic safety net, independent of whether an override
        # was used -- a tokenizer/model vocab_size mismatch (wrong override,
        # or a checkpoint whose native tokenizer_path happens to point at an
        # incompatible tokenizer) is never silently tolerated.
        actual_vocab_size = int(tokenizer.GetPieceSize())
        if actual_vocab_size != model.config.vocab_size:
            raise ValueError(
                f"Tokenizer vocab_size ({actual_vocab_size}) from {tokenizer_path} does not "
                f"match model config vocab_size ({model.config.vocab_size}) for checkpoint "
                f"{settings.checkpoint_path}. Refusing to proceed with a mismatched "
                "tokenizer/model pairing."
            )
        if settings.tokenizer_override is not None and actual_vocab_size != 32000:
            raise ValueError(
                f"MEDIARABIC_TOKENIZER_OVERRIDE resolved to vocab_size {actual_vocab_size}, "
                "expected exactly 32000 (the locked tokenizer v2 32k external v1 artifact). "
                "Refusing to proceed with an unexpected tokenizer/candidate pairing."
            )
        # same defense-in-depth check as above, extended to the
        # built-in default checkpoint-tokenizer profile path.
        profile = _find_checkpoint_tokenizer_profile(settings.checkpoint_path)
        if profile is not None and actual_vocab_size != profile.expected_vocab_size:
            raise ValueError(
                f"Default tokenizer profile for {settings.checkpoint_path.name} resolved to "
                f"vocab_size {actual_vocab_size}, expected exactly {profile.expected_vocab_size}. "
                "Refusing to proceed with an unexpected tokenizer/checkpoint pairing."
            )

        state.model = model
        state.tokenizer = tokenizer
        state.model_config = model.config
        state.checkpoint_meta = ckpt.get("meta", {})
        state.checkpoint_audit = audit_checkpoint(
            settings.checkpoint_path, param_count=model.num_parameters()
        )
        state.tokenizer_path = tokenizer_path
        if settings.tokenizer_override is not None:
            state.tokenizer_source = "override"
            state.tokenizer_lock_verified = True
        elif profile is not None:
            state.tokenizer_source = "default_profile"
            state.tokenizer_lock_verified = True
        else:
            state.tokenizer_source = "checkpoint_native"
            state.tokenizer_lock_verified = False
    except Exception as exc:
        state.model_error = str(exc)

    return state

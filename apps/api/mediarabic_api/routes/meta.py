"""Meta / service endpoints: /health, /model-card, /safety-policy."""

from __future__ import annotations

from fastapi import APIRouter, Request

from ..safety import DISCLAIMER

router = APIRouter()

# Phase 9.22: maps a checkpoint_audit "kind" to a short profile id + a plain
# promotion-status sentence for /health. Anything not in this table (e.g. an
# explicitly-loaded run6/other checkpoint) reports as "custom" -- neither the
# promoted default nor the legacy rollback profile.
_PROFILE_BY_CHECKPOINT_KIND: dict[str, tuple[str, str]] = {
    "sft_60m_promoted_default_best": (
        "60m_research_demo",
        "60M model promoted to the default local research/demo profile "
        "(Phase 9.22) -- private guided university/research use only, not "
        "medically validated, not approved for public or unattended use.",
    ),
    "sft_60m_promoted_default_final": (
        "60m_research_demo_final_variant",
        "60M final-checkpoint sibling of the promoted default (never "
        "separately evaluated) -- private guided university/research use "
        "only, not medically validated, not approved for public or "
        "unattended use.",
    ),
    "sft_v0_legacy_rollback": (
        "legacy_21m_rollback",
        "Legacy 21M rollback profile active (the default prior to Phase "
        "9.22's 60M promotion) -- fully supported, not deprecated. Same "
        "research/demo-only scope as the promoted default.",
    ),
}
_DEFAULT_PROFILE = (
    "custom",
    "Custom/explicit checkpoint configuration -- neither the promoted 60M "
    "default nor the legacy 21M rollback profile.",
)

_TOKENIZER_VERSION_BY_SOURCE: dict[str, str] = {
    "override": "v2",
    "default_profile": "v2",
    "checkpoint_native": "v0_legacy",
}


def _profile_metadata(state) -> dict:
    audit = state.checkpoint_audit
    kind = audit.kind if audit is not None else None
    profile_id, promotion_status = _PROFILE_BY_CHECKPOINT_KIND.get(kind, _DEFAULT_PROFILE)
    return {
        "id": profile_id,
        "promotion_status": promotion_status,
        "tokenizer_version": _TOKENIZER_VERSION_BY_SOURCE.get(state.tokenizer_source, "unknown"),
        "tokenizer_path": str(state.tokenizer_path) if state.tokenizer_path else None,
        "tokenizer_source": state.tokenizer_source,
        "tokenizer_lock_verified": state.tokenizer_lock_verified,
    }


@router.get("/health")
async def health(request: Request) -> dict:
    state = request.app.state.app_state
    cfg = state.model_config
    return {
        "status": "ok",
        "model_loaded": state.model_loaded,
        "model_error": state.model_error or None,
        "checkpoint": str(state.settings.checkpoint_path),
        "device": state.device,
        "model": None
        if cfg is None
        else {
            "architecture": cfg.architecture,
            "n_layers": cfg.n_layers,
            "d_model": cfg.d_model,
            "vocab_size": cfg.vocab_size,
            "max_seq_len": cfg.max_seq_len,
        },
        "rag": {
            "local_index_chunks": state.rag_index_size,
            "backend": state.settings.rag_backend,
            "qdrant_available": state.qdrant_available,
            "qdrant_message": state.qdrant_message,
        },
        # Phase 8.4: model-first development controls + checkpoint transparency.
        "answer_mode": state.settings.answer_mode,
        "answer_mode_warning": state.settings.answer_mode_warning,
        # Phase 8.13: anchored-generation strategy transparency.
        "generation_strategy": state.settings.generation_strategy,
        "generation_strategy_warning": state.settings.generation_strategy_warning,
        # Phase 8.21: RAG-grounded answer regeneration transparency.
        "rag_rewrite_mode": state.settings.rag_rewrite_mode,
        "rag_rewrite_mode_warning": state.settings.rag_rewrite_mode_warning,
        "checkpoint_audit": None if state.checkpoint_audit is None else state.checkpoint_audit.to_dict(),
        # Phase 9.18: internal-candidate tokenizer override transparency.
        # None (default) whenever MEDIARABIC_TOKENIZER_OVERRIDE is unset --
        # byte-identical to every prior phase's /health shape in that case.
        "tokenizer_override": str(state.settings.tokenizer_override) if state.settings.tokenizer_override else None,
        # Phase 9.22: which default/rollback profile is active, and how its
        # tokenizer was resolved -- never a medical-validation claim.
        "profile": _profile_metadata(state),
    }


def _read_doc(request: Request, relative: str) -> str:
    path = request.app.state.app_state.settings.repo_root / relative
    if path.exists():
        return path.read_text(encoding="utf-8")
    return ""


@router.get("/model-card")
async def model_card(request: Request) -> dict:
    state = request.app.state.app_state
    cfg = state.model_config
    return {
        "markdown": _read_doc(request, "docs/MODEL_CARD.md"),
        "runtime_config": None
        if cfg is None
        else {
            "architecture": cfg.architecture,
            "n_layers": cfg.n_layers,
            "n_heads": cfg.n_heads,
            "d_model": cfg.d_model,
            "d_ff": cfg.d_ff,
            "vocab_size": cfg.vocab_size,
            "max_seq_len": cfg.max_seq_len,
            "checkpoint": str(state.settings.checkpoint_path),
        },
    }


@router.get("/safety-policy")
async def safety_policy(request: Request) -> dict:
    return {
        "disclaimer": DISCLAIMER,
        "markdown": _read_doc(request, "docs/SAFETY.md"),
    }

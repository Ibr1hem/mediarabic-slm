"""Checkpoint provenance/audit helpers (Phase 8.4).

Answers "which checkpoint is actually being served, and is it any good" from
the path/filename alone (cheap, no torch import required) -- shared by
``state.py`` (so every request's provenance can report it), ``routes/meta.py``
(``/health``), and ``scripts/inspect_served_model_v0.py`` so all three describe
the exact same checkpoint the exact same way. This module never switches the
configured checkpoint; it only describes it.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

_BOOSTER_OVERFIT_WARNING = (
    "This checkpoint is a DELIBERATE BOOSTER-OVERFIT diagnostic (Phase 8.9 Part A) "
    "-- trained repeatedly on only ~84 booster rows until train loss collapsed, to "
    "test whether the model CAN learn a pattern at all. It is NOT a real trained "
    "model and must never be served or treated as a quality upgrade."
)

_60M_CANDIDATE_WARNING = (
    "This is the 60M model used by default for local research demos. It is NOT "
    "public-demo-approved, NOT production-approved, and NOT a "
    "medical-correctness claim; it is not an AI doctor and must never be "
    "used for diagnosis, prescription, dosage, or emergency decisions "
    "(those remain structurally refused by routing regardless of "
    "checkpoint). Its own saved config points at an unpopulated tokenizer "
    "path -- the actual tokenizer is resolved automatically via a built-in, "
    "sha256-verified default profile (see state.py's "
    "resolve_tokenizer_path()); MEDIARABIC_TOKENIZER_OVERRIDE remains an "
    "optional explicit escape hatch. See docs/MODEL_CARD.md."
)

_21M_LEGACY_ROLLBACK_WARNING = (
    "This is the legacy 21M checkpoint, used before the 60M model. It remains a fully supported, "
    "tested ROLLBACK PROFILE -- not "
    "deprecated, not removed. Same research/demo-only scope: not a "
    "medical-correctness claim, not approved for public/production/"
    "unattended use."
)

# Ordered most-specific-marker-first: e.g. "tiny_20m_sft_v1_masked_smoke" and
# "tiny_20m_sft_v2_run1" both contain the plain "tiny_20m_sft" substring, so
# every more-specific v1/v2/smoke/overfit marker must be checked before it.
# Each entry: (path marker, kind, label, is_smoke, custom warning or None to
# fall back to the generic smoke/missing-file warning in audit_checkpoint()).
_KNOWN_KINDS: tuple[tuple[str, str, str, bool, str | None], ...] = (
    (
        "real_sft_v0/best_sft_v0",
        "sft_60m_promoted_default_best",
        "60M model, best-by-validation-loss checkpoint, used by default",
        False,
        _60M_CANDIDATE_WARNING,
    ),
    (
        "real_sft_v0/final_sft_v0",
        "sft_60m_promoted_default_final",
        "60M model, final checkpoint, never evaluated",
        False,
        _60M_CANDIDATE_WARNING,
    ),
    (
        "tiny_20m_sft_v1_masked_smoke",
        "sft_v1_smoke",
        "SFT v1 (masked smoke checkpoint -- only a few optimizer steps, not a real trained model)",
        True,
        None,
    ),
    (
        "tiny_20m_sft_v1_smoke",
        "sft_v1_smoke",
        "SFT v1 (smoke checkpoint -- only 2 optimizer steps, not a real trained model)",
        True,
        None,
    ),
    (
        "tiny_20m_sft_v2_smoke",
        "sft_v2_smoke",
        "SFT v2 (smoke checkpoint -- only a few optimizer steps, not a real trained model)",
        True,
        None,
    ),
    (
        "tiny_20m_sft_v2_booster_overfit",
        "sft_v2_booster_overfit",
        "SFT v2 booster-overfit (Phase 8.9 diagnostic capacity test, NOT a serving candidate)",
        True,
        _BOOSTER_OVERFIT_WARNING,
    ),
    (
        "tiny_20m_sft_v2_run6_concept_anchor",
        "sft_v2_run6_concept_anchor",
        "SFT v2 run6 (concept-family generalization with strengthened per-concept "
        "anchoring/dosage, Phase 8.12 -- 24-32 rows/concept, up from "
        "run5_generalization's ~8-9)",
        False,
        None,
    ),
    (
        "tiny_20m_sft_v2",
        "sft_v2",
        "SFT v2 run (trained on the combined SFT v1 + RAG-to-SFT v2 dataset, "
        "possibly with Phase 8.8/8.9 booster/curriculum data mixed in)",
        False,
        None,
    ),
    (
        "tiny_20m_sft_v1",
        "sft_v1",
        "SFT v1 (trained on the richer instruction_safety_v1 dataset)",
        False,
        None,
    ),
    (
        "tiny_20m_sft",
        "sft_v0_legacy_rollback",
        "SFT v0 (continued-trained on the same data used for Phase 4 "
        "pretraining) -- the LEGACY 21M default prior to Phase 9.22's "
        "promotion of the 60M checkpoint; still a fully supported rollback profile",
        False,
        _21M_LEGACY_ROLLBACK_WARNING,
    ),
    (
        "tiny_20m",
        "base",
        "Base pretrained checkpoint (no SFT/instruction tuning)",
        False,
        None,
    ),
)


@dataclass(frozen=True)
class CheckpointAudit:
    path: str
    exists: bool
    kind: str  # "base" | "sft_v0_legacy_rollback" | "sft_v1" | "sft_v1_smoke" | "sft_v2" | "sft_v2_smoke" | "sft_60m_promoted_default_best" | "sft_60m_promoted_default_final" | "unknown"
    label: str
    is_smoke: bool
    warning: str | None
    param_count: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def classify_checkpoint_path(path: str | Path) -> tuple[str, str, bool]:
    """Guess (kind, label, is_smoke) from the checkpoint's path/filename alone."""

    text = str(path).replace("\\", "/")
    for marker, kind, label, is_smoke, _custom_warning in _KNOWN_KINDS:
        if marker in text:
            return kind, label, is_smoke
    return "unknown", "Unknown checkpoint (path not recognized by any known naming pattern)", False


def _custom_warning_for(path: str | Path) -> str | None:
    text = str(path).replace("\\", "/")
    for marker, _kind, _label, _is_smoke, custom_warning in _KNOWN_KINDS:
        if marker in text:
            return custom_warning
    return None


def audit_checkpoint(path: str | Path, *, param_count: int | None = None) -> CheckpointAudit:
    """Describe the configured checkpoint without loading or switching it."""

    resolved = Path(path)
    exists = resolved.exists()
    kind, label, is_smoke = classify_checkpoint_path(path)

    warning: str | None = None
    if not exists:
        warning = f"Configured checkpoint path does not exist: {resolved}"
    else:
        # Phase 9.22 fix: a defined custom warning (e.g. the promoted 60M
        # default's research/demo-only notice, or the 21M legacy-rollback
        # notice) must always surface, not only for is_smoke kinds -- this
        # was previously dead code for any non-smoke entry with a custom
        # warning defined (e.g. the 60M candidate before this fix).
        warning = _custom_warning_for(path)
        if warning is None and is_smoke:
            warning = (
                "This checkpoint is a SMOKE-TRAINED checkpoint (only a couple of optimizer "
                "steps run to verify the training path works). It is NOT a real trained "
                "model and must not be treated as a quality upgrade over the served default."
            )

    return CheckpointAudit(
        path=str(resolved),
        exists=exists,
        kind=kind,
        label=label,
        is_smoke=is_smoke,
        warning=warning,
        param_count=param_count,
    )

"""Config for the MediArabic tiny decoder-only model.

The config is intentionally small and explicit. It is loaded from YAML and the
``vocab_size`` can be resolved from the trained SentencePiece tokenizer so the
model head always matches the tokenizer.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml


# packages/mediarabic_core/model/config.py -> repo root is parents[3].
REPO_ROOT = Path(__file__).resolve().parents[3]

_AUTO_VOCAB = {None, "auto", "tokenizer", 0, "0"}


class ModelConfigError(ValueError):
    """Raised when a model config is invalid."""


@dataclass
class ModelConfig:
    """Static description of the tiny decoder-only Transformer."""

    vocab_size: int
    max_seq_len: int = 512
    n_layers: int = 6
    n_heads: int = 8
    d_model: int = 512
    d_ff: int = 1024
    dropout: float = 0.1
    attention_dropout: float = 0.0
    rope_theta: float = 10000.0
    tie_embeddings: bool = True
    norm_type: str = "rmsnorm"
    mlp_type: str = "swiglu"
    norm_eps: float = 1e-5
    init_std: float = 0.02
    architecture: str = "decoder_only_transformer"
    tokenizer_path: str = "models/tokenizer/mediarabic_spm_v0.model"

    def __post_init__(self) -> None:
        if self.d_model % self.n_heads != 0:
            raise ModelConfigError(
                f"d_model ({self.d_model}) must be divisible by n_heads ({self.n_heads})."
            )
        if self.head_dim % 2 != 0:
            raise ModelConfigError(
                f"head_dim ({self.head_dim}) must be even for rotary embeddings."
            )
        if self.norm_type not in {"rmsnorm", "layernorm"}:
            raise ModelConfigError("norm_type must be 'rmsnorm' or 'layernorm'.")
        if self.mlp_type not in {"swiglu", "gelu"}:
            raise ModelConfigError("mlp_type must be 'swiglu' or 'gelu'.")
        if self.vocab_size <= 0:
            raise ModelConfigError("vocab_size must be a positive integer.")

    @property
    def head_dim(self) -> int:
        return self.d_model // self.n_heads

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ModelConfig":
        known = {f for f in cls.__dataclass_fields__}  # type: ignore[attr-defined]
        unknown = sorted(set(data) - known)
        if unknown:
            raise ModelConfigError(f"Unknown config fields: {', '.join(unknown)}.")
        return cls(**data)


def _resolve_path(path: str | Path) -> Path:
    candidate = Path(path)
    if not candidate.is_absolute():
        candidate = REPO_ROOT / candidate
    return candidate


def resolve_vocab_size_from_tokenizer(tokenizer_path: str | Path) -> int:
    """Return the piece count of the trained SentencePiece tokenizer."""

    import sentencepiece as spm

    resolved = _resolve_path(tokenizer_path)
    if not resolved.exists():
        raise ModelConfigError(f"Tokenizer model not found: {resolved}")
    processor = spm.SentencePieceProcessor()
    if not processor.Load(str(resolved)):
        raise ModelConfigError(f"Could not load tokenizer: {resolved}")
    return int(processor.GetPieceSize())


def load_config(path: str | Path) -> ModelConfig:
    """Load a model config from YAML, resolving ``vocab_size: auto`` if needed."""

    config_path = _resolve_path(path)
    raw = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ModelConfigError("Model config must be a mapping.")

    data = dict(raw)
    vocab = data.get("vocab_size")
    if vocab in _AUTO_VOCAB:
        tokenizer_path = data.get("tokenizer_path", ModelConfig.tokenizer_path)
        data["vocab_size"] = resolve_vocab_size_from_tokenizer(tokenizer_path)
    return ModelConfig.from_dict(data)

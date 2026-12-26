"""Save / load checkpoints for the tiny MediArabic model.

A checkpoint is a single ``.pt`` file containing the model state dict, the config
(as a plain dict so it can be reconstructed without importing anything special),
optimizer state, and training bookkeeping.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch

from .config import ModelConfig
from .transformer import TinyDecoderLM, build_model


def save_checkpoint(
    path: str | Path,
    model: TinyDecoderLM,
    *,
    optimizer: Any | None = None,
    step: int = 0,
    epoch: int = 0,
    best_val_loss: float | None = None,
    meta: dict[str, Any] | None = None,
) -> Path:
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "format_version": 1,
        "config": model.config.to_dict(),
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict() if optimizer is not None else None,
        "step": step,
        "epoch": epoch,
        "best_val_loss": best_val_loss,
        "meta": meta or {},
    }
    torch.save(payload, out_path)
    return out_path


def load_checkpoint(path: str | Path, map_location: str | torch.device = "cpu") -> dict[str, Any]:
    checkpoint_path = Path(path)
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
    # weights_only=False: we intentionally store the config dict alongside weights.
    return torch.load(checkpoint_path, map_location=map_location, weights_only=False)


def model_from_checkpoint(
    path: str | Path, map_location: str | torch.device = "cpu"
) -> tuple[TinyDecoderLM, dict[str, Any]]:
    """Rebuild the model from a checkpoint and load its weights."""

    checkpoint = load_checkpoint(path, map_location=map_location)
    config = ModelConfig.from_dict(dict(checkpoint["config"]))
    model = build_model(config)
    model.load_state_dict(checkpoint["model_state"])
    model.to(map_location)
    return model, checkpoint

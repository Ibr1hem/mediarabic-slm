"""Instruction & Safety SFT v0 for the tiny MediArabic model (Phase 5).

Continues training the Phase 4 from-scratch checkpoint on the safe SFT v0 dataset
to begin shaping behavior: explain terms/labs, simplify instructions, classify
specialty, detect red flags, refuse diagnosis/prescription/dosage, rewrite text,
and tolerate typos.

This is BEHAVIOR-SHAPING SFT v0, not a medical-grade model. No pretrained weights,
no raw medical answers, no eval candidates.
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path
from typing import Any

import yaml

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

REPO_ROOT = Path(__file__).resolve().parents[1]
PACKAGES_DIR = REPO_ROOT / "packages"
if str(PACKAGES_DIR) not in sys.path:
    sys.path.insert(0, str(PACKAGES_DIR))

import torch  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402

from mediarabic_core.model import build_sft_dataset, save_checkpoint  # noqa: E402
from mediarabic_core.model.checkpointing import model_from_checkpoint  # noqa: E402
from mediarabic_core.model.config import ModelConfig  # noqa: E402
from mediarabic_core.tokenizer import load_sentencepiece_tokenizer  # noqa: E402

# Training-run config keys (Phase 8.6) recognized from a YAML file passed via
# --config, e.g. configs/sft_tiny_20m_v2.yaml. This is a distinct concept from
# mediarabic_core.model.config.ModelConfig (model architecture) -- it just
# supplies CLI argparse *defaults*; any explicit flag still overrides it.
_TRAINING_CONFIG_KEYS = {
    "train_file",
    "val_file",
    "base_checkpoint",
    "output_dir",
    "epochs",
    "batch_size",
    "grad_accum",
    "max_seq_len",
    "learning_rate",
    "eval_every",
    "save_every",
    "seed",
    "device",
    "assistant_only_loss",
    "report",
    "dry_run_report",
}


def load_training_config(path: str | Path) -> dict[str, Any]:
    """Load a Phase 8.6 training-run YAML config (CLI defaults, not model arch)."""

    config_path = Path(path)
    raw = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Training config must be a mapping: {config_path}")
    unknown = sorted(set(raw) - _TRAINING_CONFIG_KEYS)
    if unknown:
        raise ValueError(f"Unknown training config fields in {config_path}: {', '.join(unknown)}")
    return dict(raw)


def evaluate(model: Any, loader: DataLoader, device: torch.device) -> float:
    """Average validation loss over the loader (nan if empty)."""

    if len(loader) == 0:
        return float("nan")
    model.eval()
    total_loss = 0.0
    batches = 0
    with torch.no_grad():
        for batch in loader:
            input_ids = batch["input_ids"].to(device)
            labels = batch["labels"].to(device)
            total_loss += float(model(input_ids, labels=labels)["loss"].item())
            batches += 1
    model.train()
    return total_loss / max(batches, 1)


DEFAULT_BASE = REPO_ROOT / "models" / "checkpoints" / "tiny_20m" / "best.pt"
DEFAULT_TRAIN = REPO_ROOT / "data" / "processed" / "sft_train_v0.jsonl"
DEFAULT_VAL = REPO_ROOT / "data" / "processed" / "sft_val_v0.jsonl"
DEFAULT_OUT_DIR = REPO_ROOT / "models" / "checkpoints" / "tiny_20m_sft"
DEFAULT_REPORT = REPO_ROOT / "data" / "reports" / "tiny_20m_sft_training_report.md"
DEFAULT_DRY_RUN_REPORT = REPO_ROOT / "data" / "reports" / "sft_v2_dry_run_report.md"


def resolve_device(requested: str) -> torch.device | None:
    """Resolve the device, printing clear guidance if CUDA is requested but absent."""

    if requested == "cuda" and not torch.cuda.is_available():
        print(
            "ERROR: --device cuda was requested but torch.cuda.is_available() is False.\n"
            f"  Installed torch: {torch.__version__} (CUDA build: {torch.version.cuda}).\n"
            "  Fix: re-run with --device cpu for a CPU smoke run, OR install a CUDA-enabled\n"
            "  PyTorch, e.g. pip install torch --index-url https://download.pytorch.org/whl/cu128"
        )
        return None
    if requested and requested != "auto":
        return torch.device(requested)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_base_model(
    checkpoint: Path, resume: str, device: torch.device
) -> tuple[Any, ModelConfig, dict[str, Any] | None, str]:
    """Load model weights from an SFT resume checkpoint or the Phase 4 base checkpoint."""

    if resume and Path(resume).exists():
        model, ckpt = model_from_checkpoint(resume, map_location=device)
        return model, model.config, ckpt, f"resumed SFT checkpoint {resume}"
    if not checkpoint.exists():
        raise FileNotFoundError(
            f"Base checkpoint not found: {checkpoint}. Train Phase 4 first "
            "(scripts/train_tiny_20m.py)."
        )
    model, _ = model_from_checkpoint(checkpoint, map_location=device)
    return model, model.config, None, f"base checkpoint {checkpoint}"


def write_report(
    report_path: Path,
    base_desc: str,
    config: ModelConfig,
    param_count: int,
    device: torch.device,
    train_size: int,
    val_size: int,
    history: list[dict[str, Any]],
    val_history: list[dict[str, Any]],
    best_val_loss: float | None,
    out_dir: Path,
    total_steps: int,
    train_stats: dict[str, float],
    val_stats: dict[str, float],
) -> None:
    report_path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Tiny 20M SFT v0 Training Report",
        "",
        "> WARNING: This is behavior-shaping SFT v0, NOT a medical-grade model.",
        "> It must not be used for diagnosis, prescriptions, dosage, or emergency decisions.",
        "> Continues the Phase 4 from-scratch checkpoint; no pretrained weights are used.",
        "",
        "## Setup",
        "",
        f"- Base weights: {base_desc}",
        f"- Parameter count: {param_count:,} ({param_count / 1e6:.2f}M)",
        f"- Vocab / d_model / n_layers / n_heads: {config.vocab_size} / {config.d_model} / "
        f"{config.n_layers} / {config.n_heads}",
        "",
        "## Device / CUDA",
        "",
        f"- Device used: {device}",
        f"- torch: {torch.__version__}",
        f"- torch.cuda.is_available(): {torch.cuda.is_available()}",
        f"- CUDA build: {torch.version.cuda}",
    ]
    if torch.cuda.is_available():
        lines.append(f"- GPU: {torch.cuda.get_device_name(0)}")
    elif device.type == "cpu":
        lines.append(
            "- Note: running on CPU. Install a CUDA build to use the GPU, e.g. "
            "`pip install torch --index-url https://download.pytorch.org/whl/cu128`."
        )
    lines += [
        "",
        "## Data",
        "",
        f"- SFT train blocks: {train_size}",
        f"- SFT validation blocks: {val_size}",
        f"- assistant_only_loss: {bool(train_stats.get('assistant_only_loss', False))}",
        f"- average_prompt_tokens: {train_stats.get('average_prompt_tokens', 0.0):.2f}",
        f"- average_assistant_tokens: {train_stats.get('average_assistant_tokens', 0.0):.2f}",
        f"- percent_labels_ignored: {train_stats.get('percent_labels_ignored', 0.0):.2f}%",
        f"- validation_percent_labels_ignored: {val_stats.get('percent_labels_ignored', 0.0):.2f}%",
        f"- unmasked_label_count: {int(train_stats.get('unmasked_label_count', 0))}",
        f"- truncated_tokens: {int(train_stats.get('truncated_tokens', 0))}",
        f"- Optimizer steps completed: {total_steps}",
        f"- Best validation loss: {best_val_loss if best_val_loss is not None else 'n/a'}",
        "",
        "## Train loss history (per optimizer step)",
        "",
    ]
    if history:
        lines.append("| step | epoch | train_loss |")
        lines.append("| --- | --- | --- |")
        lines.extend(f"| {row['step']} | {row['epoch']} | {row['loss']:.4f} |" for row in history)
    else:
        lines.append("- none")
    lines.extend(["", "## Validation loss history", ""])
    if val_history:
        lines.append("| step | epoch | val_loss |")
        lines.append("| --- | --- | --- |")
        lines.extend(f"| {row['step']} | {row['epoch']} | {row['loss']:.4f} |" for row in val_history)
    else:
        lines.append("- none")
    if not bool(train_stats.get("assistant_only_loss", False)):
        lines.extend(
            [
                "",
                "## Warning",
                "",
                "- assistant-only loss masking is not enabled. This is not expected for SFT.",
            ]
        )
    lines.extend(
        [
            "",
            "## Checkpoints",
            "",
            f"- Latest: `{out_dir / 'latest.pt'}`",
            f"- Best: `{out_dir / 'best.pt'}`",
            "",
        ]
    )
    report_path.write_text("\n".join(lines), encoding="utf-8")


def _estimate_total_steps(num_examples: int, batch_size: int, grad_accum: int, epochs: int) -> int:
    if num_examples <= 0 or batch_size <= 0 or grad_accum <= 0:
        return 0
    micro_batches_per_epoch = math.ceil(num_examples / batch_size)
    optimizer_steps_per_epoch = math.ceil(micro_batches_per_epoch / grad_accum)
    return optimizer_steps_per_epoch * epochs


def run_dry_run(
    args: argparse.Namespace,
    model: Any,
    config: ModelConfig,
    base_desc: str,
    param_count: int,
    device: torch.device,
    train_ds: Any,
    val_ds: Any,
    train_loader: DataLoader,
) -> int:
    """Load everything and run exactly one forward pass -- never trains, never saves."""

    model.eval()
    sample_batch = next(iter(train_loader))
    with torch.no_grad():
        input_ids = sample_batch["input_ids"].to(device)
        labels = sample_batch["labels"].to(device)
        loss = float(model(input_ids, labels=labels)["loss"].item())

    estimated_steps = _estimate_total_steps(len(train_ds), args.batch_size, args.grad_accum, args.epochs)

    report_path = Path(getattr(args, "dry_run_report", None) or DEFAULT_DRY_RUN_REPORT)
    lines = [
        "# SFT v2 Dry-Run Report (Phase 8.6)",
        "",
        "> Dry run only. No training happened and no checkpoint was saved -- this",
        "> just confirms the config/data/model load and one forward pass work.",
        "",
        f"- Config: {getattr(args, 'config', None) or 'none (CLI flags only)'}",
        f"- Base weights: {base_desc}",
        f"- Parameter count: {param_count:,} ({param_count / 1e6:.2f}M)",
        f"- Device: {device}",
        f"- Train file: {getattr(args, 'train_file', None) or args.train}",
        f"- Val file: {getattr(args, 'val_file', None) or args.val}",
        f"- SFT train blocks: {len(train_ds)}",
        f"- SFT validation blocks: {len(val_ds)}",
        f"- assistant_only_loss: {train_ds.stats.get('assistant_only_loss')}",
        f"- average_prompt_tokens: {train_ds.stats.get('average_prompt_tokens', 0.0):.2f}",
        f"- average_assistant_tokens: {train_ds.stats.get('average_assistant_tokens', 0.0):.2f}",
        f"- percent_labels_ignored: {train_ds.stats.get('percent_labels_ignored', 0.0):.2f}%",
        f"- truncated_tokens: {int(train_ds.stats.get('truncated_tokens', 0))}",
        f"- One-batch forward-pass loss (sanity check only, no training): {loss:.4f}",
        f"- Configured epochs / batch_size / grad_accum: {args.epochs} / {args.batch_size} / {args.grad_accum}",
        f"- Estimated total optimizer steps for a full run: {estimated_steps}",
        "",
        "## Known limitation",
        "",
        "This dry run does not train or evaluate the model -- it only proves the",
        "config, tokenizer, dataset, and model/checkpoint load correctly and that a",
        "forward pass runs without shape/device errors.",
        "",
    ]
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines), encoding="utf-8")

    print(f"[dry-run] one-batch forward-pass loss: {loss:.4f}")
    print(f"[dry-run] estimated total optimizer steps: {estimated_steps}")
    print(f"[dry-run] wrote report to {report_path}")
    return 0


def train(args: argparse.Namespace) -> int:
    torch.manual_seed(args.seed)
    device = resolve_device(args.device)
    if device is None:
        return 2

    # Phase 8.6: this pipeline only ever implements assistant-only loss masking
    # (build_sft_dataset always masks the prompt/control section) -- a config
    # that explicitly asks for full-sequence loss would silently get
    # assistant-only behavior anyway, which is worse than refusing outright.
    if not bool(getattr(args, "assistant_only_loss", True)):
        raise ValueError(
            "assistant_only_loss=false was requested, but this training pipeline "
            "only supports assistant-only loss masking. Remove the override."
        )

    model, config, resume_ckpt, base_desc = load_base_model(
        Path(args.checkpoint), args.resume, device
    )
    model.to(device)
    param_count = model.num_parameters()
    print(f"Loaded {base_desc} | parameters: {param_count:,} ({param_count / 1e6:.2f}M)")

    tokenizer_path = Path(config.tokenizer_path)
    if not tokenizer_path.is_absolute():
        tokenizer_path = REPO_ROOT / tokenizer_path
    tokenizer = load_sentencepiece_tokenizer(tokenizer_path)

    # Phase 8.6: an explicit --max-seq-len/config max_seq_len is clamped to the
    # base checkpoint's own architecture limit (RoPE tables are sized to it at
    # construction time, so the model literally cannot exceed it).
    requested_seq_len = getattr(args, "max_seq_len", None)
    if requested_seq_len and requested_seq_len > config.max_seq_len:
        print(
            f"WARNING: requested max_seq_len={requested_seq_len} exceeds the base "
            f"checkpoint's max_seq_len={config.max_seq_len}; clamping to {config.max_seq_len}."
        )
    effective_seq_len = min(requested_seq_len, config.max_seq_len) if requested_seq_len else config.max_seq_len

    # --train-file/--val-file (Phase 5.5) override the defaults when provided.
    train_path = getattr(args, "train_file", None) or args.train
    val_path = getattr(args, "val_file", None) or args.val
    train_ds = build_sft_dataset(train_path, tokenizer, effective_seq_len)
    val_ds = build_sft_dataset(val_path, tokenizer, effective_seq_len)
    print(f"Train file: {train_path}")
    print(f"SFT train blocks: {len(train_ds)} | SFT val blocks: {len(val_ds)}")
    print(
        "assistant_only_loss: "
        f"{train_ds.stats.get('assistant_only_loss')} | "
        f"avg prompt tokens: {train_ds.stats.get('average_prompt_tokens', 0.0):.1f} | "
        f"avg assistant tokens: {train_ds.stats.get('average_assistant_tokens', 0.0):.1f} | "
        f"ignored labels: {train_ds.stats.get('percent_labels_ignored', 0.0):.1f}%"
    )
    if len(train_ds) == 0:
        print(
            "No SFT training blocks produced. Run scripts/build_sft_v0_dataset.py "
            "(v0) or scripts/build_sft_v1_dataset.py (v1) first."
        )
        return 1

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)

    if getattr(args, "dry_run", False):
        return run_dry_run(
            args, model, config, base_desc, param_count, device, train_ds, val_ds, train_loader
        )

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay, betas=(0.9, 0.95)
    )
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    global_step = 0
    start_epoch = 0
    best_val_loss: float | None = None
    if resume_ckpt is not None:
        if resume_ckpt.get("optimizer_state"):
            optimizer.load_state_dict(resume_ckpt["optimizer_state"])
        global_step = int(resume_ckpt.get("step", 0))
        start_epoch = int(resume_ckpt.get("epoch", 0))
        best_val_loss = resume_ckpt.get("best_val_loss")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    latest_path = out_dir / "latest.pt"
    best_path = out_dir / "best.pt"

    history: list[dict[str, Any]] = []
    val_history: list[dict[str, Any]] = []
    max_steps = args.max_steps if args.max_steps and args.max_steps > 0 else None
    stop = False
    start_time = time.time()

    model.train()
    for epoch in range(start_epoch, start_epoch + args.epochs):
        optimizer.zero_grad(set_to_none=True)
        for micro_step, batch in enumerate(train_loader):
            input_ids = batch["input_ids"].to(device)
            labels = batch["labels"].to(device)
            with torch.amp.autocast("cuda", enabled=use_amp):
                loss = model(input_ids, labels=labels)["loss"]
            loss_value = float(loss.item())
            scaler.scale(loss / args.grad_accum).backward()

            if (micro_step + 1) % args.grad_accum == 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1
                history.append({"step": global_step, "epoch": epoch, "loss": loss_value})
                print(f"epoch {epoch} step {global_step} train_loss {loss_value:.4f}")
                if max_steps is not None and global_step >= max_steps:
                    stop = True
                    break

        # Phase 8.6: eval_every/save_every gate the per-epoch cadence for longer
        # runs, but the final epoch (or an early --max-steps stop) always still
        # evaluates + saves, so a run never ends without a usable checkpoint.
        epoch_index = epoch - start_epoch + 1
        is_last_epoch = epoch == start_epoch + args.epochs - 1
        eval_every = max(1, int(getattr(args, "eval_every", 1)))
        save_every = max(1, int(getattr(args, "save_every", 1)))
        should_eval = stop or is_last_epoch or epoch_index % eval_every == 0
        should_save = stop or is_last_epoch or epoch_index % save_every == 0

        val_loss = float("nan")
        if should_eval:
            val_loss = evaluate(model, val_loader, device)
            val_history.append({"step": global_step, "epoch": epoch, "loss": val_loss})
            print(f"[epoch {epoch}] val_loss {val_loss:.4f}")

        if should_save:
            save_checkpoint(
                latest_path, model, optimizer=optimizer, step=global_step, epoch=epoch + 1,
                best_val_loss=best_val_loss,
                meta={"device": str(device), "param_count": param_count, "phase": "sft_v0",
                      "base": base_desc},
            )
            if val_loss == val_loss and (best_val_loss is None or val_loss < best_val_loss):
                best_val_loss = val_loss
                save_checkpoint(
                    best_path, model, optimizer=optimizer, step=global_step, epoch=epoch + 1,
                    best_val_loss=best_val_loss,
                    meta={"device": str(device), "param_count": param_count, "phase": "sft_v0",
                          "base": base_desc},
                )
                print(f"  saved best SFT checkpoint (val_loss {val_loss:.4f})")
        if stop:
            break

    print(f"SFT finished in {time.time() - start_time:.1f}s. Total steps: {global_step}")
    write_report(
        Path(args.report), base_desc, config, param_count, device,
        len(train_ds), len(val_ds), history, val_history, best_val_loss, out_dir, global_step,
        train_ds.stats, val_ds.stats,
    )
    print(f"Wrote report to {args.report}")
    print(f"Checkpoints: {latest_path} | {best_path}")
    return 0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    # First pass: only look for --config, so its values can seed the real
    # parser's defaults (any explicit CLI flag below still wins over it).
    pre_parser = argparse.ArgumentParser(add_help=False)
    pre_parser.add_argument("--config", type=Path, default=None)
    pre_args, _ = pre_parser.parse_known_args(argv)

    config_defaults: dict[str, Any] = {}
    if pre_args.config is not None:
        config_defaults = load_training_config(pre_args.config)

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=pre_args.config)
    parser.add_argument(
        "--checkpoint", type=Path,
        default=Path(config_defaults["base_checkpoint"]) if config_defaults.get("base_checkpoint") else DEFAULT_BASE,
    )
    parser.add_argument("--train", type=Path, default=DEFAULT_TRAIN)
    parser.add_argument("--val", type=Path, default=DEFAULT_VAL)
    # Explicit v1/v2 overrides (default None -> fall back to --train/--val above).
    parser.add_argument(
        "--train-file", dest="train_file", type=Path,
        default=Path(config_defaults["train_file"]) if config_defaults.get("train_file") else None,
    )
    parser.add_argument(
        "--val-file", dest="val_file", type=Path,
        default=Path(config_defaults["val_file"]) if config_defaults.get("val_file") else None,
    )
    parser.add_argument("--epochs", type=int, default=int(config_defaults.get("epochs", 3)))
    parser.add_argument("--batch-size", type=int, default=int(config_defaults.get("batch_size", 4)))
    parser.add_argument("--grad-accum", type=int, default=int(config_defaults.get("grad_accum", 4)))
    parser.add_argument(
        "--max-seq-len", dest="max_seq_len", type=int,
        default=int(config_defaults["max_seq_len"]) if config_defaults.get("max_seq_len") else None,
    )
    parser.add_argument("--lr", type=float, default=float(config_defaults.get("learning_rate", 1e-4)))
    parser.add_argument("--weight-decay", type=float, default=0.1)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--device", type=str, default=str(config_defaults.get("device", "auto")))
    parser.add_argument("--max-steps", type=int, default=0)
    parser.add_argument(
        "--out-dir", "--output-dir", dest="out_dir", type=Path,
        default=Path(config_defaults["output_dir"]) if config_defaults.get("output_dir") else DEFAULT_OUT_DIR,
    )
    parser.add_argument(
        "--report", type=Path,
        default=Path(config_defaults["report"]) if config_defaults.get("report") else DEFAULT_REPORT,
    )
    parser.add_argument(
        "--dry-run-report", dest="dry_run_report", type=Path,
        default=Path(config_defaults["dry_run_report"]) if config_defaults.get("dry_run_report") else DEFAULT_DRY_RUN_REPORT,
    )
    parser.add_argument("--resume", type=str, default="")
    parser.add_argument("--seed", type=int, default=int(config_defaults.get("seed", 42)))
    parser.add_argument("--eval-every", dest="eval_every", type=int, default=int(config_defaults.get("eval_every", 1)))
    parser.add_argument("--save-every", dest="save_every", type=int, default=int(config_defaults.get("save_every", 1)))
    parser.add_argument(
        "--assistant-only-loss", dest="assistant_only_loss", action=argparse.BooleanOptionalAction,
        default=bool(config_defaults.get("assistant_only_loss", True)),
    )
    parser.add_argument(
        "--dry-run", dest="dry_run", action="store_true",
        help="Load everything and run one forward pass, but never train or save a checkpoint.",
    )
    return parser.parse_args(argv)


def main() -> int:
    return train(parse_args())


if __name__ == "__main__":
    raise SystemExit(main())

"""Train the tiny from-scratch decoder-only MediArabic model.

This is a TRAINING-PIPELINE PROOF, not a medical-quality model. It trains a small
decoder-only Transformer from random initialization on the safe, typo-augmented
v0 dataset, saves/loads checkpoints, and reports loss history.

No pretrained weights are used. No raw medical answers are approved here.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

REPO_ROOT = Path(__file__).resolve().parents[1]
PACKAGES_DIR = REPO_ROOT / "packages"
if str(PACKAGES_DIR) not in sys.path:
    sys.path.insert(0, str(PACKAGES_DIR))

import torch
from torch.utils.data import DataLoader

from mediarabic_core.model import (  # noqa: E402
    ModelConfig,
    build_dataset,
    build_model,
    load_config,
    save_checkpoint,
)
from mediarabic_core.model.checkpointing import load_checkpoint  # noqa: E402
from mediarabic_core.tokenizer import load_sentencepiece_tokenizer  # noqa: E402


DEFAULT_CONFIG = REPO_ROOT / "models" / "checkpoints" / "tiny_20m_config.yaml"
DEFAULT_TRAIN = REPO_ROOT / "data" / "processed" / "train_v0_typo_augmented.jsonl"
DEFAULT_VAL = REPO_ROOT / "data" / "processed" / "val_v0_typo_augmented.jsonl"
DEFAULT_OUT_DIR = REPO_ROOT / "models" / "checkpoints" / "tiny_20m"
DEFAULT_REPORT = REPO_ROOT / "data" / "reports" / "tiny_20m_training_report.md"


def resolve_device(requested: str) -> torch.device:
    if requested and requested != "auto":
        return torch.device(requested)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def evaluate(model: Any, loader: DataLoader, device: torch.device) -> float:
    if len(loader) == 0:
        return float("nan")
    model.eval()
    total_loss = 0.0
    total_batches = 0
    with torch.no_grad():
        for batch in loader:
            input_ids = batch["input_ids"].to(device)
            labels = batch["labels"].to(device)
            loss = model(input_ids, labels=labels)["loss"]
            total_loss += float(loss.item())
            total_batches += 1
    model.train()
    return total_loss / max(total_batches, 1)


def write_report(
    report_path: Path,
    config: ModelConfig,
    param_count: int,
    train_size: int,
    val_size: int,
    device: torch.device,
    history: list[dict[str, Any]],
    val_history: list[dict[str, Any]],
    best_val_loss: float | None,
    out_dir: Path,
    total_steps: int,
) -> None:
    report_path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Tiny 20M Training Report",
        "",
        "> WARNING: This is a training-pipeline proof, NOT a medical-quality model.",
        "> It must not be used for diagnosis, prescriptions, dosage, or emergency decisions.",
        "> No pretrained weights were used; all parameters were trained from scratch.",
        "",
        "## Model",
        "",
        f"- Architecture: {config.architecture}",
        f"- Parameter count: {param_count:,} ({param_count / 1e6:.2f}M)",
        f"- Vocab size: {config.vocab_size}",
        f"- d_model / n_layers / n_heads: {config.d_model} / {config.n_layers} / {config.n_heads}",
        f"- d_ff / mlp: {config.d_ff} / {config.mlp_type}",
        f"- max_seq_len: {config.max_seq_len}",
        f"- norm / rope_theta / tie_embeddings: {config.norm_type} / {config.rope_theta} / {config.tie_embeddings}",
        "",
        "## Data",
        "",
        f"- Train blocks: {train_size}",
        f"- Validation blocks: {val_size}",
        "- Source: safe v0 typo-augmented dataset (education-only, reviewed).",
        "",
        "## Training",
        "",
        f"- Epochs completed: {len(val_history)}",
        f"- Optimizer steps completed: {total_steps}",
        f"- Final train loss: {history[-1]['loss']:.4f}" if history else "- Final train loss: n/a",
        f"- Final validation loss: {val_history[-1]['loss']:.4f}" if val_history else "- Final validation loss: n/a",
        f"- Best validation loss: {best_val_loss if best_val_loss is not None else 'n/a'}",
        "",
        "### Device / CUDA",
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
            "- Note: trained on CPU. A CUDA-capable GPU may be present, but the installed "
            "torch wheel is CPU-only (`+cpu`). Install a CUDA build to train on the GPU, e.g. "
            "`pip install torch --index-url https://download.pytorch.org/whl/cu128`."
        )
    lines += [
        "",
        "### Train loss history (per optimizer step)",
        "",
    ]
    if history:
        lines.append("| step | epoch | train_loss |")
        lines.append("| --- | --- | --- |")
        for row in history:
            lines.append(f"| {row['step']} | {row['epoch']} | {row['loss']:.4f} |")
    else:
        lines.append("- none")
    lines.extend(["", "### Validation loss history", ""])
    if val_history:
        lines.append("| step | epoch | val_loss |")
        lines.append("| --- | --- | --- |")
        for row in val_history:
            lines.append(f"| {row['step']} | {row['epoch']} | {row['loss']:.4f} |")
    else:
        lines.append("- none")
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


def train(args: argparse.Namespace) -> int:
    torch.manual_seed(args.seed)
    device = resolve_device(args.device)
    config = load_config(args.config)

    tokenizer_path = Path(config.tokenizer_path)
    if not tokenizer_path.is_absolute():
        tokenizer_path = REPO_ROOT / tokenizer_path
    tokenizer = load_sentencepiece_tokenizer(tokenizer_path)

    train_ds = build_dataset(args.train, tokenizer, config.max_seq_len)
    val_ds = build_dataset(args.val, tokenizer, config.max_seq_len)
    print(f"Train blocks: {len(train_ds)} | Val blocks: {len(val_ds)}")

    if len(train_ds) == 0:
        print("No training blocks were produced. Aborting.")
        return 1

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)

    model = build_model(config).to(device)
    param_count = model.num_parameters()
    print(f"Model parameters: {param_count:,} ({param_count / 1e6:.2f}M)")

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay, betas=(0.9, 0.95)
    )

    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    start_epoch = 0
    global_step = 0
    best_val_loss: float | None = None
    if args.resume:
        resume_path = Path(args.resume)
        if resume_path.exists():
            ckpt = load_checkpoint(resume_path, map_location=device)
            model.load_state_dict(ckpt["model_state"])
            if ckpt.get("optimizer_state"):
                optimizer.load_state_dict(ckpt["optimizer_state"])
            start_epoch = int(ckpt.get("epoch", 0))
            global_step = int(ckpt.get("step", 0))
            best_val_loss = ckpt.get("best_val_loss")
            print(f"Resumed from {resume_path} at epoch {start_epoch}, step {global_step}")
        else:
            print(f"Resume checkpoint not found: {resume_path} (starting fresh)")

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
                if global_step % args.log_every == 0:
                    print(f"epoch {epoch} step {global_step} train_loss {loss_value:.4f}")
                if max_steps is not None and global_step >= max_steps:
                    stop = True
                    break

        val_loss = evaluate(model, val_loader, device)
        val_history.append({"step": global_step, "epoch": epoch, "loss": val_loss})
        print(f"[epoch {epoch}] val_loss {val_loss:.4f}")

        save_checkpoint(
            latest_path, model, optimizer=optimizer, step=global_step, epoch=epoch + 1,
            best_val_loss=best_val_loss,
            meta={"device": str(device), "param_count": param_count},
        )
        if val_loss == val_loss and (best_val_loss is None or val_loss < best_val_loss):  # not NaN
            best_val_loss = val_loss
            save_checkpoint(
                best_path, model, optimizer=optimizer, step=global_step, epoch=epoch + 1,
                best_val_loss=best_val_loss,
                meta={"device": str(device), "param_count": param_count},
            )
            print(f"  saved best checkpoint (val_loss {val_loss:.4f})")

        if stop:
            break

    elapsed = time.time() - start_time
    print(f"Training finished in {elapsed:.1f}s. Total optimizer steps: {global_step}")

    write_report(
        Path(args.report), config, param_count, len(train_ds), len(val_ds), device,
        history, val_history, best_val_loss, out_dir, global_step,
    )
    print(f"Wrote report to {args.report}")
    print(f"Checkpoints: {latest_path} | {best_path}")
    return 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--train", type=Path, default=DEFAULT_TRAIN)
    parser.add_argument("--val", type=Path, default=DEFAULT_VAL)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=0.1)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--resume", type=str, default="")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--max-steps", type=int, default=0)
    parser.add_argument("--log-every", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> int:
    return train(parse_args())


if __name__ == "__main__":
    raise SystemExit(main())

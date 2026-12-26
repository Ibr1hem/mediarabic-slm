"""Train the MediArabic v0 SentencePiece tokenizer."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import sentencepiece as spm
import yaml


if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG_PATH = REPO_ROOT / "models" / "tokenizer" / "tokenizer_config_v0.yaml"
DEFAULT_CORPUS_PATH = REPO_ROOT / "data" / "processed" / "tokenizer_corpus_v0.txt"
DEFAULT_MODEL_DIR = REPO_ROOT / "models" / "tokenizer"
DEFAULT_REPORT_PATH = REPO_ROOT / "data" / "reports" / "tokenizer_v0_training_report.md"


def load_config(config_path: Path) -> dict:
    return yaml.safe_load(config_path.read_text(encoding="utf-8"))


def special_tokens_from_config(config: dict) -> list[str]:
    tokens: list[str] = []
    for values in config.get("special_tokens", {}).values():
        tokens.extend(str(value) for value in values)
    meta_tokens = {"<UNK>", "<EOS>", "<PAD>"}
    return [token for token in dict.fromkeys(tokens) if token not in meta_tokens]


def train_tokenizer(
    config_path: Path = DEFAULT_CONFIG_PATH,
    corpus_path: Path = DEFAULT_CORPUS_PATH,
    model_dir: Path = DEFAULT_MODEL_DIR,
    report_path: Path = DEFAULT_REPORT_PATH,
    force: bool = False,
) -> tuple[Path, Path]:
    config = load_config(config_path)
    model_dir.mkdir(parents=True, exist_ok=True)
    model_prefix = str(model_dir / str(config["model_prefix"]))
    model_path = Path(f"{model_prefix}.model")
    vocab_path = Path(f"{model_prefix}.vocab")
    if (model_path.exists() or vocab_path.exists()) and not force:
        raise FileExistsError(f"Tokenizer already exists at {model_path}. Pass --force to overwrite.")
    if not corpus_path.exists():
        raise FileNotFoundError(f"Tokenizer corpus not found: {corpus_path}")

    model_type = "bpe" if str(config["tokenizer_type"]).endswith("bpe") else "unigram"
    spm.SentencePieceTrainer.Train(
        input=str(corpus_path),
        model_prefix=model_prefix,
        model_type=model_type,
        vocab_size=int(config["vocab_size"]),
        character_coverage=float(config["character_coverage"]),
        byte_fallback=bool(config["byte_fallback"]),
        input_sentence_size=int(config.get("input_sentence_size", 0)),
        shuffle_input_sentence=bool(config.get("shuffle_input_sentence", True)),
        user_defined_symbols=",".join(special_tokens_from_config(config)),
        unk_piece="<UNK>",
        eos_piece="<EOS>",
        pad_piece="<PAD>",
        bos_id=-1,
        eos_id=1,
        unk_id=0,
        pad_id=2,
        hard_vocab_limit=bool(config.get("hard_vocab_limit", False)),
        train_extremely_large_corpus=False,
    )
    write_report(model_path, vocab_path, report_path, config)
    return model_path, vocab_path


def write_report(model_path: Path, vocab_path: Path, report_path: Path, config: dict) -> None:
    processor = spm.SentencePieceProcessor()
    processor.Load(str(model_path))
    lines = [
        "# Tokenizer v0 Training Report",
        "",
        f"- Model path: `{model_path}`",
        f"- Vocab path: `{vocab_path}`",
        f"- Tokenizer type: {config['tokenizer_type']}",
        f"- Requested vocab size: {config['vocab_size']}",
        f"- Actual piece size: {processor.GetPieceSize()}",
        f"- Byte fallback: {config['byte_fallback']}",
        "",
        "## Special Token IDs",
        "",
        f"- <UNK>: {processor.unk_id()}",
        f"- <EOS>: {processor.eos_id()}",
        f"- <PAD>: {processor.pad_id()}",
    ]
    for token in special_tokens_from_config(config):
        lines.append(f"- {token}: {processor.PieceToId(token)}")
    lines.append("")
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--corpus", type=Path, default=DEFAULT_CORPUS_PATH)
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT_PATH)
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        model_path, vocab_path = train_tokenizer(args.config, args.corpus, args.model_dir, args.report, args.force)
    except FileExistsError as error:
        print(error)
        return 2
    print(f"Wrote tokenizer model to {model_path}")
    print(f"Wrote tokenizer vocab to {vocab_path}")
    print(f"Wrote report to {args.report}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


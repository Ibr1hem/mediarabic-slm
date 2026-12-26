"""Generate sample Arabic text from the tiny MediArabic model.

This ONLY checks that generation runs end to end. It makes NO claim of medical
correctness. The tiny pipeline-proof model is not a medical assistant.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

REPO_ROOT = Path(__file__).resolve().parents[1]
PACKAGES_DIR = REPO_ROOT / "packages"
if str(PACKAGES_DIR) not in sys.path:
    sys.path.insert(0, str(PACKAGES_DIR))

import torch  # noqa: E402

from mediarabic_core.model import generate  # noqa: E402
from mediarabic_core.model.checkpointing import model_from_checkpoint  # noqa: E402
from mediarabic_core.tokenizer import load_sentencepiece_tokenizer  # noqa: E402


DEFAULT_OUT_DIR = REPO_ROOT / "models" / "checkpoints" / "tiny_20m"
DEFAULT_REPORT = REPO_ROOT / "data" / "reports" / "tiny_20m_generation_report.md"
DEFAULT_PROMPTS = [
    "شنو تحليل hbac1؟",
    "شنو سي بي سي؟",
    "شنو الهيموكلوبين؟",
    "شكد جرعة المضاد؟",
    "عندي ألم صدر وضيق نفس",
]


ARABIC_RE = re.compile(r"[؀-ۿ]")


def analyze_result(result) -> dict:
    """Heuristic, honest quality flags for one generation (pipeline proof)."""

    text = result.generated_text
    tokens = result.generated_ids
    arabic_chars = len(ARABIC_RE.findall(text))

    # Consecutive identical tokens (e.g. "تقصد تقصد تقصد").
    max_run = 1
    run = 1
    for prev, cur in zip(tokens, tokens[1:]):
        run = run + 1 if cur == prev else 1
        max_run = max(max_run, run)

    # Any word repeated 3+ times in the decoded text.
    words = [w for w in re.split(r"\s+", text) if len(w) > 1]
    word_freq = {}
    for word in words:
        word_freq[word] = word_freq.get(word, 0) + 1
    max_word_freq = max(word_freq.values()) if word_freq else 0

    return {
        "empty": len(tokens) == 0,
        "arabic_present": arabic_chars > 0,
        "arabic_char_count": arabic_chars,
        "byte_fallback_fragments": "�" in text,
        "repetition": max_run >= 3 or max_word_freq >= 3,
    }


def resolve_checkpoint(out_dir: Path, explicit: str) -> Path:
    if explicit:
        return Path(explicit)
    best = out_dir / "best.pt"
    latest = out_dir / "latest.pt"
    if best.exists():
        return best
    return latest


def resolve_device(requested: str) -> torch.device:
    if requested and requested != "auto":
        return torch.device(requested)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=str, default="")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--prompt", action="append", default=None, help="Repeatable. Overrides defaults.")
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top-k", type=int, default=50)
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument("--repetition-penalty", type=float, default=1.1)
    parser.add_argument("--no-repeat-ngram-size", type=int, default=0)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--no-scaffold", action="store_true", help="Do not wrap prompt in <USER>/<ASSISTANT>.")
    args = parser.parse_args()

    device = resolve_device(args.device)
    checkpoint_path = resolve_checkpoint(args.out_dir, args.checkpoint)
    if not checkpoint_path.exists():
        print(f"No checkpoint found at {checkpoint_path}. Train the model first.")
        return 1

    model, checkpoint = model_from_checkpoint(checkpoint_path, map_location=device)
    tokenizer_path = Path(model.config.tokenizer_path)
    if not tokenizer_path.is_absolute():
        tokenizer_path = REPO_ROOT / tokenizer_path
    tokenizer = load_sentencepiece_tokenizer(tokenizer_path)

    prompts = args.prompt if args.prompt else DEFAULT_PROMPTS
    print(f"Checkpoint: {checkpoint_path} | device: {device}")

    results = []
    for prompt in prompts:
        result = generate(
            model, tokenizer, prompt,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_k=args.top_k,
            top_p=args.top_p,
            repetition_penalty=args.repetition_penalty,
            no_repeat_ngram_size=args.no_repeat_ngram_size,
            device=device,
            scaffold=not args.no_scaffold,
            seed=args.seed,
        )
        results.append(result)
        print(f"\n=== PROMPT: {prompt}")
        print(f"--- GENERATED: {result.generated_text!r}")

    write_report(args.report, checkpoint_path, checkpoint, args, results, device)
    print(f"\nWrote report to {args.report}")
    return 0


def write_report(report_path, checkpoint_path, checkpoint, args, results, device) -> None:
    report_path.parent.mkdir(parents=True, exist_ok=True)
    param_count = checkpoint.get("meta", {}).get("param_count")
    lines = [
        "# Tiny 20M Generation Report",
        "",
        "> WARNING: Pipeline proof only. This model is NOT a medical assistant and",
        "> its outputs are NOT medically correct. Do not use for diagnosis,",
        "> prescriptions, dosage, or emergency decisions.",
        "",
        f"- Checkpoint: `{checkpoint_path}`",
        f"- Device: {device}",
        f"- Trained optimizer steps: {checkpoint.get('step', 'n/a')}",
        f"- Best val loss at save: {checkpoint.get('best_val_loss', 'n/a')}",
        f"- Parameter count: {f'{param_count:,}' if param_count else 'n/a'}",
        f"- Sampling: temperature={args.temperature}, top_k={args.top_k}, top_p={args.top_p}, "
        f"repetition_penalty={args.repetition_penalty}, "
        f"no_repeat_ngram_size={args.no_repeat_ngram_size}, max_new_tokens={args.max_new_tokens}",
        "",
        "## Samples",
        "",
    ]
    analyses = [analyze_result(result) for result in results]
    for result, analysis in zip(results, analyses):
        flags = []
        if analysis["empty"]:
            flags.append("empty (immediate EOS)")
        if analysis["arabic_present"]:
            flags.append(f"Arabic present ({analysis['arabic_char_count']} chars)")
        if analysis["byte_fallback_fragments"]:
            flags.append("byte-fallback fragments")
        if analysis["repetition"]:
            flags.append("repetition")
        lines.extend(
            [
                f"### Prompt: `{result.prompt}`",
                "",
                f"- Generated: `{result.generated_text}`",
                f"- New tokens: {len(result.generated_ids)}",
                f"- Flags: {', '.join(flags) if flags else 'none'}",
                "",
            ]
        )

    any_arabic = any(a["arabic_present"] for a in analyses)
    lines.extend(
        [
            "## Quality Assessment",
            "",
            f"- Arabic text appears: {'yes' if any_arabic else 'no'} "
            f"({sum(a['arabic_present'] for a in analyses)}/{len(analyses)} prompts).",
            f"- Byte-fallback fragments observed: "
            f"{'yes' if any(a['byte_fallback_fragments'] for a in analyses) else 'no'}.",
            f"- Repetition observed: {'yes' if any(a['repetition'] for a in analyses) else 'no'}.",
            f"- Empty (immediate EOS) outputs: {sum(a['empty'] for a in analyses)}/{len(analyses)}.",
            "",
            "### Known limitations",
            "",
            "- This is a tiny pipeline-proof model trained on ~140 seed examples "
            "(typo-augmented), so it does NOT follow instructions reliably and its "
            "medical content is NOT trustworthy.",
            "- Expect hallucinated or meaningless content, weak instruction following, "
            "repetition, and byte-fallback fragments from the byte-level tokenizer.",
            "- Outputs must never be used for diagnosis, prescriptions, dosage, or "
            "emergency decisions.",
            "",
        ]
    )
    report_path.write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())

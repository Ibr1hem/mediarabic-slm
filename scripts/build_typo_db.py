"""Build generated medical typo pairs from source alias files."""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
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

from mediarabic_core.typos import generated_variants_for_term, load_alias_entries  # noqa: E402


DEFAULT_TYPO_DIR = REPO_ROOT / "data" / "typos"
DEFAULT_OUTPUT_PATH = DEFAULT_TYPO_DIR / "generated_typo_pairs.jsonl"
DEFAULT_REPORT_PATH = REPO_ROOT / "data" / "reports" / "typo_db_report.md"
REQUIRED_LABS = {
    "CBC",
    "HbA1c",
    "TSH",
    "T3",
    "T4",
    "Vitamin D",
    "CRP",
    "ESR",
    "ALT",
    "AST",
    "Creatinine",
    "Urea",
    "Hemoglobin",
    "WBC",
    "RBC",
    "Platelets",
    "Cholesterol",
    "Triglycerides",
    "Ferritin",
    "B12",
}


def build_typo_pairs(typo_dir: Path = DEFAULT_TYPO_DIR) -> list[dict[str, Any]]:
    entries = load_alias_entries(typo_dir)
    rows: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()
    for entry in entries:
        source_terms = [entry.canonical, *entry.aliases]
        variants: list[str] = []
        for source_term in source_terms:
            variants.extend(generated_variants_for_term(source_term))
        for variant in variants:
            clean = variant.strip()
            if not clean or clean == entry.canonical:
                continue
            key = (entry.canonical, clean)
            if key in seen:
                continue
            seen.add(key)
            rows.append(
                {
                    "canonical": entry.canonical,
                    "alias": clean,
                    "category": entry.category,
                    "english_name": entry.english_name,
                    "arabic_name": entry.arabic_name,
                    "risk_level": entry.risk_level,
                    "source": "generated_or_source_alias",
                }
            )
    rows.sort(key=lambda row: (row["category"], row["canonical"], row["alias"]))
    return rows


def write_jsonl(rows: list[dict[str, Any]], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False))
            handle.write("\n")


def write_report(rows: list[dict[str, Any]], report_path: Path, typo_dir: Path) -> None:
    report_path.parent.mkdir(parents=True, exist_ok=True)
    canonical_terms = {row["canonical"] for row in rows}
    categories = Counter(row["category"] for row in rows)
    aliases_by_canonical: dict[str, list[str]] = {}
    for row in rows:
        aliases_by_canonical.setdefault(row["canonical"], []).append(row["alias"])
    labs_present = {
        entry.canonical
        for entry in load_alias_entries(typo_dir)
        if entry.category == "lab_test"
    }
    lines = [
        "# Typo DB Report",
        "",
        f"- Total canonical terms: {len(canonical_terms)}",
        f"- Total aliases/generated variants: {len(rows)}",
        f"- Total generated typo pairs: {len(rows)}",
        "",
        "## Counts by Category",
        "",
    ]
    lines.extend(f"- {category}: {count}" for category, count in sorted(categories.items()))
    lines.extend(["", "## Required Lab Coverage", ""])
    for lab in sorted(REQUIRED_LABS):
        mark = "yes" if lab in labs_present else "no"
        lines.append(f"- {lab}: {mark}")
    lines.extend(["", "## Example Variants", ""])
    for canonical in sorted(list(aliases_by_canonical))[:20]:
        sample = ", ".join(aliases_by_canonical[canonical][:8])
        lines.append(f"- {canonical}: {sample}")
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def build_typo_db(
    typo_dir: Path = DEFAULT_TYPO_DIR,
    output_path: Path = DEFAULT_OUTPUT_PATH,
    report_path: Path = DEFAULT_REPORT_PATH,
) -> list[dict[str, Any]]:
    rows = build_typo_pairs(typo_dir)
    write_jsonl(rows, output_path)
    write_report(rows, report_path, typo_dir)
    return rows


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--typo-dir", type=Path, default=DEFAULT_TYPO_DIR)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PATH)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT_PATH)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    rows = build_typo_db(args.typo_dir, args.output, args.report)
    print(f"Wrote {len(rows)} generated typo pairs to {args.output}")
    print(f"Wrote report to {args.report}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


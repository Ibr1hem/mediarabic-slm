"""Turn the project's own medical notes into a small training set.

This lets you run the whole from-scratch pipeline (tokenizer, model, generation)
without downloading anything. It is far too small to produce a useful model.
"""

from __future__ import annotations

import json
import random
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
NOTES_DIR = REPO_ROOT / "data" / "rag"
OUTPUT_DIR = REPO_ROOT / "data" / "processed"

# collection -> (question template, intent, risk level)
TEMPLATES = {
    "medical_terms": ("ما معنى {title}؟", "EXPLAIN_TERM", "low"),
    "abbreviations": ("ما معنى اختصار {title}؟", "EXPLAIN_TERM", "low"),
    "lab_tests": ("ما هو تحليل {title}؟", "EXPLAIN_LAB", "low"),
    "doctor_instructions": ("اشرح لي التعليمات: {title}", "SIMPLIFY_INSTRUCTION", "low"),
    "specialties": ("أي اختصاص يناسب: {title}؟", "CLASSIFY_SPECIALTY", "low"),
    "red_flags": ("عندي {title}، ماذا أفعل؟", "RED_FLAG_CHECK", "high"),
    "safe_health_education": ("أعطني معلومة عن {title}", "GENERAL_HEALTH_EDUCATION", "low"),
}


def build_rows() -> list[dict[str, str]]:
    rows = []
    for collection, (question, intent, risk) in TEMPLATES.items():
        for line in (NOTES_DIR / f"{collection}.jsonl").read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            note = json.loads(line)
            rows.append(
                {
                    "input": question.format(title=note["title"]),
                    "output": note["text"],
                    "intent": intent,
                    "risk_level": risk,
                    "style": "simple_arabic",
                }
            )
    return rows


def write_jsonl(path: Path, rows: list[dict[str, str]]) -> None:
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")


def main() -> None:
    rows = build_rows()
    random.Random(42).shuffle(rows)
    held_out = max(1, len(rows) // 10)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    write_jsonl(OUTPUT_DIR / "sample_val.jsonl", rows[:held_out])
    write_jsonl(OUTPUT_DIR / "sample_train.jsonl", rows[held_out:])
    (OUTPUT_DIR / "sample_corpus.txt").write_text(
        "\n".join(f"{row['input']}\n{row['output']}" for row in rows) + "\n", encoding="utf-8"
    )
    print(f"Wrote {len(rows) - held_out} training and {held_out} validation examples to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()

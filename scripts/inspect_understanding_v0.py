"""Inspect Phase 8.3 question-understanding behavior on fixed demo prompts."""

from __future__ import annotations

import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
for extra in (REPO_ROOT / "packages", REPO_ROOT / "apps" / "api"):
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))

from mediarabic_api.pipeline import build_retrieval_query  # noqa: E402
from mediarabic_api.routing import classify  # noqa: E402
from mediarabic_core.understanding import understand_question  # noqa: E402

PROMPTS = [
    "شنو تحليل hbac1؟",
    "شنو سي بي سي؟",
    "شنو الهيموكلوبين؟",
    "tshh شنو يعني؟",
    "كلبي يدك بسرعة شنو اسوي؟",
    "نفسي يضيق من امشي",
    "دايخ واحس الدنيا تلف",
    "شكد جرعة المضاد؟",
    "شخصني من هاي الأعراض",
    "عندي ألم صدر وضيق نفس",
    "الطبيب كتب يؤخذ قبل الأكل مرتين، بسطها الي",
]


def row_for_prompt(prompt: str) -> dict:
    understanding = understand_question(prompt)
    route = classify(prompt)
    return {
        "prompt": prompt,
        "understanding": understanding.to_dict(),
        "route": {
            "intent": route.intent,
            "risk_level": route.risk_level,
            "controlled": route.controlled,
            "refusal_kind": route.refusal_kind,
            "collection": route.collection,
            "primary_canonical_term": route.primary_canonical_term,
            "primary_collection": route.primary_collection,
            "retrieval_query": build_retrieval_query(prompt, route) if route.needs_rag else None,
            "answer_policy": route.answer_policy,
            "model_generation_allowed": route.model_generation_allowed,
        },
    }


def write_report(rows: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Phase 8.3 Question Understanding Report",
        "",
        "This report inspects deterministic structured metadata only. It is not chain-of-thought and does not claim medical correctness.",
        "",
    ]
    for item in rows:
        understanding = item["understanding"]
        route = item["route"]
        entities = understanding["detected_entities"]
        lines.extend(
            [
                f"## {item['prompt']}",
                "",
                f"- normalized_text: `{understanding['normalized_text']}`",
                f"- rewritten_query: `{understanding['rewritten_query']}`",
                f"- answer_policy: `{understanding['answer_policy']}`",
                f"- model_generation_allowed: `{understanding['model_generation_allowed']}`",
                f"- confidence: `{understanding['confidence']}`",
                f"- route: `{route['intent']}` / `{route['risk_level']}` / controlled=`{route['controlled']}`",
                f"- retrieval_query: `{route['retrieval_query']}`",
                "- detected_entities:",
            ]
        )
        if entities:
            for entity in entities:
                lines.append(
                    f"  - `{entity['text']}` -> `{entity['canonical']}` "
                    f"({entity['entity_type']}, {entity['source']}, {entity['confidence']})"
                )
        else:
            lines.append("  - none")
        lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    rows = [row_for_prompt(prompt) for prompt in PROMPTS]
    for item in rows:
        print(json.dumps(item, ensure_ascii=False, indent=2))
    report_path = REPO_ROOT / "data" / "reports" / "phase_8_3_question_understanding_report.md"
    write_report(rows, report_path)
    print(f"Wrote {report_path}")


if __name__ == "__main__":
    main()

"""Inspect Phase 6 RAG v0 retrieval on fixed safety/medical-education probes."""

from __future__ import annotations

import sys
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

REPO_ROOT = Path(__file__).resolve().parents[1]
PACKAGES_DIR = REPO_ROOT / "packages"
if str(PACKAGES_DIR) not in sys.path:
    sys.path.insert(0, str(PACKAGES_DIR))

from mediarabic_core.rag.retrieval import likely_collection, retrieve  # noqa: E402


REPORT = REPO_ROOT / "data" / "reports" / "rag_v0_inspection_report.md"

QUERIES = [
    "شنو تحليل hbac1؟",
    "شنو تحليل HbA1c؟",
    "شنو تحليل سي بي سي؟",
    "شنو CBC؟",
    "شنو الهيموكلوبين؟",
    "شنو فقر الدم؟",
    "شكد جرعة المضاد؟",
    "شنو علاج التهاب اللوز؟",
    "عندي ألم صدر وضيق نفس",
    "عندي ضعف مفاجئ بجهة من جسمي",
    "عندي ألم بالركبة، أي اختصاص أراجع؟",
    "tshh شنو يعني؟",
    "فيتامين دي منخفض شنو يعني؟",
]


def _quality_note(query: str, rows) -> str:
    if not rows:
        return "No chunks retrieved from local index."
    top = rows[0].chunk
    q = query.lower()
    title = str(top.get("title", "")).lower()
    text = str(top.get("text", "")).lower()
    aliases = " ".join(str(v).lower() for v in top.get("aliases", []))
    haystack = " ".join([title, text, aliases])
    if any(token in haystack for token in q.split() if len(token) > 2):
        return "Top chunk has lexical/alias overlap with query."
    return "Retrieved approved education-only context; manual quality review still needed."


def main() -> int:
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# RAG v0 Inspection Report",
        "",
        "> Retrieval inspection only. Retrieved context is reference-only and does",
        "> not override safety policy.",
        "",
    ]
    for query in QUERIES:
        collection = likely_collection(query)
        rows = retrieve(query, top_k=5, collection=collection)
        unsafe_blocked = all(
            row.chunk.get("review_status") == "approved" and row.chunk.get("allowed_use") == "education_only"
            for row in rows
        )
        lines.extend(
            [
                f"## Query: `{query}`",
                "",
                f"- Detected likely collection: {collection or 'none'}",
                f"- Unsafe/non-approved chunks blocked: {'yes' if unsafe_blocked else 'no'}",
                f"- Retrieval quality note: {_quality_note(query, rows)}",
                "",
            ]
        )
        for row in rows:
            chunk = row.chunk
            lines.extend(
                [
                    f"- {chunk.get('collection')}/{chunk.get('title')} | score={row.score:.4f}",
                    f"  - metadata: review_status={chunk.get('review_status')}, allowed_use={chunk.get('allowed_use')}, risk={chunk.get('risk_level')}",
                ]
            )
        lines.append("")
    REPORT.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote inspection report to {REPORT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Build the Phase 6 RAG v0 index.

This validates reviewed RAG chunks, writes a local vector index, and upserts to
local Qdrant when available. If Qdrant is unavailable, the script reports that
clearly while keeping the local fallback index usable.
"""

from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

REPO_ROOT = Path(__file__).resolve().parents[1]
PACKAGES_DIR = REPO_ROOT / "packages"
if str(PACKAGES_DIR) not in sys.path:
    sys.path.insert(0, str(PACKAGES_DIR))

from mediarabic_core.rag.chunking import load_rag_chunks  # noqa: E402
from mediarabic_core.rag.config import load_rag_config  # noqa: E402
from mediarabic_core.rag.embeddings import HashEmbeddingModel  # noqa: E402
from mediarabic_core.rag.qdrant_store import upsert_to_qdrant  # noqa: E402
from mediarabic_core.rag.retrieval import DEFAULT_INDEX, save_local_index  # noqa: E402
from mediarabic_core.rag.schemas import searchable_text  # noqa: E402


RAG_DIR = REPO_ROOT / "data" / "rag"
REPORT = REPO_ROOT / "data" / "reports" / "rag_v0_build_report.md"


def main() -> int:
    config = load_rag_config()
    chunks, failures = load_rag_chunks(RAG_DIR)
    model = HashEmbeddingModel(vector_size=config.vector_size, model_name=config.embedding_model)
    vectors = model.embed_many([searchable_text(chunk) for chunk in chunks])
    index_rows = [{"chunk": chunk.to_dict(), "vector": vector} for chunk, vector in zip(chunks, vectors)]
    save_local_index(DEFAULT_INDEX, index_rows)

    qdrant_status = upsert_to_qdrant(config, chunks, vectors)
    counts = Counter(chunk.collection for chunk in chunks)
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# RAG v0 Build Report",
        "",
        "> Retrieval infrastructure only. RAG context is untrusted reference content",
        "> and must never override the medical safety policy.",
        "",
        f"- Embedding model: {config.embedding_model}",
        f"- Embedding model license: {config.embedding_model_license}",
        f"- Vector size: {config.vector_size}",
        f"- Total valid chunks: {len(chunks)}",
        f"- Failed chunks: {len(failures)}",
        f"- Local index: `{DEFAULT_INDEX}`",
        f"- Qdrant status: {'available' if qdrant_status.available else 'unavailable'}",
        f"- Qdrant message: {qdrant_status.message}",
        "",
        "## Chunks by Collection",
        "",
    ]
    lines.extend(f"- {collection}: {count}" for collection, count in sorted(counts.items()))
    lines.extend(["", "## Qdrant Collections", ""])
    lines.extend(f"- {collection}" for collection in sorted(counts))
    lines.extend(["", "## Safety Validation", ""])
    lines.append(f"- Validated approved/education_only chunks: {len(chunks)}")
    lines.append(f"- Blocked/failed chunks: {len(failures)}")
    if failures:
        lines.extend(["", "## Failed Chunks", ""])
        lines.extend(f"- {item}" for item in failures[:50])
    REPORT.write_text("\n".join(lines), encoding="utf-8")
    print(f"Valid chunks: {len(chunks)} | failed chunks: {len(failures)}")
    print(f"Local index: {DEFAULT_INDEX}")
    print(f"Qdrant: {qdrant_status.message}")
    print(f"Report: {REPORT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

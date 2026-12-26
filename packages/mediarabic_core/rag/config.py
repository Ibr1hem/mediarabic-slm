from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CONFIG = REPO_ROOT / "data" / "rag" / "rag_config_v0.yaml"


@dataclass(frozen=True)
class RagConfig:
    qdrant_url: str
    embedding_model: str
    embedding_model_license: str
    vector_size: int
    top_k: int
    max_context_chars: int
    collections: tuple[str, ...]
    review_status: str
    allowed_use: str
    index_schema_version: str = "v0"
    embedding_backend: str = "hash"
    embedding_model_revision: str = ""


def load_rag_config(path: str | Path = DEFAULT_CONFIG) -> RagConfig:
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    filters: dict[str, Any] = data.get("metadata_filters", {}) or {}
    return RagConfig(
        qdrant_url=str(data.get("qdrant_url", "http://localhost:6333")),
        embedding_model=str(data.get("embedding_model", "local-hash-arabic-medical-v0")),
        embedding_model_license=str(data.get("embedding_model_license", "internal")),
        vector_size=int(data.get("vector_size", 384)),
        top_k=int(data.get("top_k", 5)),
        max_context_chars=int(data.get("max_context_chars", 1800)),
        collections=tuple(str(c) for c in data.get("collections", [])),
        review_status=str(filters.get("review_status", "approved")),
        allowed_use=str(filters.get("allowed_use", "education_only")),
        index_schema_version=str(data.get("index_schema_version", "v0")),
        embedding_backend=str(data.get("embedding_backend", "hash")),
        embedding_model_revision=str(data.get("embedding_model_revision", "")),
    )

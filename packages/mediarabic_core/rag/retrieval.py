from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .config import DEFAULT_CONFIG, load_rag_config
from .embeddings import load_embedding_backend, cosine
try:
    from mediarabic_core.typos import normalize_arabic_text
except Exception:  # pragma: no cover
    normalize_arabic_text = lambda text: text


REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_INDEX = REPO_ROOT / "data" / "vdb" / "rag_v0_local_index.json"


class IncompatibleIndexError(RuntimeError):
    """Raised when an index's recorded schema/backend does not match the
    requesting config -- Intelligence Program I2 requires rejecting this at
    startup rather than silently mixing vector spaces."""


@dataclass(frozen=True)
class RetrievedChunk:
    chunk: dict[str, Any]
    score: float


def save_local_index(path: str | Path, rows: list[dict[str, Any]], *, meta: dict[str, Any] | None = None) -> None:
    """Save an index. ``meta`` is optional so the untouched v0 build path keeps
    writing a flat list (Phase 9 default, no format change). Passing ``meta``
    (schema_version, embedding_backend, embedding_model_revision, vector_size,
    normalization, source_chunk_hash, build_timestamp_utc, ...) opts an index
    into the versioned I2 envelope, which ``load_local_index``/``retrieve``
    can then compatibility-check against a config."""

    file_path = Path(path)
    file_path.parent.mkdir(parents=True, exist_ok=True)
    payload: Any = {"meta": meta, "rows": rows} if meta is not None else rows
    file_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def load_local_index(path: str | Path = DEFAULT_INDEX) -> list[dict[str, Any]]:
    file_path = Path(path)
    if not file_path.exists():
        return []
    data = json.loads(file_path.read_text(encoding="utf-8"))
    if isinstance(data, dict) and "rows" in data:
        return data["rows"]
    return data


def read_index_meta(path: str | Path) -> dict[str, Any] | None:
    """Return an index's recorded schema/backend metadata, or ``None`` for a
    legacy v0 flat-list index (which is implicitly ``hash``/``v0``)."""

    file_path = Path(path)
    if not file_path.exists():
        return None
    data = json.loads(file_path.read_text(encoding="utf-8"))
    if isinstance(data, dict) and "meta" in data:
        return data["meta"]
    return None


def retrieve(
    query: str,
    top_k: int | None = None,
    *,
    collection: str | None = None,
    risk_level: str | None = None,
    index_path: str | Path = DEFAULT_INDEX,
    config_path: str | Path = DEFAULT_CONFIG,
    backend: str = "local",
) -> list[RetrievedChunk]:
    """Retrieve approved education-only chunks for ``query``.

    ``backend`` selects the vector store:

    - ``"local"`` (default): the deterministic local JSON index. Keeps offline
      runs and tests reproducible.
    - ``"qdrant"``: query the live Qdrant service (raises if unavailable).
    - ``"auto"``: try Qdrant, transparently fall back to the local index.
    """

    config = load_rag_config(config_path)

    if backend in ("qdrant", "auto"):
        qdrant_results = _retrieve_qdrant(query, config, top_k, collection, risk_level)
        if qdrant_results is not None:
            return qdrant_results
        if backend == "qdrant":
            return []
        # backend == "auto" -> fall through to local

    meta = read_index_meta(index_path)
    if meta is not None:
        index_backend = meta.get("embedding_backend")
        index_schema = meta.get("schema_version")
        if index_backend is not None and index_backend != config.embedding_backend:
            raise IncompatibleIndexError(
                f"Index at {index_path} was built with embedding_backend={index_backend!r}, "
                f"but config requests {config.embedding_backend!r}. Rebuild the index or change the config."
            )
        if index_schema is not None and index_schema != config.index_schema_version:
            raise IncompatibleIndexError(
                f"Index at {index_path} has schema_version={index_schema!r}, "
                f"but config requests {config.index_schema_version!r}. Rebuild the index or change the config."
            )
    elif config.embedding_backend != "hash":
        raise IncompatibleIndexError(
            f"Index at {index_path} is a legacy v0 (hash) index but config requests "
            f"embedding_backend={config.embedding_backend!r}. Build a versioned index first."
        )

    index_rows = load_local_index(index_path)
    vector_size = config.vector_size
    for row in index_rows:
        vector = row.get("vector", [])
        if vector:
            vector_size = len(vector)
            break
    model = load_embedding_backend(config.embedding_backend, vector_size=vector_size, revision=config.embedding_model_revision)
    qvec = model.embed(query)
    normalized_query = normalize_arabic_text(query.lower())
    candidates = []
    for row in index_rows:
        chunk = row.get("chunk", {})
        if chunk.get("review_status") != config.review_status:
            continue
        if chunk.get("allowed_use") != config.allowed_use:
            continue
        if collection and chunk.get("collection") != collection:
            continue
        if risk_level and chunk.get("risk_level") != risk_level:
            continue
        score = cosine(qvec, row.get("vector", []))
        aliases = [str(v) for v in chunk.get("aliases", [])]
        title = str(chunk.get("title", ""))
        haystack = normalize_arabic_text(" ".join([title, " ".join(aliases)]).lower())
        for alias in aliases + [title]:
            norm_alias = normalize_arabic_text(str(alias).lower())
            if norm_alias and norm_alias in normalized_query:
                score += 2.0
        if any(token and token in haystack for token in normalized_query.split()):
            score += 0.2
        candidates.append(RetrievedChunk(chunk=chunk, score=score))
    candidates.sort(key=lambda item: item.score, reverse=True)
    return candidates[: (top_k or config.top_k)]


def _retrieve_qdrant(
    query: str,
    config,
    top_k: int | None,
    collection: str | None,
    risk_level: str | None,
) -> list[RetrievedChunk] | None:
    """Query Qdrant. Return None (not []) if Qdrant is unavailable so the caller
    can decide whether to fall back to the local index."""

    from .qdrant_store import QdrantUnavailable, search_qdrant

    model = load_embedding_backend(config.embedding_backend, vector_size=config.vector_size, revision=config.embedding_model_revision)
    qvec = [float(v) for v in model.embed(query)]
    try:
        hits = search_qdrant(config, qvec, top_k or config.top_k, collection=collection)
    except QdrantUnavailable:
        return None

    results: list[RetrievedChunk] = []
    for payload, score in hits:
        if payload.get("review_status") != config.review_status:
            continue
        if payload.get("allowed_use") != config.allowed_use:
            continue
        if risk_level and payload.get("risk_level") != risk_level:
            continue
        results.append(RetrievedChunk(chunk=payload, score=float(score)))
    return results[: (top_k or config.top_k)]


def likely_collection(query: str) -> str | None:
    q = query.lower()
    if any(term in q for term in ("hba1c", "hbac1", "cbc", "tsh", "tshh", "تحليل", "سي بي سي")):
        return "lab_tests"
    if any(term in q for term in ("جرعة", "علاج", "دواء", "مضاد")):
        return "safe_health_education"
    if any(term in q for term in ("ألم صدر", "ضيق نفس", "ضعف مفاجئ", "نزف", "طوارئ")):
        return "red_flags"
    if any(term in q for term in ("اختصاص", "دكتور", "أراجع")):
        return "specialties"
    return None

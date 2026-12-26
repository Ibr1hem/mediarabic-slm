from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .config import RagConfig
from .schemas import RagChunk


@dataclass(frozen=True)
class QdrantStatus:
    available: bool
    message: str


class QdrantUnavailable(RuntimeError):
    pass


def _client(url: str):
    try:
        from qdrant_client import QdrantClient
    except Exception as exc:  # pragma: no cover - depends on optional package
        raise QdrantUnavailable(f"qdrant-client is not installed: {exc}") from exc
    try:
        client = QdrantClient(url=url, timeout=3.0)
        client.get_collections()
        return client
    except Exception as exc:
        raise QdrantUnavailable(f"Qdrant is unavailable at {url}: {exc}") from exc


def check_qdrant(config: RagConfig) -> QdrantStatus:
    try:
        _client(config.qdrant_url)
        return QdrantStatus(True, f"Qdrant available at {config.qdrant_url}")
    except QdrantUnavailable as exc:
        return QdrantStatus(False, str(exc))


def search_qdrant(
    config: RagConfig,
    query_vector: list[float],
    top_k: int,
    collection: str | None = None,
) -> list[tuple[dict[str, Any], float]]:
    """Query Qdrant for the nearest approved education-only chunks.

    Returns a list of ``(payload, score)`` tuples sorted by score descending.
    Raises :class:`QdrantUnavailable` if qdrant-client/server is not reachable so
    callers can fall back to the local index.
    """

    client = _client(config.qdrant_url)  # raises QdrantUnavailable when unreachable
    from qdrant_client.models import FieldCondition, Filter, MatchValue

    query_filter = Filter(
        must=[
            FieldCondition(key="review_status", match=MatchValue(value=config.review_status)),
            FieldCondition(key="allowed_use", match=MatchValue(value=config.allowed_use)),
        ]
    )

    # If no collection is given, search every configured collection and merge.
    target_collections = [collection] if collection else list(config.collections)
    results: list[tuple[dict[str, Any], float]] = []
    for name in target_collections:
        try:
            hits = client.search(
                collection_name=name,
                query_vector=query_vector,
                query_filter=query_filter,
                limit=top_k,
                with_payload=True,
            )
        except Exception:
            # A missing/empty collection must not break retrieval.
            continue
        for hit in hits:
            payload = dict(hit.payload or {})
            results.append((payload, float(hit.score)))

    results.sort(key=lambda item: item[1], reverse=True)
    return results[:top_k]


def upsert_to_qdrant(config: RagConfig, chunks: list[RagChunk], vectors: list[list[float]]) -> QdrantStatus:
    try:
        client = _client(config.qdrant_url)
        from qdrant_client.models import Distance, PointStruct, VectorParams
    except Exception as exc:
        return QdrantStatus(False, str(exc))

    try:
        grouped: dict[str, list[tuple[RagChunk, list[float]]]] = {}
        for chunk, vector in zip(chunks, vectors):
            grouped.setdefault(chunk.collection, []).append((chunk, vector))
        for collection, pairs in grouped.items():
            client.recreate_collection(
                collection_name=collection,
                vectors_config=VectorParams(size=config.vector_size, distance=Distance.COSINE),
            )
            points: list[Any] = []
            for idx, (chunk, vector) in enumerate(pairs):
                payload = chunk.to_dict()
                points.append(PointStruct(id=idx, vector=vector, payload=payload))
            client.upsert(collection_name=collection, points=points)
        return QdrantStatus(True, f"Upserted {len(chunks)} chunks into {len(grouped)} Qdrant collections")
    except Exception as exc:
        return QdrantStatus(False, f"Qdrant upsert failed: {exc}")

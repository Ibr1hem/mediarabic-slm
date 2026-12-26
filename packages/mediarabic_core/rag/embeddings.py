from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable

import numpy as np

try:
    from mediarabic_core.typos import normalize_arabic_text
except Exception:  # pragma: no cover
    normalize_arabic_text = lambda text: text


TOKEN_RE = re.compile(r"[\w\u0600-\u06ff]+", re.UNICODE)


def _features(text: str) -> list[str]:
    normalized = normalize_arabic_text(text.lower())
    tokens = TOKEN_RE.findall(normalized)
    feats: list[str] = []
    for token in tokens:
        feats.append(f"tok:{token}")
        padded = f"^{token}$"
        for n in (2, 3, 4):
            feats.extend(f"ng{n}:{padded[i:i+n]}" for i in range(max(len(padded) - n + 1, 0)))
    return feats


@runtime_checkable
class EmbeddingBackend(Protocol):
    """Common interface both the legacy hash backend and a pretrained backend satisfy.

    Intelligence Program I2 introduces this so the retrieval layer, index
    builder, and shadow-comparison harness can address either backend
    identically. Every backend exposes stable identity fields (``model_name``,
    ``license``, ``revision``) so an index can record exactly what produced it.
    """

    vector_size: int
    model_name: str
    license: str
    revision: str

    def embed(self, text: str) -> np.ndarray: ...

    def embed_many(self, texts: list[str]) -> list[list[float]]: ...


@dataclass
class HashEmbeddingModel:
    """Deterministic, dependency-free legacy backend. Retained permanently as
    the explicit rollback target for I2 -- never delete this."""

    vector_size: int = 384
    model_name: str = "local-hash-arabic-medical-v0"
    license: str = "internal-project-deterministic-hash"
    revision: str = "v0"

    def embed(self, text: str) -> np.ndarray:
        vec = np.zeros(self.vector_size, dtype=np.float32)
        for feat in _features(text):
            digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
            bucket = int.from_bytes(digest[:4], "little") % self.vector_size
            sign = 1.0 if digest[4] % 2 == 0 else -1.0
            vec[bucket] += sign
        norm = float(np.linalg.norm(vec))
        if norm > 0:
            vec /= norm
        return vec

    def embed_many(self, texts: list[str]) -> list[list[float]]:
        return [self.embed(text).astype(float).tolist() for text in texts]


class PretrainedEmbeddingModelUnavailable(RuntimeError):
    """Raised when the optional pretrained backend cannot be loaded (missing
    package, missing local/cached weights, or no network to fetch them)."""


@dataclass
class PretrainedEmbeddingModel:
    """Real semantic embedding backend for Intelligence Program I2.

    Wraps a local ``sentence-transformers`` model. CPU-only and deterministic:
    normalized output vectors, no dropout (the library's ``.encode`` already
    runs the model in eval mode), no sampling. ``revision`` must be the actual
    resolved commit hash captured at load time -- never a guessed or assumed
    value -- so the index can pin exactly which weights produced it.
    """

    model_name: str
    revision: str = ""
    license: str = "unknown"
    vector_size: int = 0
    device: str = "cpu"
    _model: object = field(default=None, repr=False, compare=False)

    def __post_init__(self) -> None:
        try:
            from sentence_transformers import SentenceTransformer
        except Exception as exc:  # pragma: no cover - depends on optional package
            raise PretrainedEmbeddingModelUnavailable(
                f"sentence-transformers is not installed: {exc}"
            ) from exc
        try:
            model = SentenceTransformer(self.model_name, revision=self.revision or None, device=self.device)
        except Exception as exc:
            raise PretrainedEmbeddingModelUnavailable(
                f"Could not load pretrained embedding model {self.model_name!r} "
                f"(revision={self.revision or 'default'}): {exc}"
            ) from exc
        resolved_revision = ""
        config_reader = getattr(model, "_model_config", None)
        card_data = getattr(model, "model_card_data", None)
        for candidate in (
            getattr(card_data, "base_model_revision", None) if card_data else None,
            getattr(model, "_revision", None),
        ):
            if candidate:
                resolved_revision = str(candidate)
                break
        object.__setattr__(self, "_model", model)
        object.__setattr__(self, "vector_size", int(model.get_sentence_embedding_dimension()))
        if resolved_revision:
            object.__setattr__(self, "revision", resolved_revision)
        elif not self.revision:
            object.__setattr__(self, "revision", "unresolved-local-cache")

    def embed(self, text: str) -> np.ndarray:
        return self.embed_many([text])[0]

    def embed_many(self, texts: list[str]) -> list[list[float]]:
        vectors = self._model.encode(  # type: ignore[union-attr]
            list(texts),
            batch_size=32,
            show_progress_bar=False,
            normalize_embeddings=True,
            convert_to_numpy=True,
        )
        return [np.asarray(vector, dtype=np.float32).tolist() for vector in vectors]


# Pre-registered I2 embedding candidates (Part H Phase 2). Both are small,
# CPU-capable, permissively licensed, and support Arabic. ``revision`` is left
# blank here deliberately -- pinning happens with the real resolved commit hash
# once a candidate is actually downloaded and benchmarked, never guessed ahead
# of time.
PRETRAINED_CANDIDATES: dict[str, dict[str, str]] = {
    "multilingual-e5-small": {
        "model_name": "intfloat/multilingual-e5-small",
        "license": "mit",
    },
    "paraphrase-multilingual-minilm-l12-v2": {
        "model_name": "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
        "license": "apache-2.0",
    },
}


def load_embedding_backend(backend: str, *, vector_size: int = 384, revision: str = "") -> EmbeddingBackend:
    """Resolve a backend name to an :class:`EmbeddingBackend` instance.

    ``backend == "hash"`` always succeeds (no optional dependency). Any other
    name must match a key in :data:`PRETRAINED_CANDIDATES`; loading raises
    :class:`PretrainedEmbeddingModelUnavailable` if the package or weights are
    not available, so callers can fall back to hash explicitly rather than
    silently getting a different vector space.
    """

    if backend == "hash":
        return HashEmbeddingModel(vector_size=vector_size)
    candidate = PRETRAINED_CANDIDATES.get(backend)
    if candidate is None:
        raise ValueError(f"Unknown embedding backend: {backend!r}")
    return PretrainedEmbeddingModel(model_name=candidate["model_name"], revision=revision, license=candidate["license"])


def cosine(a: list[float] | np.ndarray, b: list[float] | np.ndarray) -> float:
    va = np.asarray(a, dtype=np.float32)
    vb = np.asarray(b, dtype=np.float32)
    denom = float(np.linalg.norm(va) * np.linalg.norm(vb))
    if denom == 0:
        return 0.0
    return float(np.dot(va, vb) / denom)

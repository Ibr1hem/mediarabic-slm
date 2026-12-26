"""Local-first RAG helpers for MediArabic SLM."""

from .config import RagConfig, load_rag_config
from .context_builder import build_context_block
from .embeddings import HashEmbeddingModel
from .retrieval import RetrievedChunk, retrieve
from .schemas import RagChunk, validate_chunk

__all__ = [
    "RagConfig",
    "load_rag_config",
    "build_context_block",
    "HashEmbeddingModel",
    "RetrievedChunk",
    "retrieve",
    "RagChunk",
    "validate_chunk",
]

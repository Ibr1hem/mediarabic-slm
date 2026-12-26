"""MediArabic SLM backend API.

A thin FastAPI service over the ``mediarabic_core`` library: heuristic intent/risk
routing, RAG context, a training-aligned prompt builder, risk-based SSE streaming,
and a runtime safety verifier. It is health-education only and must never diagnose,
prescribe, choose dosage, or make emergency decisions.
"""

from .settings import Settings, default_settings

__all__ = ["Settings", "default_settings"]

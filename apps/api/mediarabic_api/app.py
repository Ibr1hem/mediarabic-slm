"""FastAPI application factory for MediArabic SLM."""

from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from .settings import Settings, default_settings
from .state import AppState, load_app_state


def create_app(settings: Settings | None = None, state: AppState | None = None) -> FastAPI:
    """Build the app.

    ``state`` may be injected (tests). Otherwise it is loaded on startup via the
    lifespan hook so the (large) model load does not block import.
    """

    settings = settings or default_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.app_state = state or load_app_state(settings)
        yield

    app = FastAPI(
        title="MediArabic SLM API",
        version="0.7.0",
        description="Arabic medical-education assistant. Education only — no diagnosis, "
        "prescription, dosage, or emergency decisions.",
        lifespan=lifespan,
    )

    # If state is injected, make it available immediately (tests may not trigger lifespan).
    if state is not None:
        app.state.app_state = state

    # the Next.js web demo runs on a different local port, so the
    # browser needs CORS allowed for GET meta endpoints and POST /chat/stream.
    app.add_middleware(
        CORSMiddleware,
        allow_origins=list(settings.cors_origins),
        allow_methods=["GET", "POST"],
        allow_headers=["Content-Type"],
    )

    from .routes import chat, feedback, meta

    app.include_router(meta.router)
    app.include_router(chat.router)
    app.include_router(feedback.router)
    return app

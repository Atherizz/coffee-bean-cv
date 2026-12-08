"""FastAPI application factory.

Deviates from the reference layout in two ways: the prefix is `/api` because the
Svelte client already calls that surface, and endpoints are sync `def` because
inference is CPU-bound OpenCV work that FastAPI runs on a threadpool anyway.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from .api.exception_handlers import register_handlers
from .api.router import api_router
from .core.config import get_settings
from .core.database import init_db
from .core.logging import configure_logging

API_PREFIX = "/api"


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    init_db()
    yield


def create_app() -> FastAPI:
    settings = get_settings()
    configure_logging()

    # Static mounts require their directories to exist before the app is built.
    Path(settings.storage_dir).mkdir(parents=True, exist_ok=True)
    Path(settings.samples_dir).mkdir(parents=True, exist_ok=True)

    app = FastAPI(
        title=settings.app_name,
        version="0.1.0",
        description=(
            "Klasifikasi mutu biji kopi Arabica (USK-Coffee) dengan computer vision klasik: "
            "segmentasi CIE L*a*b* + K-means, pemisahan Watershed multi-biji, dan 49 fitur tangan."
        ),
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origin_list,
        allow_credentials=False,
        allow_methods=["GET", "POST", "DELETE", "HEAD"],
        allow_headers=["*"],
    )

    app.include_router(api_router, prefix=API_PREFIX)
    register_handlers(app)

    app.mount(
        "/storage",
        StaticFiles(directory=str(settings.storage_dir)),
        name="storage",
    )
    app.mount(
        "/samples",
        StaticFiles(directory=str(settings.samples_dir)),
        name="samples",
    )

    @app.get("/", include_in_schema=False)
    def root() -> dict[str, str]:
        return {
            "service": settings.app_name,
            "docs": "/docs",
            "health": f"{API_PREFIX}/health",
        }

    return app


app = create_app()


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("backend.main:app", host="127.0.0.1", port=8000, reload=True)

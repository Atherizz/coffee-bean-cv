"""Single place that joins module routers.

Module routers never repeat the `/api` prefix; it is applied once in `main.py`.
"""

from __future__ import annotations

from fastapi import APIRouter

from ..modules.benchmark.presentation.router import router as benchmark_router
from ..modules.inspection.presentation.router import router as inspection_router
from ..modules.system.presentation.router import router as system_router

api_router = APIRouter()
api_router.include_router(system_router)
api_router.include_router(inspection_router)
api_router.include_router(benchmark_router)

__all__ = ["api_router"]

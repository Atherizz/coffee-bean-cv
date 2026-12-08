"""Router for service health."""

from __future__ import annotations

from fastapi import APIRouter, Depends

from ..application.services import SystemService
from .dependencies import get_system_service
from .schemas import HealthResponse

router = APIRouter(tags=["system"])


@router.get(
    "/health",
    response_model=HealthResponse,
    summary="Service and model availability",
    description=(
        "`model_loaded: false` and `is_mock: true` mean Track 3 has not exported "
        "`model_bundle.joblib` yet and predictions come from the provisional rules."
    ),
)
def get_health(
    service: SystemService = Depends(get_system_service),
) -> HealthResponse:
    return HealthResponse.from_status(service.get_health())


__all__ = ["router"]

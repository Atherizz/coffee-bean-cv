"""Response schema for `/api/health`."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel

from ..domain.entities import HealthStatus

BeanClass = Literal["Defect", "Peaberry", "Premium"]


class HealthResponse(BaseModel):
    """Service and model availability, consumed by the header status pill."""

    status: str
    model_loaded: bool
    is_mock: bool
    model_name: str
    classes: list[BeanClass]

    @classmethod
    def from_status(cls, status: HealthStatus) -> "HealthResponse":
        return cls(
            status=status.status,
            model_loaded=status.model_loaded,
            is_mock=status.is_mock,
            model_name=status.model_name,
            classes=status.classes,  # type: ignore[arg-type]
        )


__all__ = ["HealthResponse"]

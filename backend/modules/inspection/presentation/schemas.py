"""Response schemas for the inspection module.

Field names are a hard contract with `frontend/src/lib/types.ts`; renaming one
breaks a page silently. `source` is server-added so the client can tell a live
API response from its local preview fallback.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from ..domain.entities import (
    BeanClass,
    InspectionRecord,
    InspectionSummary,
    InspectMode,
    SampleImage,
    UsedMode,
)

STORAGE_URL_PREFIX = "/storage"
SAMPLE_URL_PREFIX = "/samples"


class GroupedFeaturesResponse(BaseModel):
    """The 49 features split into color, texture, and shape."""

    color: dict[str, float] = Field(default_factory=dict)
    texture: dict[str, float] = Field(default_factory=dict)
    shape: dict[str, float] = Field(default_factory=dict)


class BeanResultResponse(BaseModel):
    bean_index: int
    bbox: list[int]
    predicted_class: BeanClass
    confidence: float
    probabilities: dict[str, float]
    features: GroupedFeaturesResponse


class InspectionVisualsResponse(BaseModel):
    original_url: str
    lab_url: str
    mask_url: str
    overlay_url: str


class InspectionResultResponse(BaseModel):
    """One finished inspection: summary, stage images, and per-bean detail."""

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "id": 1,
                "created_at": "2026-12-08T12:30:00+00:00",
                "filename": "sample_premium_01.jpg",
                "mode_requested": "auto",
                "mode_used": "single",
                "model_name": "Provisional geometric rules",
                "is_mock": True,
                "inference_ms": 21.4,
                "total_beans": 1,
                "counts": {"Defect": 0, "Peaberry": 0, "Premium": 1},
                "percentages": {"Defect": 0.0, "Peaberry": 0.0, "Premium": 100.0},
            }
        }
    )

    id: int
    created_at: str
    filename: str
    mode_requested: InspectMode
    mode_used: UsedMode
    model_name: str
    is_mock: bool
    inference_ms: float
    total_beans: int
    counts: dict[str, int]
    percentages: dict[str, float]
    visuals: InspectionVisualsResponse
    beans: list[BeanResultResponse]
    source: Literal["api"] = "api"

    @classmethod
    def from_record(cls, record: InspectionRecord) -> "InspectionResultResponse":
        tally = record.tally
        return cls(
            id=record.id,
            created_at=record.created_at,
            filename=record.filename,
            mode_requested=record.mode_requested,
            mode_used=record.mode_used,
            model_name=record.model_name,
            is_mock=record.is_mock,
            inference_ms=record.inference_ms,
            total_beans=tally.total,
            counts=tally.counts,
            percentages=tally.percentages,
            visuals=InspectionVisualsResponse(
                original_url=_storage_url(record.visuals.original_path),
                lab_url=_storage_url(record.visuals.lab_path),
                mask_url=_storage_url(record.visuals.mask_path),
                overlay_url=_storage_url(record.visuals.overlay_path),
            ),
            beans=[
                BeanResultResponse(
                    bean_index=bean.bean_index,
                    bbox=list(bean.bbox),
                    predicted_class=bean.predicted_class,
                    confidence=bean.confidence,
                    probabilities=bean.probabilities,
                    features=GroupedFeaturesResponse(
                        color=bean.features.color,
                        texture=bean.features.texture,
                        shape=bean.features.shape,
                    ),
                )
                for bean in record.beans
            ],
        )


class SampleItemResponse(BaseModel):
    """A demo image offered on the inspector page."""

    id: str
    name: str
    filename: str
    url: str
    mode_hint: InspectMode | None = None
    description: str | None = None
    expected_class: str | None = None

    @classmethod
    def from_sample(cls, sample: SampleImage) -> "SampleItemResponse":
        return cls(
            id=sample.id,
            name=sample.name,
            filename=sample.filename,
            url=f"{SAMPLE_URL_PREFIX}/{sample.filename}",
            mode_hint=sample.mode_hint,
            description=sample.description,
            expected_class=sample.expected_class,
        )


class HistorySummaryResponse(BaseModel):
    """One row of the history table."""

    id: int
    created_at: str
    filename: str
    mode_requested: InspectMode
    mode_used: UsedMode
    total_beans: int
    defect_count: int
    peaberry_count: int
    premium_count: int
    model_name: str
    inference_ms: float
    overlay_path: str | None = None
    source: Literal["api"] = "api"

    @classmethod
    def from_summary(cls, summary: InspectionSummary) -> "HistorySummaryResponse":
        return cls(
            id=summary.id,
            created_at=summary.created_at,
            filename=summary.filename,
            mode_requested=summary.mode_requested,
            mode_used=summary.mode_used,
            total_beans=summary.total_beans,
            defect_count=summary.defect_count,
            peaberry_count=summary.peaberry_count,
            premium_count=summary.premium_count,
            model_name=summary.model_name,
            inference_ms=summary.inference_ms,
            overlay_path=(
                _storage_url(summary.overlay_path) if summary.overlay_path else None
            ),
        )


def _storage_url(relative_path: str) -> str:
    return f"{STORAGE_URL_PREFIX}/{relative_path}" if relative_path else ""


__all__ = [
    "HistorySummaryResponse",
    "InspectionResultResponse",
    "SampleItemResponse",
]

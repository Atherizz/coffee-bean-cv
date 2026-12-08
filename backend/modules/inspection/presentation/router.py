"""Thin router for inspection: declare paths, take the service, return schemas.

No `APIRouter(prefix=...)` because the module owns three path groups (`/inspect`,
`/samples`, `/history`).
"""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends, File, Form, Query, UploadFile, status

from ..application.services import InspectionService
from ..domain.entities import CLASS_NAMES, InspectionRecord
from ..domain.errors import AmbiguousImageSource, MissingImageSource
from .dependencies import get_inspection_service
from .schemas import (
    HistorySummaryResponse,
    InspectionResultResponse,
    SampleItemResponse,
)

router = APIRouter(tags=["inspection"])


@router.post(
    "/inspect",
    response_model=InspectionResultResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Run segmentation + classification on one image",
    description=(
        "Accepts an uploaded image or a bundled sample id. Segmentation uses CIE L*a*b* "
        "K-means for single beans and Distance-Transform + Watershed for multi-bean trays; "
        "prediction is delegated to the trained classifier when available."
    ),
)
def inspect_image(
    mode: Annotated[str, Form(description="auto | single | batch")] = "auto",
    sample_id: Annotated[str | None, Form(description="Bundled sample id")] = None,
    file: Annotated[UploadFile | None, File(description="JPG, PNG, BMP, or WebP")] = None,
    service: InspectionService = Depends(get_inspection_service),
) -> InspectionResultResponse:
    if file is None and sample_id is None:
        raise MissingImageSource()
    if file is not None and sample_id is not None:
        raise AmbiguousImageSource()

    if sample_id is not None:
        image_bgr, filename = service.read_sample(sample_id)
    else:
        assert file is not None  # narrowed above
        payload = file.file.read()
        filename = file.filename or "upload"
        suffix = ("." + filename.rsplit(".", 1)[-1].lower()) if "." in filename else ""
        image_bgr = service.load_upload(payload, filename, suffix)

    record: InspectionRecord = service.inspect(
        image_bgr=image_bgr, filename=filename, mode=mode
    )
    return InspectionResultResponse.from_record(record)


@router.get(
    "/samples",
    response_model=list[SampleItemResponse],
    summary="List bundled demo images",
)
def list_samples(
    service: InspectionService = Depends(get_inspection_service),
) -> list[SampleItemResponse]:
    return [SampleItemResponse.from_sample(sample) for sample in service.list_samples()]


@router.get(
    "/history",
    response_model=list[HistorySummaryResponse],
    summary="List stored inspections, newest first",
)
def list_history(
    mode: Annotated[str | None, Query(description="single | batch")] = None,
    label: Annotated[str | None, Query(description="Dominant class filter")] = None,
    limit: Annotated[int, Query(ge=1, le=200)] = 50,
    offset: Annotated[int, Query(ge=0)] = 0,
    service: InspectionService = Depends(get_inspection_service),
) -> list[HistorySummaryResponse]:
    mode_filter = mode if mode in {"single", "batch"} else None
    label_filter = label if label in CLASS_NAMES else None
    summaries = service.list_history(
        mode=mode_filter, label=label_filter, limit=limit, offset=offset
    )
    return [HistorySummaryResponse.from_summary(summary) for summary in summaries]


@router.get(
    "/history/{inspection_id}",
    response_model=InspectionResultResponse,
    summary="Read one stored inspection with all bean results",
)
def get_history(
    inspection_id: int,
    service: InspectionService = Depends(get_inspection_service),
) -> InspectionResultResponse:
    return InspectionResultResponse.from_record(service.get_history(inspection_id))


@router.delete(
    "/history/{inspection_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    summary="Delete one inspection and its stored images",
)
def delete_history(
    inspection_id: int,
    service: InspectionService = Depends(get_inspection_service),
) -> None:
    service.delete_history(inspection_id)


__all__ = ["router"]

"""Map domain errors to the `{error_code, message, details}` envelope.

One row in `MAPPINGS` per error, instead of a near-identical handler function each.
Adding an error means one class in `domain/errors.py` plus one row here.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from ..modules.inspection.domain.errors import (
    AmbiguousImageSource,
    ImageUndecodable,
    InspectionDomainError,
    InspectionNotFound,
    InvalidInspectMode,
    MissingImageSource,
    ModelInferenceFailed,
    NoBeanDetected,
    SampleNotFound,
    UnsupportedImageFormat,
    UploadTooLarge,
)


@dataclass(frozen=True)
class ErrorMapping:
    """HTTP status plus stable machine-readable code."""

    status_code: int
    error_code: str


MAPPINGS: dict[type[Exception], ErrorMapping] = {
    InvalidInspectMode: ErrorMapping(400, "INVALID_MODE"),
    MissingImageSource: ErrorMapping(400, "MISSING_IMAGE_SOURCE"),
    AmbiguousImageSource: ErrorMapping(400, "AMBIGUOUS_IMAGE_SOURCE"),
    UnsupportedImageFormat: ErrorMapping(400, "UNSUPPORTED_IMAGE_FORMAT"),
    ImageUndecodable: ErrorMapping(400, "INVALID_IMAGE"),
    UploadTooLarge: ErrorMapping(413, "UPLOAD_TOO_LARGE"),
    NoBeanDetected: ErrorMapping(422, "NO_BEAN_DETECTED"),
    SampleNotFound: ErrorMapping(404, "SAMPLE_NOT_FOUND"),
    InspectionNotFound: ErrorMapping(404, "INSPECTION_NOT_FOUND"),
    ModelInferenceFailed: ErrorMapping(500, "MODEL_INFERENCE_FAILED"),
}

_SCALAR_DETAIL_TYPES = (str, int, float, bool, list, dict, type(None))


def _details(exc: Exception) -> dict[str, Any]:
    """Expose the context a domain error carries, skipping private attributes."""
    return {
        key: value
        for key, value in vars(exc).items()
        if not key.startswith("_") and isinstance(value, _SCALAR_DETAIL_TYPES)
    }


def _make_handler(mapping: ErrorMapping):
    async def handler(_request: Request, exc: Exception) -> JSONResponse:
        return JSONResponse(
            status_code=mapping.status_code,
            content={
                "error_code": mapping.error_code,
                "message": str(exc),
                "details": _details(exc),
            },
        )

    return handler


def register_handlers(app: FastAPI) -> None:
    """Attach one handler per domain error plus a catch-all for the module base class.

    Starlette resolves handlers by walking the exception's MRO, so a subclass with
    its own registration always wins over `InspectionDomainError`.
    """
    for error_type, mapping in MAPPINGS.items():
        app.add_exception_handler(error_type, _make_handler(mapping))

    app.add_exception_handler(
        InspectionDomainError, _make_handler(ErrorMapping(500, "INSPECTION_FAILED"))
    )


__all__ = ["register_handlers"]

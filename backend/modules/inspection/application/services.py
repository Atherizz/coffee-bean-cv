"""Inspection use cases: validate input, predict, persist, and read back.

Knows nothing about HTTP: no `Request`, no `status_code`, no `HTTPException`. Every
failure is a domain error that `api/exception_handlers.py` turns into an envelope.
"""

from __future__ import annotations

import time
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from ..domain.entities import (
    ALLOWED_IMAGE_SUFFIXES,
    ALLOWED_INSPECT_MODES,
    InspectionRecord,
    InspectionSummary,
    SampleImage,
)
from ..domain.errors import (
    InspectionNotFound,
    InvalidInspectMode,
    NoBeanDetected,
    SampleNotFound,
    UnsupportedImageFormat,
    UploadTooLarge,
)
from ..infrastructure.classifier import (
    ProvisionalClassifier,
    TrainedClassifier,
    build_classifier,
)
from ..infrastructure.imaging import decode_image_bytes
from ..infrastructure.repository import SqliteInspectionRepository
from ..infrastructure.storage import LocalVisualStorage


class InspectionService:
    """Orchestrates one inspection request and the history around it."""

    def __init__(
        self,
        repository: SqliteInspectionRepository,
        storage: LocalVisualStorage,
        samples_dir: Path,
        max_upload_bytes: int,
        classifier: TrainedClassifier | ProvisionalClassifier | None = None,
    ) -> None:
        self.repository = repository
        self.storage = storage
        self.samples_dir = Path(samples_dir)
        self.max_upload_bytes = max_upload_bytes
        self.classifier = classifier or build_classifier()

    def inspect(self, *, image_bgr: np.ndarray, filename: str, mode: str) -> InspectionRecord:
        """Segment, classify, persist, and return the finished record."""
        if mode not in ALLOWED_INSPECT_MODES:
            raise InvalidInspectMode(mode, ALLOWED_INSPECT_MODES)

        started = time.perf_counter()
        outcome, stage_images = self.classifier.predict(image_bgr, mode)
        elapsed_ms = round((time.perf_counter() - started) * 1000.0, 2)

        if not outcome.beans:
            raise NoBeanDetected()

        outcome = replace(outcome, inference_ms=elapsed_ms)
        created_at = datetime.now(timezone.utc).isoformat(timespec="seconds")

        inspection_id = self.repository.create(
            created_at=created_at,
            filename=filename,
            mode_requested=mode,
            outcome=outcome,
        )
        visuals = self.storage.save(inspection_id, stage_images)
        self.repository.attach_visuals(inspection_id, visuals)

        return InspectionRecord(
            id=inspection_id,
            created_at=created_at,
            filename=filename,
            mode_requested=mode,
            mode_used=outcome.mode_used,
            model_name=outcome.model_name,
            is_mock=outcome.is_mock,
            inference_ms=elapsed_ms,
            beans=outcome.beans,
            visuals=visuals,
        )

    def load_upload(self, payload: bytes, filename: str, suffix: str) -> np.ndarray:
        """Validate an uploaded file and decode it into a BGR array."""
        if suffix and suffix not in ALLOWED_IMAGE_SUFFIXES:
            raise UnsupportedImageFormat(suffix)
        if len(payload) > self.max_upload_bytes:
            raise UploadTooLarge(len(payload), self.max_upload_bytes)
        return decode_image_bytes(payload, filename)

    def list_samples(self) -> list[SampleImage]:
        """List the demo images exported by `ml/scripts/prepare_split.py`."""
        if not self.samples_dir.is_dir():
            return []
        return [
            self._sample_from_path(path)
            for path in sorted(self.samples_dir.iterdir())
            if path.is_file() and path.suffix.lower() in ALLOWED_IMAGE_SUFFIXES
        ]

    def read_sample(self, sample_id: str) -> tuple[np.ndarray, str]:
        """Resolve a sample id to its decoded image and original filename."""
        for sample in self.list_samples():
            if sample.id == sample_id:
                path = self.samples_dir / sample.filename
                return decode_image_bytes(path.read_bytes(), sample.filename), sample.filename
        raise SampleNotFound(sample_id)

    @staticmethod
    def _sample_from_path(path: Path) -> SampleImage:
        """Derive metadata from the `sample_<class>_<nn>.jpg` naming convention."""
        stem = path.stem
        if stem.startswith("sample_batch"):
            return SampleImage(
                id=stem,
                name="Tray Multi-Biji Campuran",
                filename=path.name,
                mode_hint="batch",
                description="Lima biji dari kelas berbeda dalam satu frame (uji Watershed).",
                expected_class="Mixed",
            )

        parts = stem.split("_")
        if len(parts) >= 2:
            class_name = parts[1].capitalize()
            if class_name in {"Defect", "Peaberry", "Premium"}:
                return SampleImage(
                    id=stem,
                    name=f"Sampel {class_name}",
                    filename=path.name,
                    mode_hint="single",
                    description=f"Citra uji split test untuk kelas {class_name}.",
                    expected_class=class_name,
                )

        return SampleImage(
            id=stem,
            name=stem.replace("_", " ").title(),
            filename=path.name,
        )

    def list_history(
        self,
        *,
        mode: str | None = None,
        label: str | None = None,
        limit: int = 50,
        offset: int = 0,
    ) -> list[InspectionSummary]:
        return self.repository.list_summaries(
            mode=mode, label=label, limit=limit, offset=offset
        )

    def get_history(self, inspection_id: int) -> InspectionRecord:
        record = self.repository.get(inspection_id)
        if record is None:
            raise InspectionNotFound(inspection_id)
        return record

    def delete_history(self, inspection_id: int) -> None:
        """Delete the database row first, then the PNG folder."""
        if not self.repository.delete(inspection_id):
            raise InspectionNotFound(inspection_id)
        self.storage.delete(inspection_id)


__all__ = ["InspectionService"]

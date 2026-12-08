"""Local-disk adapter for the four stage images.

PNGs go under `storage/<inspection_id>/`, served statically at `/storage`. The
interface matches an object-storage adapter, so swapping to R2 later means
replacing only this class.
"""

from __future__ import annotations

from pathlib import Path

import cv2

from ..domain.entities import VisualPaths
from .classifier import StageImages

_FILES: tuple[tuple[str, str], ...] = (
    ("original_bgr", "original.png"),
    ("lab_bgr", "lab.png"),
    ("mask_bgr", "mask.png"),
    ("overlay_bgr", "overlay.png"),
)


class LocalVisualStorage:
    """Write and delete per-inspection PNG folders."""

    def __init__(self, storage_dir: Path) -> None:
        self.storage_dir = Path(storage_dir)

    def save(self, inspection_id: int, images: StageImages) -> VisualPaths:
        """Persist the four stage images and return their storage-relative paths."""
        folder = self.storage_dir / str(inspection_id)
        folder.mkdir(parents=True, exist_ok=True)

        saved: dict[str, str] = {}
        for attribute, filename in _FILES:
            array = getattr(images, attribute)
            cv2.imwrite(str(folder / filename), array)
            saved[attribute] = f"{inspection_id}/{filename}"

        return VisualPaths(
            original_path=saved["original_bgr"],
            lab_path=saved["lab_bgr"],
            mask_path=saved["mask_bgr"],
            overlay_path=saved["overlay_bgr"],
        )

    def delete(self, inspection_id: int) -> None:
        """Remove the inspection's folder, ignoring a missing directory."""
        folder = self.storage_dir / str(inspection_id)
        if not folder.is_dir():
            return
        for child in folder.iterdir():
            if child.is_file():
                child.unlink()
        folder.rmdir()


__all__ = ["LocalVisualStorage"]

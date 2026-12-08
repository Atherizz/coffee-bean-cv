"""Domain errors for the inspection module.

Routers and services never build HTTP responses: they raise these, and
`api/exception_handlers.py` maps them to an error envelope.
"""

from __future__ import annotations


class InspectionDomainError(Exception):
    """Base class for inspection failures."""


class InvalidInspectMode(InspectionDomainError):
    """Raised when the requested mode is not one of auto/single/batch."""

    def __init__(self, mode: str, allowed: tuple[str, ...]) -> None:
        super().__init__(f"Mode '{mode}' tidak valid. Pilihan: {', '.join(sorted(allowed))}.")
        self.mode = mode


class MissingImageSource(InspectionDomainError):
    """Raised when neither an uploaded file nor a sample id was supplied."""

    def __init__(self) -> None:
        super().__init__("Sertakan berkas 'file' atau 'sample_id' untuk diperiksa.")


class AmbiguousImageSource(InspectionDomainError):
    """Raised when both an uploaded file and a sample id were supplied."""

    def __init__(self) -> None:
        super().__init__("Gunakan salah satu: 'file' atau 'sample_id', bukan keduanya.")


class UploadTooLarge(InspectionDomainError):
    """Raised when the uploaded payload exceeds the configured limit."""

    def __init__(self, size_bytes: int, limit_bytes: int) -> None:
        super().__init__(
            f"Ukuran berkas {size_bytes} byte melebihi batas {limit_bytes // (1024 * 1024)} MB."
        )
        self.size_bytes = size_bytes
        self.limit_bytes = limit_bytes


class UnsupportedImageFormat(InspectionDomainError):
    """Raised when the file extension is not an accepted image format."""

    def __init__(self, suffix: str) -> None:
        super().__init__(f"Ekstensi '{suffix}' tidak didukung. Gunakan JPG, PNG, BMP, atau WebP.")
        self.suffix = suffix


class ImageUndecodable(InspectionDomainError):
    """Raised when the bytes cannot be decoded into an image array."""

    def __init__(self, filename: str) -> None:
        super().__init__(f"Berkas '{filename}' tidak dapat dibaca sebagai citra.")
        self.filename = filename


class NoBeanDetected(InspectionDomainError):
    """Raised when segmentation found no bean above the minimum area."""

    def __init__(self) -> None:
        super().__init__("Tidak ada biji kopi yang terdeteksi pada citra.")


class SampleNotFound(InspectionDomainError):
    """Raised when the requested sample id has no file on disk."""

    def __init__(self, sample_id: str) -> None:
        super().__init__(f"Sampel '{sample_id}' tidak ditemukan.")
        self.sample_id = sample_id


class InspectionNotFound(InspectionDomainError):
    """Raised when a history record id does not exist."""

    def __init__(self, inspection_id: int) -> None:
        super().__init__(f"Riwayat inspeksi {inspection_id} tidak ditemukan.")
        self.inspection_id = inspection_id


class ModelInferenceFailed(InspectionDomainError):
    """Raised when the trained classifier or segmentation crashes."""

    def __init__(self, detail: str) -> None:
        super().__init__(f"Inferensi gagal: {detail}")
        self.detail = detail

"""OpenCV helpers for the inspection module."""

from __future__ import annotations

import cv2
import numpy as np

from ..domain.errors import ImageUndecodable


def decode_image_bytes(payload: bytes, filename: str) -> np.ndarray:
    """Decode uploaded bytes into a BGR (or BGRA) array."""
    if not payload:
        raise ImageUndecodable(filename)
    buffer = np.frombuffer(payload, dtype=np.uint8)
    image = cv2.imdecode(buffer, cv2.IMREAD_UNCHANGED)
    if image is None or image.size == 0:
        raise ImageUndecodable(filename)
    return image


def mask_to_bgr(mask: np.ndarray) -> np.ndarray:
    """Convert a single-channel mask to 3-channel BGR for storage as a PNG."""
    return cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)


__all__ = ["decode_image_bytes", "mask_to_bgr"]

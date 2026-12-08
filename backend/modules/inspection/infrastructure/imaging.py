"""OpenCV helpers for the inspection module: decoding bytes and measuring contours."""

from __future__ import annotations

import math

import cv2
import numpy as np

from ..domain.entities import ShapeDescriptors
from ..domain.errors import ImageUndecodable

EMPTY_SHAPE = ShapeDescriptors(
    area=0.0, perimeter=0.0, circularity=0.0, eccentricity=0.0, solidity=0.0
)


def decode_image_bytes(payload: bytes, filename: str) -> np.ndarray:
    """Decode uploaded bytes into a BGR (or BGRA) array."""
    if not payload:
        raise ImageUndecodable(filename)
    buffer = np.frombuffer(payload, dtype=np.uint8)
    image = cv2.imdecode(buffer, cv2.IMREAD_UNCHANGED)
    if image is None or image.size == 0:
        raise ImageUndecodable(filename)
    return image


def describe_shape(mask: np.ndarray) -> ShapeDescriptors:
    """Measure the largest external contour of a binary `{0, 255}` mask.

    Uses the same definitions as `ml.cv.features` so the provisional classifier and
    the eventual Track 2 extractor agree on what these five numbers mean.
    """
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return EMPTY_SHAPE

    contour = max(contours, key=cv2.contourArea)
    area = float(cv2.contourArea(contour))
    if area <= 0.0:
        return EMPTY_SHAPE

    perimeter = float(cv2.arcLength(contour, True))
    circularity = (4.0 * math.pi * area / (perimeter**2)) if perimeter > 0.0 else 0.0

    eccentricity = 0.0
    if len(contour) >= 5:
        (_, _), (axis_a, axis_b), _ = cv2.fitEllipse(contour)
        major, minor = max(axis_a, axis_b) / 2.0, min(axis_a, axis_b) / 2.0
        if major > 0.0:
            eccentricity = math.sqrt(max(0.0, 1.0 - (minor / major) ** 2))

    hull_area = float(cv2.contourArea(cv2.convexHull(contour)))
    solidity = (area / hull_area) if hull_area > 0.0 else 0.0

    return ShapeDescriptors(
        area=area,
        perimeter=perimeter,
        circularity=min(max(circularity, 0.0), 1.0),
        eccentricity=min(max(eccentricity, 0.0), 1.0),
        solidity=min(max(solidity, 0.0), 1.0),
    )


def mask_to_bgr(mask: np.ndarray) -> np.ndarray:
    """Convert a single-channel mask to 3-channel BGR for storage as a PNG."""
    return cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)


__all__ = ["decode_image_bytes", "describe_shape", "mask_to_bgr"]

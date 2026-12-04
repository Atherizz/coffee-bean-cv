"""Coffee bean segmentation contracts for single-bean and multi-bean (batch) modes."""

from __future__ import annotations

from typing import Any

import numpy as np

from ml.config import IMAGE_SIZE


def resize_with_white_pad(image_bgr: np.ndarray, size: int = IMAGE_SIZE) -> np.ndarray:
    """Resize BGR image preserving aspect ratio and pad to `(size, size, 3)` uint8."""
    raise NotImplementedError("TODO (Track 1): implement aspect-preserving resize with white padding.")


def segment_single_bean(image_bgr: np.ndarray, size: int = IMAGE_SIZE) -> dict[str, Any]:
    """Segment one coffee bean using CIE L*a*b* + K-means (K=2) + morphology.

    Expected return dictionary:
        - "roi_bgr": np.ndarray shaped (size, size, 3), dtype uint8
        - "mask": np.ndarray shaped (size, size), dtype uint8 with values in {0, 255}
        - "lab_vis_bgr": np.ndarray shaped (size, size, 3), dtype uint8 (CIE L*a*b* visualization)
        - "mask_overlay_bgr": np.ndarray shaped (size, size, 3), dtype uint8
        - "bbox": list[int] as [x, y, w, h] in ROI coordinates
        - "contour": np.ndarray | None
    """
    raise NotImplementedError("TODO (Track 1): implement single-bean segmentation.")


def segment_multi_beans(
    image_bgr: np.ndarray,
    min_area: int = 800,
    bean_size: int = IMAGE_SIZE,
    max_dim: int = 1000,
) -> dict[str, Any]:
    """Segment multiple (potentially touching) coffee beans using Distance-Transform + Watershed.

    Expected return dictionary:
        - "beans": list[dict] sorted deterministically, each item containing:
            - "bean_index": int (1-based)
            - "bbox": list[int] as [x, y, w, h] in original image coordinates
            - "roi_bgr": np.ndarray shaped (bean_size, bean_size, 3), dtype uint8
            - "mask": np.ndarray shaped (bean_size, bean_size), dtype uint8 in {0, 255}
        - "work_bgr": np.ndarray BGR image scaled within `max_dim`
        - "scale_to_work": float multiplier mapping original coords -> `work_bgr` coords
        - "mask_full_bgr": np.ndarray BGR mask/watershed boundary overlay
        - "lab_vis_bgr": np.ndarray BGR CIE L*a*b* visualization
    """
    raise NotImplementedError("TODO (Track 1): implement multi-bean Watershed segmentation.")

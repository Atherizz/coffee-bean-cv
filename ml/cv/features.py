"""Handcrafted 49-feature extraction contract (Color, GLCM Texture, Grayscale Stats, Shape)."""

from __future__ import annotations

import numpy as np

from ml.config import (
    COLOR_FEATURE_NAMES,
    FEATURE_NAMES,
    SHAPE_FEATURE_NAMES,
    TEXTURE_FEATURE_NAMES,
)


def extract_features(roi_bgr: np.ndarray, mask: np.ndarray) -> dict[str, float]:
    """Extract all 49 features strictly inside `mask > 0` in `FEATURE_NAMES` order.

    Groups:
        - 18 Color features (`COLOR_FEATURE_NAMES`): RGB, HSV, CIE L*a*b* mean & std
        - 26 Texture features (`TEXTURE_FEATURE_NAMES`): GLCM (6 props x 4 angles) + gray_mean/std
        - 5 Shape features (`SHAPE_FEATURE_NAMES`): area, perimeter, circularity, eccentricity, solidity
    """
    raise NotImplementedError("TODO (Track 2): implement 49-feature extraction.")


def features_to_vector(features: dict[str, float]) -> np.ndarray:
    """Convert a 49-feature dict into a `(1, 49)` float64 NumPy array ordered by `FEATURE_NAMES`."""
    vec = [float(features[name]) for name in FEATURE_NAMES]
    return np.asarray(vec, dtype=np.float64).reshape(1, -1)


def group_features(features: dict[str, float]) -> dict[str, dict[str, float]]:
    """Group a flat feature dict into `color`, `texture`, and `shape` sub-dictionaries."""
    return {
        "color": {k: float(features[k]) for k in COLOR_FEATURE_NAMES},
        "texture": {k: float(features[k]) for k in TEXTURE_FEATURE_NAMES},
        "shape": {k: float(features[k]) for k in SHAPE_FEATURE_NAMES},
    }

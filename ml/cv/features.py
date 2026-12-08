
"""Handcrafted 49-feature extraction contract (Color, GLCM Texture, Grayscale Stats, Shape)."""

from __future__ import annotations

import cv2
import numpy as np

from skimage.feature import graycomatrix, graycoprops

from ml.config import (
    COLOR_FEATURE_NAMES,
    FEATURE_NAMES,
    GLCM_ANGLES_DEG,
    GLCM_PROPERTIES,
    SHAPE_FEATURE_NAMES,
    TEXTURE_FEATURE_NAMES,
)


def extract_features(roi_bgr: np.ndarray, mask: np.ndarray) -> dict[str, float]:
    """
    Extract 49 handcrafted features from a single coffee bean.

    Features:
    - 18 color features: RGB, HSV, Lab (mean and standard deviation)
    - 26 texture features: GLCM (24) + grayscale statistics (2)
    - 5 shape features: area, perimeter, circularity, eccentricity, solidity

    Parameters
    ----------
    roi_bgr : np.ndarray
        Coffee bean ROI image in BGR format.
    mask : np.ndarray
        Binary segmentation mask. Values > 0 represent the bean.

    Returns
    -------
    dict[str, float]
        Dictionary containing exactly 49 features.
    """

    if roi_bgr is None or mask is None:
        raise ValueError("ROI and mask cannot be None.")

    if roi_bgr.ndim != 3 or roi_bgr.shape[2] != 3:
        raise ValueError("ROI must be a 3-channel BGR image.")

    if mask.ndim != 2:
        raise ValueError("Mask must be a 2-dimensional array.")

    if roi_bgr.shape[:2] != mask.shape:
        raise ValueError("ROI and mask must have the same height and width.")

    binary_mask = (mask > 0).astype(np.uint8)

    if np.count_nonzero(binary_mask) == 0:
        raise ValueError("Mask contains no foreground pixels.")

    features: dict[str, float] = {}

    # =========================================================
    # 1. COLOR FEATURES (18 FEATURES)
    # =========================================================

    rgb = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2RGB)
    hsv = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2LAB)

    color_spaces = {
        "rgb": rgb,
        "hsv": hsv,
        "lab": lab,
    }

    for space_name, image in color_spaces.items():
        pixels = image[binary_mask > 0].astype(np.float64)

        channel_names = {
            "rgb": ["r", "g", "b"],
            "hsv": ["h", "s", "v"],
            "lab": ["l", "a", "b"],
        }[space_name]

        means = np.mean(pixels, axis=0)
        stds = np.std(pixels, axis=0)

        for channel_index, channel_name in enumerate(channel_names):
            features[f"{space_name}_{channel_name}_mean"] = float(
                means[channel_index]
            )

            features[f"{space_name}_{channel_name}_std"] = float(
                stds[channel_index]
            )

    # =========================================================
    # 2. TEXTURE FEATURES (26 FEATURES)
    # =========================================================

    gray = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY)

    bean_gray_pixels = gray[binary_mask > 0].astype(np.float64)

    gray_mean = float(np.mean(bean_gray_pixels))
    gray_std = float(np.std(bean_gray_pixels))

    features["gray_mean"] = gray_mean
    features["gray_std"] = gray_std

    # Crop the bean region to reduce unnecessary background pixels.
    x, y, w, h = cv2.boundingRect(binary_mask)

    gray_crop = gray[y:y + h, x:x + w].copy()
    mask_crop = binary_mask[y:y + h, x:x + w]

    # Replace background pixels with the bean's average grayscale value.
    gray_crop[mask_crop == 0] = np.uint8(round(gray_mean))

    glcm = graycomatrix(
        gray_crop,
        distances=[1],
        angles=np.deg2rad(GLCM_ANGLES_DEG),
        levels=256,
        symmetric=True,
        normed=True,
    )

    for prop in GLCM_PROPERTIES:
        values = graycoprops(glcm, prop)

        for angle_index, angle in enumerate(GLCM_ANGLES_DEG):
            features[f"{prop}_deg{angle}"] = float(
                values[0, angle_index]
            )

    # =========================================================
    # 3. SHAPE FEATURES (5 FEATURES)
    # =========================================================

    contours, _ = cv2.findContours(
        binary_mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE,
    )

    if not contours:
        raise ValueError("No contour found in the segmentation mask.")

    largest_contour = max(contours, key=cv2.contourArea)

    area = float(np.count_nonzero(binary_mask))
    perimeter = float(cv2.arcLength(largest_contour, True))

    if perimeter > 0:
        circularity = float(
            (4.0 * np.pi * area) / (perimeter ** 2)
        )
    else:
        circularity = 0.0

    # Calculate eccentricity using the second central moments.
    moments = cv2.moments(binary_mask, binaryImage=True)

    if moments["m00"] > 0:
        mu20 = moments["mu20"] / moments["m00"]
        mu02 = moments["mu02"] / moments["m00"]
        mu11 = moments["mu11"] / moments["m00"]

        covariance = np.array([
            [mu20, mu11],
            [mu11, mu02],
        ])

        eigenvalues = np.linalg.eigvalsh(covariance)
        eigenvalues = np.maximum(eigenvalues, 0)

        major_axis = float(np.max(eigenvalues))
        minor_axis = float(np.min(eigenvalues))

        if major_axis > 0:
            eccentricity = float(
                np.sqrt(1.0 - minor_axis / major_axis)
            )
        else:
            eccentricity = 0.0
    else:
        eccentricity = 0.0

    # Calculate solidity using the convex hull.
    convex_hull = cv2.convexHull(largest_contour)
    hull_area = float(cv2.contourArea(convex_hull))

    if hull_area > 0:
        solidity = float(
            cv2.contourArea(largest_contour) / hull_area
        )
    else:
        solidity = 0.0

    features["area"] = area
    features["perimeter"] = perimeter
    features["circularity"] = circularity
    features["eccentricity"] = eccentricity
    features["solidity"] = solidity

    # =========================================================
    # 4. VALIDATION AND FEATURE ORDER
    # =========================================================

    if len(features) != 49:
        raise ValueError(
            f"Expected 49 features, but got {len(features)}."
        )

    ordered_features = {
        name: float(features[name])
        for name in FEATURE_NAMES
    }

    if not all(np.isfinite(value) for value in ordered_features.values()):
        raise ValueError("Feature extraction produced NaN or infinite values.")

    return ordered_features


def features_to_vector(features: dict[str, float]) -> np.ndarray:
    """Convert feature dictionary into a 1 x 49 NumPy array."""

    vec = [float(features[name]) for name in FEATURE_NAMES]

    return np.asarray(vec, dtype=np.float64).reshape(1, -1)


def group_features(features: dict[str, float]) -> dict[str, dict[str, float]]:
    """Group extracted features into color, texture, and shape."""

    return {
        "color": {
            key: float(features[key])
            for key in COLOR_FEATURE_NAMES
        },
        "texture": {
            key: float(features[key])
            for key in TEXTURE_FEATURE_NAMES
        },
        "shape": {
            key: float(features[key])
            for key in SHAPE_FEATURE_NAMES
        },
    }
